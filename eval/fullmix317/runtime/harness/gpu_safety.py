"""GPU safety rules for concurrent RoboDojo evaluations on shared GPU hosts.

Rules:
  * A GPU hosting external simulator workloads keeps WORLD_GIB headroom on top
    of FLOOR_GIB before admitting a new RoboDojo scene.
  * No new scene starts while an external simulator unit is still warming up
    (started within the last STARTING_S seconds).
  * Watchdog: on any GPU below FLOOR_GIB free that runs one of our units, the
    newest unit on that GPU is stopped.
Units are identified by the systemd unit in each GPU process's cgroup.
"""
import fcntl
import json
import os
from contextlib import contextmanager
from pathlib import Path
import subprocess
import time

FLOOR_GIB = 3.0
WORLD_GIB = 14.0
STARTING_S = 15 * 60
STEADY_GIB = 2.0

DEFAULT_PROFILE = {
    'slice': '',
    'scope_memory_max': '18G',
    'scope_swap_max': '8G',
    'ram_gate_gib': (70, 12),
    'wrap': [],
}


def machine_id() -> str:
    try:
        return Path('/etc/machine-id').read_text().strip()
    except OSError:
        return ''


def dedicated() -> set:
    raw = os.environ.get('ROBOHARNESS_DEDICATED_GPUS', '').strip()
    if not raw:
        return set()
    return {int(tok) for tok in raw.split(',') if tok.strip().isdigit()}


def profile() -> dict:
    raw = os.environ.get('ROBOHARNESS_GPU_PROFILE_JSON', '').strip()
    if not raw:
        return dict(DEFAULT_PROFILE)
    try:
        override = json.loads(raw)
        if isinstance(override, dict):
            return {**DEFAULT_PROFILE, **override}
    except ValueError:
        pass
    return dict(DEFAULT_PROFILE)


def slice_args() -> list:
    """systemd-run options placing a unit in this host's slice (none: the default app.slice)."""
    return [f"--slice={profile()['slice']}"] if profile()['slice'] else []


def slice_cgroup() -> Path:
    """cgroup directory of this host's slice under the user manager ('a-b.slice' nests in 'a.slice')."""
    base = Path(f'/sys/fs/cgroup/user.slice/user-{os.getuid()}.slice/user@{os.getuid()}.service')
    name = profile()['slice']
    if not name:
        return base / 'app.slice'
    parts = name.removesuffix('.slice').split('-')
    for i in range(len(parts)):
        base = base / ('-'.join(parts[:i + 1]) + '.slice')
    return base


def ram_ok(avail_gib: float, loading: int) -> tuple[bool, str]:
    """Host RAM gate: MemAvailable above base + per-loading GiB (an episode grows to 12-14 GiB)."""
    base, per = profile()['ram_gate_gib']
    if avail_gib < base + per * loading:
        return False, f'RAM available {avail_gib:.0f} GiB < {base} + {per} per loading launch'
    return True, ''
MINE = ('arxv2-', 'render-', 'demo-align-', 'hintproxy-', 'rdhint-', 'hint-sb-', 'rdself-')
THEIRS = ('hint-sameinst', 'behavior-')


def unit_of(pid: int) -> str:
    try:
        return open(f'/proc/{pid}/cgroup').read().strip().rsplit('/', 1)[-1]
    except OSError:
        return ''


def gpu_state() -> dict:
    """{gpu index: {'free_gib', 'units': {unit: MiB}}} from nvidia-smi."""
    rows = subprocess.run(['nvidia-smi', '--query-gpu=index,uuid,memory.free',
                           '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout
    state, by_uuid = {}, {}
    for line in rows.strip().splitlines():
        index, uuid, free = [x.strip() for x in line.split(',')]
        # total - used also includes driver-reserved memory, which cannot be allocated.
        state[int(index)] = {'free_gib': int(free) / 1024, 'units': {}}
        by_uuid[uuid] = int(index)
    apps = subprocess.run(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_memory',
                           '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout
    for line in apps.strip().splitlines():
        uuid, pid, mem = [x.strip() for x in line.split(',')]
        if uuid in by_uuid:
            unit = unit_of(int(pid))
            units = state[by_uuid[uuid]]['units']
            units[unit] = units.get(unit, 0) + int(mem)
    return state


def is_mine(unit: str) -> bool:
    return unit.startswith(MINE) and not unit.startswith(THEIRS)


def is_theirs(unit: str) -> bool:
    return unit.startswith(THEIRS)


def their_recent_start(window_s: float = STARTING_S) -> list:
    """BEHAVIOR units (user and system) that became active within the window."""
    recent = []
    now_us = time.clock_gettime(time.CLOCK_MONOTONIC) * 1e6
    for scope in (['--user'], []):
        out = subprocess.run(['systemctl', *scope, 'list-units', '--no-legend', '--state=active',
                              *[p + '*' for p in THEIRS]], capture_output=True, text=True).stdout
        for line in out.splitlines():
            unit = line.split()[0].lstrip('●').strip() if line.split() else ''
            if not unit:
                continue
            ts = subprocess.run(['systemctl', *scope, 'show', '-p', 'ActiveEnterTimestampMonotonic', '--value', unit],
                                capture_output=True, text=True).stdout.strip()
            if ts.isdigit() and now_us - int(ts) < window_s * 1e6:
                recent.append(unit)
    return recent


# 11-01 user: "squeeze" GPUs that are not loading and have room. Squeeze mode keeps the
# 15-minute no-start window (worlds may still be loading) and the 3 GiB floor + watchdog, but
# reserves SQUEEZE_GIB instead of a whole BEHAVIOR world on top of our need.
SQUEEZE_GIB = 3.0


# 11-02 incident: three launchers checked GPU 0 in the same second, each saw the same 9.2 GiB headroom and
# all three started there. Launches now hold a host-wide lock while checking, and each launch reserves its
# need until its unit has allocated it (Kit texture compression can stall GPU growth for minutes, so the
# growth check alone does not see a loading run).
LOCK = Path('/dev/shm/rdhint_launch.lock')
RESERVATIONS = Path('/dev/shm/rdhint_gpu_reservations.json')
RESERVE_S = 90 * 60


@contextmanager
def launch_lock():
    with LOCK.open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _reservations() -> list:
    try:
        return json.loads(RESERVATIONS.read_text())
    except (OSError, ValueError):
        return []


def reserve(unit: str, gpu: int, need_gib: float) -> None:
    """Call under launch_lock() right before starting `unit` (its systemd unit name) on `gpu`."""
    now = time.time()
    rows = [r for r in _reservations() if now - r['at'] < RESERVE_S and r['unit'] != unit]
    rows.append({'unit': unit, 'gpu': gpu, 'need_gib': need_gib, 'at': now})
    tmp = RESERVATIONS.with_suffix(f'.{os.getpid()}')
    tmp.write_text(json.dumps(rows))
    tmp.replace(RESERVATIONS)


def loading_count(window_s: float = 30 * 60) -> int:
    """My launches from the last 30 min: their RAM is still growing (checked against MemAvailable)."""
    now = time.time()
    # Ended runs (stopped for low RAM, failed loads) no longer grow (11-03 05:48: a stopped run kept 5 launches waiting).
    return sum(now - r['at'] < window_s and (now - r['at'] < 300 or _still_loading(r['unit'])) for r in _reservations())


def _still_loading(unit: str) -> bool:
    """Active and not yet running the episode (a run that started acting has finished its load growth)."""
    if not _unit_active(unit):
        return False
    try:
        return json.loads((Path(__file__).resolve().parent / 'runs' / unit / 'status.json').read_text()).get('phase') in (
            None, 'loading', 'launching')
    except (OSError, ValueError):
        return True


def _unit_active(unit: str) -> bool:
    return any(subprocess.run(['systemctl', '--user', 'is-active', '--quiet', u]).returncode == 0
               for u in _unit_names(unit))


def _unit_names(unit: str) -> tuple:
    if unit.endswith(('.scope', '.service')):
        return (unit,)
    return (unit, f'{unit}.scope', f'{unit}-a.service', f'{unit}.service')


def pending_gib(state: dict) -> dict:
    """{gpu: GiB} that my recent launches still have to allocate (need minus what their unit uses now)."""
    out, now = {}, time.time()
    for r in _reservations():
        if now - r['at'] >= RESERVE_S:
            continue
        if now - r['at'] > 300 and not _unit_active(r['unit']):
            # The run ended (failed load, unstable scene): it allocates nothing more. Its 6 GiB kept
            # GPU 4 closed for 90 min (11-02 19:44, fastenscrews-0 and playstackingtoy-0 gone).
            continue
        units = state.get(r['gpu'], {}).get('units', {})
        used = sum(mib for u, mib in units.items() if u in _unit_names(r['unit'])) / 1024
        out[r['gpu']] = out.get(r['gpu'], 0.0) + max(0.0, r['need_gib'] - used)
    return out


def can_launch(gpu: int, need_gib: float, state: dict | None = None, squeeze: bool = True) -> tuple[bool, str]:
    state = state or gpu_state()
    info = state.get(gpu)
    if info is None:
        return False, f'no GPU {gpu}'
    pending = pending_gib(state).get(gpu, 0.0)
    theirs = [u for u in info['units'] if is_theirs(u)]
    if gpu in dedicated():
        reserve = STEADY_GIB * len(theirs)
    else:
        recent = their_recent_start()
        if recent:
            return False, f'BEHAVIOR units starting: {recent[:3]}'
        reserve = (SQUEEZE_GIB if squeeze else WORLD_GIB) if theirs else 0.0
    left = info['free_gib'] - pending - need_gib - reserve
    if left < FLOOR_GIB:
        return False, (f'GPU {gpu}: free {info["free_gib"]:.1f} - loading {pending:.1f} - need {need_gib} '
                       f'- reserve {reserve} < {FLOOR_GIB}')
    return True, f'GPU {gpu}: {left:.1f} GiB left after launch'


GROWTH_SAMPLE_S = 90
GROWTH_MIB = 300


def loading_gpus(first: dict, second: dict) -> set:
    """GPUs where a BEHAVIOR process's memory or the GPU's used memory grew between two samples:
    a world is loading there, even inside an already-running host service (no new unit)."""
    out = set()
    for gpu, info in second.items():
        before = first.get(gpu)
        if before is None:
            continue
        if (before['free_gib'] - info['free_gib']) * 1024 > GROWTH_MIB:
            out.add(gpu)
        for unit, mib in info['units'].items():
            if is_theirs(unit) and mib - before['units'].get(unit, 0) > GROWTH_MIB:
                out.add(gpu)
    return out


def best_gpu(need_gib: float, gpus=(0, 1, 2, 3, 4), squeeze: bool = True) -> tuple[int | None, str]:
    state = gpu_state()
    reasons = []
    growing = set()
    # Handed-over GPUs need no growth sample: try them first, so a launch there does not wait behind
    # 90 s samples of the shared GPUs under the host lock (11-02: GPU 3 sat empty for 10 min).
    for gpu in sorted((g for g in gpus if g in dedicated()), key=lambda g: -state.get(g, {}).get('free_gib', 0)):
        ok, why = can_launch(gpu, need_gib, state, squeeze)
        if ok:
            return gpu, why
        reasons.append(why)
    gpus = tuple(g for g in gpus if g not in dedicated()) or ()
    if not gpus:
        return None, '; '.join(reasons[:3])
    if squeeze:  # 11-01 user: check that no BEHAVIOR simulation is starting on a free GPU
        shared = [g for g in gpus if g not in dedicated()]
        if shared:
            time.sleep(GROWTH_SAMPLE_S)
            later = gpu_state()
            growing = loading_gpus(state, later)
            state = later
    for gpu in sorted(gpus, key=lambda g: -state.get(g, {}).get('free_gib', 0)):
        if gpu in growing:
            reasons.append(f'GPU {gpu}: memory growing (BEHAVIOR loading?)')
            continue
        ok, why = can_launch(gpu, need_gib, state, squeeze)
        if ok:
            return gpu, why
        reasons.append(why)
    return None, '; '.join(reasons[:3])


def watchdog_victims(state: dict | None = None) -> list:
    """(gpu, unit) of my newest unit on each GPU that is below the floor."""
    state = state or gpu_state()
    victims = []
    for gpu, info in state.items():
        mine = [u for u in info['units'] if is_mine(u)]
        if info['free_gib'] >= FLOOR_GIB or not mine:
            continue
        started = {}
        for unit in mine:
            ts = subprocess.run(['systemctl', '--user', 'show', '-p', 'ActiveEnterTimestampMonotonic', '--value', unit],
                                capture_output=True, text=True).stdout.strip()
            started[unit] = int(ts) if ts.isdigit() else 0
        victims.append((gpu, max(mine, key=started.get)))
    return victims
