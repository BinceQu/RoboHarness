"""Shared identity, resource probing, and result-validation helpers."""
from pathlib import Path
import json
import math
import os
import re
import shutil
import subprocess
import time

from robodojo_fullmix_resources import smi_output

E = Path(__file__).resolve().parent
SIM = Path(os.environ['ROBOHARNESS_SIMULATOR']) if os.environ.get('ROBOHARNESS_SIMULATOR') else (E / 'simulator')
H = E / 'roboharness_v2_runtime/harness'
LOCAL = Path(os.environ.get('ROBOHARNESS_LOCAL_CACHE', Path.home() / '.cache' / E.name))
# A delayed local simulator or broker can miss a pong under memory reclaim.
LOOPBACK_WS_PING_TIMEOUT_S = 180.0


def read(p):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return {}


def write(p, v):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_name(p.name + f'.{os.getpid()}.tmp')
    t.write_text(json.dumps(v, indent=2))
    t.replace(p)


def alive(pid, marker=None):
    try:
        p = Path('/proc') / str(pid)
        return (p.joinpath('stat').read_text().rsplit(')', 1)[1].split()[0] != 'Z'
                and (not marker or marker in p.joinpath('cmdline').read_text()))
    except OSError:
        return False


def active(name):
    return subprocess.run(
        ['systemctl', '--user', 'is-active', '--quiet', name + '.service'],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    ).returncode == 0


def resources():
    LOCAL.mkdir(parents=True, exist_ok=True)
    gpus = {}
    brief = smi_output(
        ['--query-gpu=index,memory.total,memory.free,memory.used,utilization.gpu',
         '--format=csv,noheader,nounits'],
        timeout=10,
    )
    for line in brief.splitlines():
        i, total, free, used, util = [x.strip() for x in line.split(',')]
        gpus[int(i)] = {
            'total_gib': float(total) / 1024,
            'free_gib': float(free) / 1024,
            'used_gib': float(used) / 1024,
            'utilization_gpu': float(util),
            'units': {},
        }
    table = ''
    try:
        table = smi_output(
            ['--query-compute-apps=gpu_index,pid,used_memory', '--format=csv,noheader,nounits'],
            timeout=8,
        )
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
        try:
            table = smi_output([], timeout=15)
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
            table = ''
    for line in table.splitlines():
        fields = [x.strip() for x in line.strip('| ').split(',')]
        if len(fields) >= 3 and fields[0].isdigit() and fields[1].isdigit():
            try:
                i = int(fields[0])
                pid = int(fields[1])
                value = float(re.sub(r'[^0-9.]', '', fields[2])) / 1024
                unit = (Path('/proc') / str(pid) / 'cgroup').read_text().strip().rsplit('/', 1)[-1]
                units = gpus[i]['units']
                units[unit] = units.get(unit, 0) + value
                continue
            except (OSError, ValueError, KeyError):
                pass
        fields = line.strip('| ').split()
        if len(fields) < 6 or not fields[0].isdigit() or not fields[3].isdigit() or fields[4] not in ['C', 'G', 'C+G', 'M']:
            continue
        mem_m = re.fullmatch(r'(\d+)MiB', fields[-1])
        if not mem_m:
            continue
        try:
            i = int(fields[0])
            pid = int(fields[3])
            value = int(mem_m[1]) / 1024
            unit = (Path('/proc') / str(pid) / 'cgroup').read_text().strip().rsplit('/', 1)[-1]
            units = gpus[i]['units']
            units[unit] = units.get(unit, 0) + value
        except (OSError, ValueError, KeyError):
            pass
    mem = {
        k: int(v.split()[0]) / 1024**2
        for k, v in (l.split(':', 1) for l in Path('/proc/meminfo').read_text().splitlines())
        if k in ['MemTotal', 'MemAvailable', 'SwapTotal', 'SwapFree']
    }
    pending = {g: 0.0 for g in gpus}
    for r in read(Path('/dev/shm/rdhint_gpu_reservations.json')) or []:
        if time.time() - r['at'] >= 5400:
            continue
        name = r['unit']
        name = name if name.endswith('.service') else name + '.service'
        if time.time() - r['at'] > 120 and not active(name.removesuffix('.service')):
            continue
        gpu = int(r['gpu'])
        used = gpus.get(gpu, {}).get('units', {}).get(name, 0)
        pending[gpu] = pending.get(gpu, 0) + max(0, r['need_gib'] - used)
    for g in gpus:
        gpus[g]['pending_gib'] = pending.get(g, 0)
    try:
        local_free = shutil.disk_usage(LOCAL).free / 1024**3
    except FileNotFoundError:
        LOCAL.mkdir(parents=True, exist_ok=True)
        local_free = shutil.disk_usage(LOCAL.parent).free / 1024**3
    return {
        'at': time.time(),
        'gpus': gpus,
        'memory_gib': mem,
        'loadavg': Path('/proc/loadavg').read_text().strip(),
        'disk_free_gib': local_free,
        'home_free_gib': shutil.disk_usage(Path.home()).free / 1024**3,
        'tmpfs_free_gib': shutil.disk_usage('/dev/shm').free / 1024**3,
    }


def choose_gpu(state, need, floor=3.5):
    choices = [(int(g), v) for g, v in state['gpus'].items() if v['free_gib'] - v.get('pending_gib', 0) >= need + floor]
    choices.sort(key=lambda x: (x[1]['used_gib'] / x[1]['total_gib'] >= .85, -(x[1]['free_gib'] - x[1].get('pending_gib', 0))))
    return choices[0][0] if choices else None


def need_for_host(job, host):
    return job.get('need_gib_by_host', {}).get(host, job['need_gib'])


def validate_result(result, job):
    official = result.get('official_result') or {}
    detail = (official.get('details') or {}).get('0') or {}
    reason, score = result.get('termination_reason'), result.get('score')
    ticks, budget, success = result.get('action_count'), result.get('official_budget'), result.get('success')
    if (result.get('state') != 'complete' or type(score) not in (int, float) or not 0 <= score <= 1
            or type(ticks) is not int or type(budget) is not int or not 0 <= ticks <= budget or budget <= 0
            or type(success) is not bool or detail.get('success') is not success):
        return False
    terminal = (reason == 'full_score' and score == 1 and success
                or reason == 'max_ticks' and ticks == budget)
    return (terminal and result.get('task') == job['task']
            and result.get('case_id') == job['row']['case_id']
            and result.get('layout_sha256') == job['row']['layout_sha256']
            and result.get('eval_seed') == job['seed'] and detail.get('layout_id') == job['instance']
            and detail.get('score') == score and type(official.get('score')) in (int, float)
            and math.isclose(official['score'], score * 100, rel_tol=1e-9, abs_tol=1e-7)
            and (result.get('physics_audit') or {}).get('violations') == 0)
