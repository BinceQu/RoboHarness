"""Admit isolated RoboDojo scenes with GPU, RAM, disk, and PSI safety guards."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from fleet_common import E, H, LOCAL, SIM, alive, choose_gpu, need_for_host, read, resources, validate_result, write
from robodojo_fullmix_resources import host_wait, pi_admission


def reclaim_cold_pages(rows):
    """Free RAM for admission using only this campaign's ready cgroups."""
    for kind, limit in (('memory', 1.5), ('io', 8)):
        psi_path = Path('/proc/pressure', kind)
        if not psi_path.exists():
            continue
        full = next(line for line in psi_path.read_text().splitlines() if line.startswith('full '))
        if float(full.split()[1].split('=')[1]) >= limit:
            return
    reclaimable = []
    for row in rows:
        if not (row['alive'] and row['ready'] and row['agent_alive']):
            continue
        try:
            group = (Path('/proc') / str(row['simulator_pid']) / 'cgroup').read_text().split('::', 1)[1].strip()
            if Path(group).name != row['batch_id'] + '.service':
                continue
            cg = Path('/sys/fs/cgroup') / group.lstrip('/')
            stats = dict(line.split() for line in (cg / 'memory.stat').read_text().splitlines())
            inactive = int(stats['inactive_anon'])
            if inactive >= 1024**3:
                reclaimable.append((inactive, cg))
        except (OSError, IndexError, ValueError, KeyError):
            continue
    deadline = time.monotonic() + 5
    for _, cg in sorted(reclaimable, reverse=True):
        if time.monotonic() >= deadline:
            break
        try:
            subprocess.run(
                ['timeout', '1', '/bin/sh', '-c', 'echo 268435456 > "$1/memory.reclaim"', 'sh', str(cg)],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=2,
            )
        except (OSError, subprocess.TimeoutExpired):
            continue


def identity(pid):
    try:
        stat = (Path('/proc') / str(pid) / 'stat').read_text().rsplit(')', 1)[1].split()
        return {'pid': pid, 'start_ticks': int(stat[19])} if stat[0] != 'Z' else None
    except OSError:
        return None


def state(host, job, active_units):
    C = E / 'campaigns' / host
    a = read(C / 'attempts' / f"{job['id']}.json")
    bid = a.get('batch_id', job['id'])
    b = C / 'batches' / bid
    m = read(b / 'manifest.json')
    r = read(b / 'results/slot-0.json')
    p = read(b / 'phase.json')
    owned = read(b / 'owned_processes.json')
    row = (m.get('cases') or [{}])[0]
    run = Path(row.get('agent_dir', '/nonexistent'))
    agent = read(run / 'live-agent.json')
    binding = read(run / 'session-binding.json')
    child = read(b / 'children.json').get('simulator')
    simlive = bool(child and identity(child['pid']) == child)
    unit = bool(a and bid + '.service' in active_units)
    valid = validate_result(r, job)
    ready = read(b / 'events/slot-0.json').get('state') == 'ready' and simlive
    status = 'queued' if not a else 'loading' if unit else 'infrastructure_error'
    if unit and ready:
        status = 'running' if agent.get('state') == 'running' else 'waiting_for_model'
    error = read(b / 'supervisor_result.json').get('error') or read(run / 'agent-error.json').get('error')
    if r and not valid:
        error = error or r.get('reason') or r.get('termination_reason')
    counts = p.get('action_counts')
    if counts is None and r and not valid:
        counts = read(b / 'result.json').get('action_counts')
    if valid:
        status = 'complete'
    elif r:
        status = 'invalid_result'
    if error and not unit and not r:
        status = 'infrastructure_error'
    return {
        'id': job['id'], 'batch_id': bid, 'task': job['task'], 'rank': job['rank'],
        'seed': job['seed'], 'instance': job['instance'], 'group': 'clean_sft', 'host': host,
        'state': status, 'alive': unit and simlive, 'unit_active': unit, 'ready': ready,
        'agent_started': bool(binding),
        'agent_alive': bool(unit and agent.get('state') == 'running' and alive(agent.get('pid'), job['id'])),
        'score': r.get('score') if valid else None,
        'actions': r.get('action_count', 0) if valid else sum(counts or []),
        'gpu': m.get('gpu'), 'workspace': row.get('workspace'), 'agent_dir': row.get('agent_dir'),
        'run_id': row.get('run_id'), 'batch': str(b), 'phase': p.get('phase'),
        'simulation_tick': p.get('simulation_tick'), 'mean_step_s': p.get('mean_step_s'),
        'official_budget': m.get('budget'), 'model': binding.get('model'),
        'simulator_pid': owned.get('simulator'), 'simulator_identity': child,
        'agent_pid': agent.get('pid') if unit else None, 'error': error,
        'attempt': a.get('attempt', 0), 'admitted_at': a.get('at'),
    }


def current_units():
    result = subprocess.check_output(
        ['systemctl', '--user', 'list-units', '--type=service', '--no-legend', '--plain',
         '--state=active,reloading,activating,deactivating', 'rdhint-fm317repro-*.service'],
        text=True, timeout=8,
    )
    return {line.split()[0] for line in result.splitlines() if line.split()}


def simulator_resident_gib(row):
    try:
        child = row['simulator_identity']
        if row['alive'] and identity(child['pid']) == child:
            proc = Path('/proc') / str(child['pid'])
            group = (proc / 'cgroup').read_text().split('::', 1)[1].strip()
            cg = Path('/sys/fs/cgroup') / group.lstrip('/')
            if cg.name == row['batch_id'] + '.service':
                return int((cg / 'memory.current').read_text()) / 1024**3
    except (OSError, IndexError, KeyError, TypeError, ValueError):
        pass
    return None


def ram_required_for_admission(loading):
    peak = 8
    reserve = 8
    required = reserve + peak
    for row in loading:
        resident = simulator_resident_gib(row) or 0
        required += max(2, peak - resident)
    return required


def main(host):
    C = E / 'campaigns' / host
    C.mkdir(parents=True, exist_ok=True)
    (C / 'batches').mkdir(exist_ok=True)
    lock = (C / 'worker.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    os.environ.update(RDLIVE_HARNESS=str(H), RDLIVE_CAMPAIGN=str(C), RDLIVE_LOCAL=str(LOCAL))
    sys.path[:0] = [str(SIM / 'shared_live'), str(H)]
    from shared_gpu import guarded_launch, load_guard
    from guard_campaigns import AdmissionLockBusy, nonblocking_launch_lock

    last_resources = {}
    last_reclaim = last_retire = 0
    retirement = None
    while True:
        try:
            plan = read(E / 'PLAN.json')
            assigned = read(E / 'assignments' / f'{host}.json').get('jobs', [])
            jobs = [j for j in plan['jobs'] if j['id'] in assigned]
            active_units = current_units()
            rows = [state(host, j, active_units) for j in jobs]
            loading = [r for r in rows if r['unit_active'] and not r['ready']]

            user_pause = read(E / 'USER_PAUSED.json')
            if user_pause:
                current_binding = read(C / 'model-bindings.json')
                if current_binding.get('enabled'):
                    write(C / 'model-bindings.json', {**current_binding, 'enabled': False, 'user_paused': user_pause})
                for row in rows:
                    b = Path(row['batch'])
                    children = read(b / 'children.json')
                    matching = lambda child: bool(child and identity(child['pid']) == {'pid': child['pid'], 'start_ticks': child['start_ticks']})
                    simlive = matching(children.get('simulator'))
                    driverlive = matching(children.get('driver'))
                    brokerlive = matching(children.get('broker'))
                    run = Path(row.get('agent_dir') or '/nonexistent')
                    agent = read(run / 'live-agent.json')
                    agentlive = bool(agent.get('pid') and alive(agent['pid'], row['id']))
                    row.update(simulator_alive=simlive, driver_alive=driverlive, broker_alive=brokerlive, agent_alive=agentlive)
                    if row['state'] != 'complete':
                        row.update(
                            pause_previous_state=row['state'],
                            state='pausing_by_user' if row['unit_active'] or simlive or driverlive or brokerlive or agentlive else 'paused_by_user',
                            user_paused=True,
                            pause_reason=user_pause['reason'],
                            not_a_submission=True,
                        )
                before = read(C / 'worker-status.json')
                write(C / 'worker-status.json', {
                    **before, 'host': host, 'at': time.time(), 'rows': rows,
                    'loading': sum(r.get('simulator_alive', False) and not r['ready'] for r in rows),
                    'loaded': sum(r.get('simulator_alive', False) and r['ready'] for r in rows),
                    'agents': sum(r['agent_alive'] for r in rows),
                    'live': sum(r.get('simulator_alive', False) for r in rows),
                    'wait': 'paused_by_user', 'user_paused': user_pause,
                    'model_bound': False, 'release': 'paused_by_user',
                })
                time.sleep(3)
                continue

            binding = read(E / 'MODEL_BINDING.json')
            release = read(E / 'RELEASE.json')
            if (binding.get('ready') and binding.get('urls', {}).get(host) and release.get('state') == 'committed'
                    and release.get('release_policy') in {'individual_scene_ready_after_model_binding', 'isolated_harness_v2_after_model_binding'}
                    and release.get('fingerprint') == binding.get('fingerprint')):
                model = {
                    'model': binding['model'],
                    'base_url': binding['urls'][host].removesuffix('/v1'),
                    'checkpoint_fingerprint': binding['fingerprint'],
                    'ready': True,
                }
                binding_path = C / 'model-bindings.json'
                binding_payload = {'round_id': plan['id'], 'enabled': True, 'models': {g: model for g in plan['groups']}}
                if read(binding_path) != binding_payload:
                    write(binding_path, binding_payload)
                for r in rows:
                    if not r['unit_active']:
                        continue
                    batch = Path(r['batch'])
                    if not read(batch / 'manifest.json').get('cases') or (batch / 'stop.json').exists():
                        continue
                    release_path = C / 'releases' / f"{r['batch_id']}.json"
                    release_payload = {
                        'round_id': plan['id'],
                        'model_role': 'clean_sft',
                        'checkpoint_fingerprint': binding['fingerprint'],
                        'checkpoint_fingerprints': {'clean_sft': binding['fingerprint']},
                    }
                    if read(release_path) != release_payload:
                        write(release_path, release_payload)
                    release_receipt = batch / 'model-release.json'
                    if read(release_receipt).get('fingerprint') != binding['fingerprint']:
                        write(release_receipt, {'fingerprint': binding['fingerprint'], 'at': time.time()})

            try:
                with nonblocking_launch_lock('/dev/shm/rdhint_launch.lock'):
                    for r in rows:
                        if r['admitted_at'] and (r['ready'] or not r['unit_active']):
                            load_guard().reserve(r['batch_id'] + '.service', r.get('gpu') or 0, 0)
            except AdmissionLockBusy:
                pass

            pending = []
            for job, row in zip(jobs, rows):
                previous_attempt = read(C / 'attempts' / f"{job['id']}.json")
                if row['state'] == 'infrastructure_error' and previous_attempt.get('attempt', 0) >= 2:
                    approval_path = C / 'reviewed-retries' / (job['id'] + '.json')
                    try:
                        approval = json.loads(approval_path.read_text())
                    except (OSError, ValueError):
                        approval = {}
                    if not (approval.get('prior_attempt') == row['batch_id'] and approval.get('verified_fix')
                            and approval.get('official_submission') is False):
                        continue
                limits = pi_admission(C, host, job, row, need_for_host(job, host), plan['gpu_floor_gib'])
                if limits is not None:
                    pending.append((job, *limits))

            wait = None
            try:
                res = resources()
                allowed = plan['hosts'][host]['gpus']
                res['gpus'] = {g: v for g, v in res['gpus'].items() if g in allowed}
                last_resources = res
            except (OSError, subprocess.SubprocessError) as error:
                res = last_resources
                snapshot_age = time.time() - float((last_resources or {}).get('at', 0))
                if not res or snapshot_age > 120:
                    wait = f'resource probe unavailable ({type(error).__name__})'

            all_loading = len(loading)
            mem = res.get('memory_gib', {})
            ram_required = ram_required_for_admission(loading)
            if pending:
                blocked = wait or host_wait(E, all_loading, ram_required_gib=ram_required)
                if blocked:
                    wait = blocked
                elif all_loading >= plan['hosts'][host]['loading_limit']:
                    wait = 'loading_peak_limit'
                elif mem['MemAvailable'] < 12 + 4 * (all_loading + 1):
                    wait = 'ram_loading_reserve'
                elif mem['SwapFree'] < 12 and mem['MemAvailable'] < 64 + 4 * (all_loading + 1):
                    wait = 'swap_floor'
                elif res['disk_free_gib'] < 12 + .3 * (len(loading) + 1):
                    wait = 'disk_loading_reserve'
                else:
                    pair = next(((job, gpu, need, floor) for job, need, floor in pending
                                 if (gpu := choose_gpu(res, need, floor)) is not None), None)
                    if pair:
                        job, gpu, need, floor = pair
                        previous = read(C / 'attempts' / f"{job['id']}.json")
                        attempt = previous.get('attempt', 0) + 1
                        bid = job['id'] if attempt == 1 else job['id'] + '-i' + str(attempt)
                        batch = C / 'batches' / bid
                        write(batch / 'manifest.json', {'id': bid, 'gpu': gpu, 'task': job['task'], 'admission_placeholder': True, 'cases': []})

                        def launch():
                            write(batch / 'admitted.json', {
                                'at': time.time(), 'gpu': gpu, 'need_gib': need, 'gpu_floor_gib': floor,
                                'job_id': job['id'], 'unit': bid + '.service', 'previous_attempt': previous.get('batch_id'),
                            })
                            command = [sys.executable, str(E / 'supervisor.py'), host, job['id'], str(gpu), bid]
                            subprocess.run([
                                'systemd-run', '--user', '--unit=' + bid, '--collect',
                                '--property=MemoryAccounting=yes', '--setenv=RD_CLEAN_HOST=' + host,
                                '--property=MemoryHigh=8G', '--property=MemoryMax=28G',
                                '--property=MemorySwapMax=64G', '--property=RuntimeMaxSec=infinity',
                                '--property=TimeoutStopSec=60', '--property=TasksMax=2048',
                                *command,
                            ], check=True, timeout=20)
                            receipt = {'attempt': attempt, 'batch_id': bid, 'gpu': gpu, 'at': time.time(), 'previous_attempt': previous.get('batch_id')}
                            write(C / 'attempt-history' / f'{bid}.json', receipt)
                            write(C / 'attempts' / f"{job['id']}.json", receipt)

                        ok, why = guarded_launch(bid + '.service', gpu, need, floor, launch)
                        wait = None if ok else why
                        if ok:
                            print('ADMITTED', bid, gpu, flush=True)
                    else:
                        wait = 'gpu_headroom'

            write(C / 'worker-status.json', {
                'host': host, 'at': time.time(), 'rows': rows, 'resources': res,
                'loading': len(loading), 'loaded': sum(r['ready'] and r['alive'] for r in rows),
                'agents': sum(r['agent_alive'] for r in rows), 'live': sum(r['alive'] for r in rows),
                'wait': wait, 'model_bound': read(E / 'MODEL_BINDING.json').get('ready', False),
                'release': read(E / 'RELEASE.json').get('state', 'held'),
            })
            if (pending and mem.get('MemAvailable', float('inf')) < ram_required + 8
                    and mem.get('SwapFree', 0) >= 66 and time.monotonic() - last_reclaim >= 20):
                last_reclaim = time.monotonic()
                reclaim_cold_pages(rows)
            if (time.monotonic() - last_retire >= 45 and (retirement is None or retirement.poll() is not None)
                    and any(r['state'] == 'complete' and not r['unit_active']
                            and not read(Path(r['batch']) / 'retired-evidence.json').get('cleanup_complete') for r in rows)):
                last_retire = time.monotonic()
                retirement = subprocess.Popen([sys.executable, '-B', str(E / 'retire_scored.py'), host], cwd=E)
        except Exception:
            traceback.print_exc()
        time.sleep(3)


if __name__ == '__main__':
    main(sys.argv[1])
