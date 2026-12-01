"""Resource sampling and fail-closed admission for the five owned RoboDojo groups.

The guard never stops, freezes, resets, or scores a scene and never deletes data.
New admissions use the same checks under the existing shared GPU launch lock.
"""
from __future__ import annotations
from pathlib import Path
import argparse
import json
import math
import os
import time

GIB = 1024**3
BASE = Path(os.environ.get('ROBOHARNESS_OUTPUT_ROOT', Path.home()))
STATE = Path(os.environ.get('ROBOHARNESS_GUARD_STATE', Path.home() / '.local/state/roboharness-resource-guard'))
GROUPS = tuple(c for c in os.environ.get('ROBOHARNESS_GUARD_CAMPAIGNS', '').split(',') if c)
POLICY = {
    'ssd_floor_gib': 80, 'ssd_warning_gib': 120,
    'output_floor_gib': 200, 'output_warning_gib': 400,
    'tmpfs_floor_gib': 16, 'tmpfs_warning_gib': 24,
    'free_inode_floor_fraction': 0.05, 'free_inode_warning_fraction': 0.10,
    'ram_base_gib': 24, 'ram_per_loader_gib': 6,
    'swap_floor_gib': 32, 'forecast_minutes': 60,
    'status_max_age_s': 180,
}


def read(path):
    try:
        value = json.loads(Path(path).read_text())
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+f'.{os.getpid()}.{time.monotonic_ns()}.tmp')
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def filesystem(path, role):
    stat = os.stat(path)
    value = os.statvfs(path)
    return {
        'path': str(path), 'role': role, 'device': stat.st_dev,
        'free_gib': value.f_bavail*value.f_frsize/GIB,
        'total_gib': value.f_blocks*value.f_frsize/GIB,
        'free_inode_fraction': value.f_favail/value.f_files if value.f_files else None,
        'free_inodes': value.f_favail if value.f_files else None,
        'read_only': bool(value.f_flag & os.ST_RDONLY),
    }


def collect(host):
    result = {'host': host, 'at': time.time(), 'filesystems': [], 'errors': [],
              'loading': 0, 'worker_freshness': [], 'owned_cgroup_events': {}}
    devices = set()
    for path, role in [(str(Path.home()), 'ssd'), ('/dev/shm', 'tmpfs'), (str(BASE), 'output')]:
        try:
            row = filesystem(path, role)
            if row['device'] in devices:
                continue
            result['filesystems'].append(row)
            devices.add(row['device'])
        except OSError as exc:
            result['errors'].append({'path': path, 'error': str(exc)})
    mem = {k: int(v.split()[0])/1024**2 for k, v in
           (line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())
           if k in ['MemAvailable', 'SwapTotal', 'SwapFree', 'Dirty', 'Writeback']}
    result['memory_gib'] = mem
    result['pressure'] = {}
    for kind in ['memory', 'io']:
        try:
            result['pressure'][kind] = {
                fields[0]: {k: float(v) for k, v in (f.split('=') for f in fields[1:])}
                for fields in (line.split() for line in Path('/proc/pressure', kind).read_text().splitlines())
            }
        except (OSError, ValueError):
            result['pressure'][kind] = None
    result['vmstat'] = {k: int(v) for k, v in
                        (line.split() for line in Path('/proc/vmstat').read_text().splitlines())
                        if k in ['pswpin', 'pswpout', 'oom_kill']}
    for name in GROUPS:
        worker = read(BASE/name/'campaigns'/host/'worker-status.json')
        age = result['at']-worker.get('at', 0)
        result['worker_freshness'].append({'group': name, 'age_s': age})
        if 0 <= age < 120:
            result['loading'] += int(worker.get('loading', 0))
        else:
            result['errors'].append({'group': name, 'error': 'worker_loading_inventory_stale'})
        for row in worker.get('rows', []):
            if not row.get('unit_active') and not row.get('alive'):
                continue
            bid = row.get('batch_id', row.get('id', ''))
            if not bid or '/' in bid or not bid.startswith(('rdcl308', 'rdclhint16-')):
                continue
            uid = os.getuid()
            path = Path(f'/sys/fs/cgroup/user.slice/user-{uid}.slice/user@{uid}.service/app.slice')/(bid+'.service')/'memory.events'
            try:
                result['owned_cgroup_events'][bid] = {k: int(v) for k, v in
                                                     (line.split() for line in path.read_text().splitlines())}
            except OSError:
                pass
    return result


def depletion_rate(history, row, now):
    # Prefer five-minute observations to avoid extrapolating a single loader's
    # write burst indefinitely. Only compare the same device and filesystem role.
    samples = []
    for sample in history:
        elapsed = now-sample.get('at', now)
        if not 300 <= elapsed <= 3600:
            continue
        previous = next((p for p in sample.get('filesystems', [])
                         if p.get('device') == row['device'] and p.get('role') == row['role']), None)
        if previous:
            samples.append(max(0, (previous['free_gib']-row['free_gib'])/(elapsed/60)))
    return max(samples, default=0)


def evaluate(sample, history=(), previous=None):
    reasons, warnings = [], []
    previous = previous or {}
    if sample.get('errors'):
        reasons.append('resource_or_loading_probe_unknown')
    for row in sample.get('filesystems', []):
        role = row['role']
        floor = POLICY['ssd_floor_gib'] if role == 'ssd' else POLICY['output_floor_gib'] if role == 'output' else POLICY['tmpfs_floor_gib']
        warning = POLICY['ssd_warning_gib'] if role == 'ssd' else POLICY['output_warning_gib'] if role == 'output' else POLICY['tmpfs_warning_gib']
        # Reserve the pending load peaks before any additional admission.
        if role == 'ssd':
            floor += 2*(sample.get('loading', 0)+1)
        if role == 'tmpfs':
            floor += 2*(sample.get('loading', 0)+1)
        row['depletion_gib_per_min'] = depletion_rate(history, row, sample['at'])
        row['floor_gib'] = floor
        row['forecast_floor_in_minutes'] = ((row['free_gib']-floor)/row['depletion_gib_per_min']
                                           if row['depletion_gib_per_min'] > 0 else None)
        if row['read_only']:
            reasons.append(role+':filesystem_read_only')
        if row['free_gib'] < floor:
            reasons.append(role+':below_reserved_space')
        elif row['forecast_floor_in_minutes'] is not None and row['forecast_floor_in_minutes'] < POLICY['forecast_minutes']:
            reasons.append(role+':forecast_reserve_under_60_minutes')
        if row['free_gib'] < warning:
            warnings.append(role+':low_space')
        fraction = row['free_inode_fraction']
        # NFS may report total_inodes=0: this means unavailable, never zero free.
        if fraction is not None and fraction < POLICY['free_inode_floor_fraction']:
            reasons.append(role+':inode_reserve')
        elif fraction is not None and fraction < POLICY['free_inode_warning_fraction']:
            warnings.append(role+':low_inodes')
    mem = sample['memory_gib']
    ram_floor = POLICY['ram_base_gib']+POLICY['ram_per_loader_gib']*(sample.get('loading', 0)+1)
    if mem['MemAvailable'] < ram_floor:
        reasons.append('ram:loading_reserve')
    elif mem['MemAvailable'] < ram_floor+12:
        warnings.append('ram:low_headroom')
    if mem['SwapTotal'] > 0 and mem['SwapFree'] < POLICY['swap_floor_gib']:
        reasons.append('swap:reserve')
    elif mem['SwapTotal'] > 0 and mem['SwapFree'] < 64:
        warnings.append('swap:low_headroom')
    pressure = (sample.get('pressure', {}).get('memory') or {}).get('full', {}).get('avg60')
    if pressure is not None and pressure >= 20:
        reasons.append('ram:sustained_pressure')
    elif pressure is not None and pressure >= 5:
        warnings.append('ram:pressure')
    prior_events = previous.get('owned_cgroup_events', {})
    incidents = []
    for bid, events in sample.get('owned_cgroup_events', {}).items():
        prior = prior_events.get(bid)
        if prior is not None and events.get('oom_kill', 0) > prior.get('oom_kill', 0):
            incidents.append({'batch_id': bid, 'oom_kill_delta': events['oom_kill']-prior.get('oom_kill', 0)})
    if incidents:
        reasons.append('owned_scene:new_oom_kill')
    return {'admission_allowed': not reasons, 'reasons': reasons, 'warnings': warnings,
            'new_oom_incidents': incidents, 'ram_floor_gib': ram_floor,
            'scope': 'new_admissions_only', 'live_scenes_stopped': 0, 'data_deleted': False}


def admission_guard(campaign):
    campaign = Path(campaign)
    if campaign.parent.parent.name not in GROUPS:
        return None
    host = campaign.name
    monitor = read(STATE/host/'status.json')
    if not 0 <= time.time()-monitor.get('at', 0) < POLICY['status_max_age_s']:
        return 'resource guard: minute sampler unavailable/stale; preserve running scenes'
    try:
        current = collect(host)
        verdict = evaluate(current, monitor.get('history', []), monitor)
        return 'resource guard: '+', '.join(verdict['reasons']) if not verdict['admission_allowed'] else None
    except (OSError, ValueError, KeyError) as exc:
        return 'resource guard: probe unavailable: '+str(exc)


def main(host):
    folder = STATE/host
    previous = read(folder/'status.json')
    sample = collect(host)
    history = [h for h in previous.get('history', []) if 0 < sample['at']-h['at'] <= 10800]
    verdict = evaluate(sample, history, previous)
    recent = {'at': sample['at'], 'filesystems': [{k: row[k] for k in ['role', 'device', 'free_gib']}
                                                for row in sample['filesystems']]}
    history = (history+[recent])[-181:]
    result = {**sample, **verdict, 'policy': POLICY, 'history': history}
    write(folder/'status.json', result)
    if previous.get('reasons') != result['reasons'] or previous.get('warnings') != result['warnings'] or verdict['new_oom_incidents']:
        event = {k: result[k] for k in ['at', 'host', 'reasons', 'warnings', 'admission_allowed', 'new_oom_incidents']}
        # Bounded own audit storage: rotating metadata only, no user artifacts.
        log = folder/'events.jsonl'
        if log.exists() and log.stat().st_size > 2*1024**2:
            log.replace(folder/'events.previous.jsonl')
        with log.open('a') as stream:
            stream.write(json.dumps(event)+'\n')
    print(json.dumps({k: result[k] for k in ['at', 'host', 'admission_allowed', 'reasons', 'warnings', 'loading', 'filesystems', 'memory_gib', 'new_oom_incidents']}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', required=True)
    main(parser.parse_args().host)
