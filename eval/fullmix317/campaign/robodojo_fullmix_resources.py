"""Host resource checks for RoboDojo campaign admission."""
import json
import os
from pathlib import Path
import shutil
import subprocess

GIB = 1024**3
_timed_out_gpu_probe = None


def smi_output(arguments, timeout):
    global _timed_out_gpu_probe
    if _timed_out_gpu_probe is not None:
        if _timed_out_gpu_probe.poll() is None:
            raise subprocess.TimeoutExpired(_timed_out_gpu_probe.args, timeout)
        _timed_out_gpu_probe = None

    command = ['nvidia-smi', *arguments]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, text=True)
    try:
        stdout, _ = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        _timed_out_gpu_probe = process
        process.kill()
        process.stdout.close()
        raise
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, command, output=stdout)
    return stdout


def pi_admission(campaign, host, job, row, need_gib, floor_gib):
    """Apply evidence-based retry headroom without changing the scene or sampler."""
    if row['state'] == 'queued':
        return need_gib, floor_gib
    if row['state'] not in ('infrastructure_error', 'invalid_result') or row['unit_active']:
        return None
    approval_path = campaign / 'reviewed-retries' / (job['id'] + '.json')
    try:
        approval = json.loads(approval_path.read_text())
    except (OSError, ValueError):
        approval = {}
    if (approval.get('prior_attempt') == row['batch_id'] and approval.get('verified_fix')
            and approval.get('official_submission') is False):
        return (max(need_gib, approval.get('minimum_need_gib', 0)),
                max(floor_gib, approval.get('minimum_floor_gib', 0)))
    if row['attempt'] < 8 and not row['agent_started'] and row['actions'] == 0:
        return need_gib, floor_gib
    return None


def host_wait(root, loaders, *, ram_required_gib=None):
    memory = {}
    for line in Path('/proc/meminfo').read_text().splitlines():
        key, value = line.split(':', 1)
        if key in ('MemAvailable', 'SwapFree'):
            memory[key] = int(value.split()[0]) / 1024**2
    if ram_required_gib is None:
        ram_required_gib = 16 + 4 * (loaders + 1)
    if memory['MemAvailable'] < ram_required_gib:
        return 'RAM loading reserve'
    if memory['SwapFree'] < 30 and memory['MemAvailable'] < 48 + 2 * loaders:
        return 'Swap reserve below 30 GiB'
    for path, minimum in ((Path.home(), 16), (root, 40), (Path('/dev/shm'), 12)):
        stats = os.statvfs(path)
        if shutil.disk_usage(path).free < minimum * GIB:
            return f'{path} free space below {minimum} GiB'
        if stats.f_files and stats.f_favail / stats.f_files < .05:
            return f'{path} free inodes below 5%'
    for resource, level, limit in (('memory', 'full', 2), ('io', 'full', 60), ('cpu', 'some', 25)):
        psi_path = Path('/proc/pressure', resource)
        if not psi_path.exists():
            continue
        line = next(line for line in psi_path.read_text().splitlines()
                    if line.startswith(level + ' '))
        avg10 = float(line.split()[1].split('=')[1])
        if resource == 'memory' and memory['MemAvailable'] >= 64 and avg10 < 8:
            continue
        if avg10 >= limit:
            return f'{resource} PSI {avg10:.1f}%'
    return None
