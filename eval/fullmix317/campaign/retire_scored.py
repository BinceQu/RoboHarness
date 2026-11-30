"""Verify scored episode evidence before releasing its private local files."""

import argparse
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import sys
from threading import Lock
import time

from fleet_common import E, LOCAL, SIM, read, validate_result, write

sys.path.insert(0, str(SIM / 'shared_live'))
from archive_copy import copy_tree_verified, file_digest
from retired_archive import remove_private_workspace, tracked_alive, unit_released


KIT = Path('/dev/shm/rdhint-fm317repro-kit')
CLEANUP_LOCK = Lock()
EVIDENCE = {
    '.runtime', '.session.json', 'AGENTS.md', 'README.md', 'perception',
    'requirements.txt', 'robot_config', 'scratch', 'session.py', 'skills',
    'tool_call_history', 'tools',
}


def assert_released(batch, paths):
    children = read(batch / 'children.json')
    if not unit_released(batch.name) or any(tracked_alive(child) for child in children.values()):
        raise RuntimeError('session still has a live process')
    for process in Path('/proc').iterdir():
        if not process.name.isdecimal():
            continue
        try:
            if process.stat().st_uid != os.getuid():
                continue
            links = [process / 'cwd', process / 'root', *(process / 'fd').iterdir()]
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        for link in links:
            try:
                target = Path(os.readlink(link).removesuffix(' (deleted)'))
            except (FileNotFoundError, PermissionError, ProcessLookupError):
                continue
            if any(target.is_relative_to(path) for path in paths):
                raise RuntimeError(f'process {process.name} still references {target}')


@contextmanager
def retirement_lock(batch):
    directory = LOCAL / 'retire-case-locks'
    directory.mkdir(exist_ok=True)
    with (directory / (batch.name + '.lock')).open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            yield True


def retire(campaign, batch, job, copier=copy_tree_verified):
    receipt_path = batch / 'retired-evidence.json'
    previous = read(receipt_path)
    if previous.get('cleanup_complete'):
        return
    result_path = batch / 'results/slot-0.json'
    result = read(result_path)
    if not validate_result(result, job) or read(batch / 'supervisor_result.json').get('state') != 'complete':
        return
    manifest = read(batch / 'manifest.json')
    row, = manifest['cases']
    run_id = batch.name + '-s00'
    workspace = LOCAL / 'workspaces' / batch.name / 'ARX_X5'
    agent = campaign / 'agents' / run_id
    kit = KIT / batch.name
    temp = Path('/tmp') / job['id']
    clock = LOCAL / 'evaluation-clocks' / run_id
    spool = LOCAL / 'recordings' / batch.name
    if (not batch.name.startswith(job['id']) or batch.parent != campaign / 'batches'
            or row['run_id'] != run_id or Path(row['workspace']) != workspace
            or Path(row['agent_dir']) != agent or Path(manifest['kit_root']) != kit):
        raise RuntimeError('manifest and private runtime paths disagree')
    paths = (workspace, kit, temp, clock)
    if any(p.exists() and (p.is_symlink() or p.resolve() != p or p.stat().st_uid != os.getuid())
           for p in paths):
        raise RuntimeError('unexpected path ownership or symlink')
    if not unit_released(batch.name):
        return
    if spool.exists() and any(p.is_file() for p in spool.rglob('*')):
        raise RuntimeError('recording spool still has unpublished data')
    assert_released(batch, paths)
    required = [batch / 'manifest.json', result_path, agent / 'prompt.txt',
                agent / 'session-binding.json', agent / 'pi/llm_trace/requests.jsonl',
                *sorted((agent / 'pi/pi-sessions').glob('*.jsonl'))]
    if len(required) < 6 or not all(p.is_file() and p.stat().st_size for p in required):
        raise RuntimeError('result or native Pi evidence missing')
    published = {str(p.relative_to(campaign)): file_digest(p) for p in required}
    if workspace.is_dir():
        if not (workspace / '.runtime/artifacts').is_dir() or not (workspace / 'tool_call_history').is_dir():
            raise RuntimeError('original observations or action history are missing')
        scratch_exclusions = ('.runtime/compile', '.runtime/cache', '.runtime/plan.key')
        exclude = tuple(p.name for p in workspace.iterdir() if p.name not in EVIDENCE) + scratch_exclusions
        for name in EVIDENCE:
            origin = workspace / name
            if not origin.exists():
                continue
            nodes = (origin, *origin.rglob('*')) if origin.is_dir() else (origin,)
            for node in nodes:
                if node.is_symlink() and not node.resolve().is_relative_to(workspace):
                    raise RuntimeError(f'evidence depends on external generated file: {node}')
        stats = copier(workspace, agent / 'workspace', exclude, preserve_links=True)
        previous = {'at': time.time(), 'case_id': row['case_id'], 'run_id': run_id,
                    'source': str(workspace), 'destination': str(agent / 'workspace'),
                    'excluded_workspace_paths': sorted(exclude), 'published_sha256': published, **stats}
        if (clock / 'clock.json').is_file():
            clock_value = read(clock / 'clock.json')
            if clock_value.get('run_id') != run_id:
                raise RuntimeError('evaluator clock identity mismatch')
            write(agent / 'evaluator-clock-final.json', clock_value)
        write(receipt_path, previous)
    elif not previous or published != previous.get('published_sha256'):
        raise RuntimeError('no matching verified archive for removed workspace')
    # Keep deletions and the corresponding disk-space measurements sequential.
    with CLEANUP_LOCK:
        assert_released(batch, paths)
        released = []
        free_before = {str(root): os.statvfs(root).f_bavail * os.statvfs(root).f_frsize
                       for root in (LOCAL, Path('/dev/shm'))}
        for path in paths:
            if path.is_dir():
                remove_private_workspace(path)
                released.append(str(path))
        delta = {root: os.statvfs(root).f_bavail * os.statvfs(root).f_frsize - before
                 for root, before in free_before.items()}
        write(receipt_path, {**previous, 'cleanup_complete': True, 'cleanup_at': time.time(),
                             'removed_paths': released, 'observed_free_space_delta_bytes': delta})
    print(f'{batch.name}: {len(released)} local paths released', flush=True)


def retire_candidate(campaign, batch, job):
    try:
        with retirement_lock(batch) as locked:
            if locked:
                retire(campaign, batch, job)
    except (OSError, RuntimeError, ValueError) as error:
        write(batch / 'retired-evidence-error.json', {'at': time.time(), 'error': str(error)})
        print(f'{batch.name}: {error}', file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('host')
    args = parser.parse_args()
    campaign = E / 'campaigns' / args.host
    jobs = {j['id']: j for j in read(E / 'PLAN.json')['jobs']}
    with (LOCAL / 'retire-scored.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        candidates = []
        for path in sorted((campaign / 'attempts').glob('rdhint-fm317repro-*.json')):
            candidate = read(path).get('batch_id')
            if path.stem not in jobs or not candidate or Path(candidate).name != candidate or not candidate.startswith(path.stem):
                continue
            batch = campaign / 'batches' / candidate
            if (read(batch / 'supervisor_result.json').get('state') == 'complete'
                    and not read(batch / 'retired-evidence.json').get('cleanup_complete')):
                candidates.append((batch, jobs[path.stem]))
        for batch, job in candidates:
            retire_candidate(campaign, batch, job)


if __name__ == '__main__':
    main()
