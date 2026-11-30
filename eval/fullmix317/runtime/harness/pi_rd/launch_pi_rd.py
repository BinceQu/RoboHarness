"""Launch Pi inside a bubblewrap sandbox for one isolated RoboDojo episode.

The agent sees only its workspace, case directory, and read-only runtime binaries:
home directories are masked with empty tmpfs mounts and only the episode paths are
bound back in.
"""
import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

PI_AGENT = Path(__file__).resolve().parents[2] / 'pi_agent'
sys.path.insert(0, str(PI_AGENT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import trace_proxy  # noqa: E402
import session_tag  # noqa: E402

session_tag.install(trace_proxy)  # outermost: tags every request of this episode for the router

import flashnext_summary  # noqa: E402  (caller may override install before running)

if flashnext_summary.POLICY_FILE is not None or getattr(flashnext_summary.install, '__module__', '') != 'flashnext_summary':
    flashnext_summary.install(trace_proxy)

import launch  # noqa: E402  (imports the already patched trace_proxy)


def _split_paths(env_var: str) -> list[str]:
    raw = os.environ.get(env_var, '').strip()
    return [p for p in raw.split(os.pathsep) if p]


def _default_hidden(workspace: Path, case_dir: Path) -> list[str]:
    candidates = [str(Path.home())]
    home_resolved = str(Path.home().resolve())
    if home_resolved != candidates[0]:
        candidates.append(home_resolved)
    candidates.extend(_split_paths('ROBOT_SANDBOX_HIDE_PATHS'))
    seen = []
    for raw in candidates:
        p = Path(raw)
        if p.exists() and str(p) not in seen:
            seen.append(str(p))
    return seen


def _default_read_only() -> list[str]:
    candidates = [
        str(PI_AGENT),
        str(launch.PI_ROOT),
        str(launch.NODE_BIN.parent),
        str(Path.home() / '.local/opt'),
        *_split_paths('ROBOT_SANDBOX_RO_PATHS'),
    ]
    seen = []
    for raw in candidates:
        p = Path(raw)
        if p.exists() and str(p) not in seen:
            seen.append(str(p))
    return seen


def sandbox_args(workspace: Path, case_dir: Path) -> list:
    """Hide other episodes' files and process arguments without isolating tool sockets."""
    writable = {str(workspace.resolve()), str(case_dir.resolve().parent)}
    args = ['--unshare-pid', '--proc', '/proc', '--die-with-parent']
    for path in _default_hidden(workspace, case_dir):
        args += ['--tmpfs', path]
    for path in sorted(writable):
        args += ['--bind', path, path]
    for path in _default_read_only():
        args += ['--ro-bind', path, path]
    return args


def signal_sandbox(target, sig):
    """The bwrap info PID is its namespace reaper; forward to the actual agent."""
    deadline = time.monotonic() + 2
    while True:
        try:
            children = Path(f'/proc/{target}/task/{target}/children').read_text().split()
        except FileNotFoundError:
            raise ProcessLookupError(target) from None
        if children:
            break
        if time.monotonic() >= deadline:
            os.kill(target, signal.SIGKILL)
            return
        time.sleep(.01)
    for child in children:
        try:
            os.kill(int(child), sig)
        except ProcessLookupError:
            pass


def confine(argv):
    if not shutil.which('bwrap') or not os.environ.get('TMPDIR'):
        raise RuntimeError('RoboDojo requires bubblewrap and a private TMPDIR')
    known = argparse.ArgumentParser(add_help=False)
    known.add_argument('--workspace', type=Path)
    known.add_argument('--case-dir', type=Path)
    paths, _ = known.parse_known_args(argv)
    extra = sandbox_args(paths.workspace, paths.case_dir)
    paths.case_dir.mkdir(parents=True, exist_ok=True)
    (paths.case_dir / 'sandbox-policy.json').write_text(json.dumps({
        'policy': 'private_pid_proc_v1', 'requested_bwrap_args': extra,
        'network_namespace': 'shared_for_runtime_and_model_sockets',
        'launcher_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }, indent=2) + '\n')
    extension = None
    config = json.loads((paths.workspace / '.session.json').read_text())

    if config.get('shell_timeout_policy') == 'cohort_active_time_v1':
        source = Path(__file__).resolve().parent
        files = ['shared_bash.ts', 'shared_bash_clock.mjs']
        hashes = {name: hashlib.sha256((source / name).read_bytes()).hexdigest() for name in files}
        revision = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
        snapshot = paths.case_dir / 'extensions' / revision[:16]
        snapshot.mkdir(parents=True, exist_ok=True)
        for name in files:
            if not (snapshot / name).exists():
                shutil.copy2(source / name, snapshot / name)
            if hashlib.sha256((snapshot / name).read_bytes()).hexdigest() != hashes[name]:
                raise ValueError('Shell extension snapshot changed')
        extension = snapshot / 'shared_bash.ts'
        (paths.case_dir / 'shared-shell-clock.json').write_text(json.dumps({
            'policy': config['shell_timeout_policy'], 'files_sha256': hashes,
            'extension': str(extension), 'hard_wall_seconds': None,
            'max_timeout_seconds': config.get('bash_max_timeout_seconds'),
            'default_timeout_seconds': config.get('bash_default_timeout_seconds',
                os.environ.get('ROBOT_BASH_DEFAULT_TIMEOUT_SECONDS'))}, indent=2) + '\n')
    popen = launch.subprocess.Popen

    def masked(command, *args, **kwargs):
        if isinstance(command, list) and command[:4] == ['bwrap', '--dev-bind', '/', '/']:
            command = command[:4] + extra + command[4:]
        if extension is not None and isinstance(command, list) and str(launch.PI_CLI) in command:
            command = command + ['-e', str(extension)]
        return popen(command, *args, **kwargs)

    launch.subprocess = type(subprocess)('subprocess_confined')
    launch.subprocess.__dict__.update(subprocess.__dict__)
    launch.subprocess.Popen = masked
    launch.os = type(os)('os_confined')
    launch.os.__dict__.update(os.__dict__)
    launch.os.kill = signal_sandbox


def wait_integrity_hold(argv):
    known = argparse.ArgumentParser(add_help=False)
    known.add_argument('--case-dir', type=Path)
    known.add_argument('--resume', action='store_true')
    args, _ = known.parse_known_args(argv)
    if not args.resume or args.case_dir is None:
        return
    hold = args.case_dir.parent / 'resume-integrity-hold.json'
    while hold.exists():
        receipt = args.case_dir.parent / 'resume-integrity-held.json'
        receipt.write_text(json.dumps({'at': time.time(), 'state': 'integrity_hold',
            'pid': os.getpid(), 'native_history_opened': False,
            'resume_prompt_read': False, 'same_scene': True}))
        time.sleep(2)


if __name__ == '__main__':
    wait_integrity_hold(sys.argv[1:])
    confine(sys.argv[1:])
    launch.main()
