"""Launch the evaluator, observation interface, idle gate and selected agent."""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import resource
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request
import uuid

from runner.http_transport import LoopbackHTTPHandler
from runner.native_context import (contract as native_contract, create_workspace,
                                        inspect_case as inspect_native_case, validate_workspace_root)

ROOT = Path(__file__).resolve().parents[2]
INTERFACE = ROOT / 'eval/behavior'
COMMIT = '26f2c7ef7b9cf96bd0414f81e1e751e493762779'
CLAUDE_VERSION = '2.1.259'
PROFILE = INTERFACE / 'behavior_interface_eval_test/robot_profiles/r1pro_8dof_hf250'
# Final integer limits from the archived Challenge 2025 plans. Do not derive
# these from the different 2026 human statistics or its 1.5 multiplier.
ARCHIVED_MAX_STEPS = {
    'task00': 4299, 'task01': 10535, 'task02': 27664, 'task03': 27392,
    'task05': 20343, 'task06': 15239, 'task07': 37781, 'task08': 17886,
    'task09': 27437,
}


def read_json(path):
    return json.loads(Path(path).read_text())


def atomic_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temp.replace(path)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def validate_archive_protocol(task: dict) -> None:
    expected = ARCHIVED_MAX_STEPS.get(task.get('task'))
    if (expected is None or type(task.get('max_steps')) is not int
            or task.get('max_steps') != expected
            or task.get('challenge_year') != 2025 or task.get('budget_multiplier') != 2
            or task.get('protocol') != 'archived-v391-x2'
            or task.get('evaluator_commit') != COMMIT):
        raise ValueError(
            f'{task.get("task")}: archived reproduction requires Challenge 2025 ×2, '
            f'BEHAVIOR v3.9.1, and exactly {expected} max_steps.'
        )


def load_task(token: str) -> dict:
    match = re.fullmatch(r'(?:task)?(\d{1,2})', token)
    key = f'task{int(match[1]):02d}' if match else token
    candidates = list((ROOT / 'tasks').glob('*.json'))
    for path in candidates:
        task = read_json(path)
        # The repository also stores non-BEHAVIOR rosters in tasks/, such as
        # the 42-case RoboDojo Finaltest manifest. They are consumed by their
        # own launchers and do not satisfy the archived BEHAVIOR task schema.
        if not isinstance(task, dict) or 'task' not in task or 'task_name' not in task:
            continue
        if key in (task['task'], task['task_name']):
            validate_archive_protocol(task)
            for case in task['cases']:
                if case.get('claude_mcp_name') not in {
                    'behavior-v2', 'plugin:embodied-claude-code:behavior-v2',
                }:
                    raise ValueError(f'Missing archived Claude MCP name for {key}/{case["instance_id"]}')
                if sha((ROOT / case['prompt']).read_bytes()) != case['prompt_sha256']:
                    raise ValueError(f'Prompt checksum mismatch: {case["prompt"]}')
                if sha((ROOT / case['reference_result']).read_bytes()) != case['reference_sha256']:
                    raise ValueError(f'Reference checksum mismatch: {case["reference_result"]}')
            return task
    raise ValueError(f'No archived task {token!r}; use --list (task04 is not in the supplied archive).')


def instance_ids(instances: str) -> list[int]:
    ids = [int(x) for x in re.split(r'[,\s]+', instances.strip()) if x]
    if len(ids) != len(set(ids)) or not ids:
        raise ValueError('Instance IDs must be nonempty and unique.')
    return ids


def select_cases(task: dict, instances: str | None) -> list[dict]:
    if instances is None:
        return task['cases']
    ids = instance_ids(instances)
    mapping = {c['instance_id']: c for c in task['cases']}
    if set(ids) - mapping.keys():
        raise ValueError('Use actual instance IDs from this archive: 301,304,306,308,310.')
    # Preserve the caller's order, and use the same order in the evaluator.
    return [mapping[i] for i in ids]


def supplemental_cases(task: dict, instances: str, context_instance: int | None) -> list[dict]:
    """Evaluate new public instances with an explicitly selected archived setup.

    Only the prompt and native context are inherited. There is no historical
    score, reference result or archived rollout for these additional cases.
    """
    mapping = {c['instance_id']: c for c in task['cases']}
    if context_instance not in mapping:
        raise ValueError('--supplemental-instances requires --context-instance from this task archive.')
    ids = instance_ids(instances)
    if any(i < 301 or i > 320 or i in mapping for i in ids):
        raise ValueError('Supplemental IDs must be public test instances 301..320 absent from the archive.')
    template = mapping[context_instance]
    return [{**{key: template[key] for key in (
                 'prompt', 'prompt_sha256', 'prompt_source', 'prompt_source_sha256', 'claude_mcp_name')},
             'instance_id': iid, 'slot': iid - 301, 'evaluation_scope': 'supplemental',
             'context_reference_instance_id': context_instance,
             'reference_q': None, 'archive_reported_q': None} for iid in ids]


def ensure_file_limit(requested: int) -> dict:
    """Raise only this controller's soft limit, inherited by its new children."""
    before, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if hard != resource.RLIM_INFINITY and requested > hard:
        raise ValueError(f'nofile_soft_limit={requested} exceeds this process hard limit {hard}; '
                         'raise the launch service/shell limit before starting the evaluator.')
    if before != resource.RLIM_INFINITY and before < requested:
        resource.setrlimit(resource.RLIMIT_NOFILE, (requested, hard))
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    return {'before_soft': before, 'soft': soft, 'hard': hard, 'requested_soft': requested}


def mean_or_none(values):
    return sum(values) / len(values) if values and all(v is not None for v in values) else None


def read_config(path: Path | None) -> dict:
    defaults = {
        'interface_python': str(ROOT / '.venv-interface/bin/python'),
        'evaluator_python': str(ROOT / '.venv-evaluator/bin/python'),
        'agent_python': str(ROOT / 'legacy/agent_harness/claude_code/.venv/bin/python'),
        'data_path': str(ROOT / 'data'),
        'model_url': os.environ.get('ROBOHARNESS_MODEL_URL', 'http://127.0.0.1:31000'),
        'model': 'Qwen3.8-Flash-Next-FP8',
        'claude_bin': shutil.which('claude') or 'claude',
        'codex_bin': shutil.which('codex') or 'codex',
        'startup_timeout_s': 2400,
        # Wall time is not part of the archived rollout budget. Operators may
        # opt into a safety cap; 0 leaves the official step budget authoritative.
        'session_timeout_s': 0,
        # Unset keeps the Claude Code CLI's own transport deadlines, as in the
        # archived runs. Operators may opt into longer limits for slow services.
        'model_request_timeout_s': None,
        'model_stream_idle_timeout_s': None,
        'nofile_soft_limit': 65536,
        'cache_dir': str(Path(os.environ.get('XDG_CACHE_HOME', Path.home() / '.cache')) / 'roboharness'),
        'evaluator_dependencies': '',
        'interface_dependencies': '',
        'unmask_evaluator_cuda': False,
    }
    selected = path or ROOT / 'configs/local.json'
    if selected.exists():
        defaults.update(read_json(selected))
    elif path:
        raise FileNotFoundError(selected)
    timeout = defaults['session_timeout_s']
    if (isinstance(timeout, bool) or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout) or timeout < 0):
        raise ValueError('session_timeout_s must be a finite non-negative number; 0 disables the wall-clock cap.')
    for key in ('model_request_timeout_s', 'model_stream_idle_timeout_s'):
        if defaults[key] is not None and (type(defaults[key]) is not int or not 1 <= defaults[key] <= 2147483):
            raise ValueError(f'{key} must be unset or an integer from 1 to 2147483 seconds.')
    if type(defaults['nofile_soft_limit']) is not int or defaults['nofile_soft_limit'] < 1024:
        raise ValueError('nofile_soft_limit must be an integer >= 1024.')
    fraction = defaults.get('texture_memory_fraction')
    if fraction is not None and (isinstance(fraction, bool)
            or not isinstance(fraction, (int, float)) or not math.isfinite(fraction)
            or not 0.01 <= fraction <= 0.6):
        raise ValueError('texture_memory_fraction must be between 0.01 and 0.6.')
    for key in ('interface_python', 'evaluator_python', 'agent_python', 'data_path', 'cache_dir',
                'interface_dependencies', 'evaluator_dependencies'):
        if defaults[key]:
            value = Path(defaults[key]).expanduser()
            defaults[key] = str(value if value.is_absolute() else ROOT / value)
    return defaults


def listener_ports(task: dict, config: dict, http_override: int | None = None) -> dict:
    """Resolve all listeners from this run's config, keeping legacy defaults."""
    mapping = config.get('task_ports', {})
    if not isinstance(mapping, dict):
        raise ValueError('task_ports must map task IDs to http, policy and gate ports.')
    if task['task'] not in mapping:
        http = http_override if http_override is not None else 15070 + task['task_index']
        ports = {'http': http, 'policy': http + 1000, 'gate': http + 2000}
    else:
        selected = mapping[task['task']]
        if not isinstance(selected, dict) or set(selected) != {'http', 'policy', 'gate'}:
            raise ValueError(f"task_ports[{task['task']!r}] must specify http, policy and gate.")
        ports = dict(selected)
        if http_override is not None:
            ports['http'] = http_override
    if any(type(value) is not int or not 1024 <= value <= 65535 for value in ports.values()):
        raise ValueError('All listener ports must be integers between 1024 and 65535.')
    if len(set(ports.values())) != 3:
        raise ValueError('HTTP, policy and gate must use three distinct listener ports.')
    return ports


def official_result(path: Path, task: dict, iid: int) -> dict | None:
    try:
        result = read_json(path)
    except (FileNotFoundError, json.JSONDecodeError):
        return None
    if (result.get('task') != task['task_name'] or result.get('instance_id') != iid
            or result.get('rollout_id') != 0):
        raise ValueError(f'Evaluator result identity mismatch: {path}')
    q = result.get('q_score', {}).get('final')
    if isinstance(q, bool) or not isinstance(q, (int, float)) or not math.isfinite(q) or not 0 <= q <= 1:
        raise ValueError(f'Invalid official Q score: {path}')
    if not isinstance(result.get('steps'), int) or result['steps'] < 0:
        raise ValueError(f'Invalid evaluator step count: {path}')
    return result


def request_json(port: int, endpoint: str, payload=None, timeout=8):
    request = urllib.request.Request(
        f'http://127.0.0.1:{port}{endpoint}',
        data=json.dumps(payload).encode() if payload is not None else None,
        headers={'Content-Type': 'application/json', 'Accept': 'application/json'},
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), LoopbackHTTPHandler())
    with opener.open(request, timeout=timeout) as response:
        return json.load(response)


def handoff_ready(iid: int, health: dict, status: dict, request: dict) -> bool:
    pending = (request.get('op') in ('finish', 'reset') and request.get('request_id')
               and request['request_id'] != status.get('applied_request_id'))
    return bool(not pending and health.get('evaluator_connected')
                and health.get('episode_initialization', {}).get('ready')
                and status.get('current_instance_id') == iid
                and status.get('state') not in ('resetting', 'error', 'queued', 'finish_queued')
                and health.get('action_source') in ('hold', 'idle_hold', None, ''))


def process_start(pid: int) -> str | None:
    try:
        return (Path('/proc') / str(pid) / 'stat').read_text().rsplit(')', 1)[1].split()[19]
    except (OSError, IndexError):
        return None


def owned_pids(token: str) -> list[int]:
    marker = f'ROBOHARNESS_RUN_TOKEN={token}'.encode()
    pids = []
    for path in Path('/proc').iterdir():
        if not path.name.isdigit() or int(path.name) == os.getpid():
            continue
        try:
            if marker in (path / 'environ').read_bytes().split(b'\0'):
                pids.append(int(path.name))
        except OSError:
            pass
    return pids


def cleanup(token: str, grace: float = 10):
    identities = {pid: process_start(pid) for pid in owned_pids(token)}
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for pid, birth in identities.items():
            if birth and process_start(pid) == birth:
                with contextlib.suppress(ProcessLookupError):
                    os.kill(pid, sig)
        if sig == signal.SIGTERM:
            deadline = time.monotonic() + grace
            while time.monotonic() < deadline and any(process_start(p) == b for p, b in identities.items() if b):
                time.sleep(0.2)


class Run:
    def __init__(self, plan: dict, config: dict):
        self.plan, self.config = plan, config
        self.path = Path(plan['run_dir'])
        self.task = plan['task_config']
        self.port = plan['port']
        self.policy_port = plan.get('policy_port', self.port + 1000)
        self.gate_port = plan.get('gate_port', self.port + 2000)
        self.token = plan['run_id']
        self.children = {}
        self.env = {}
        self.results = []
        self.created = False

    def log(self, message):
        line = time.strftime('%Y-%m-%d %H:%M:%S') + ' ' + message
        print(line, flush=True)
        with (self.path / 'run.log').open('a') as stream:
            stream.write(line + '\n')

    def spawn(self, role, command, env, *, stdin=None, stdout=None, stderr=None, cwd=ROOT):
        out = Path(stdout) if stdout else self.path / 'logs' / f'{role}.log'
        out.parent.mkdir(parents=True, exist_ok=True)
        with contextlib.ExitStack() as stack:
            output = stack.enter_context(out.open('wb'))
            error = stack.enter_context(Path(stderr).open('wb')) if stderr else subprocess.STDOUT
            input_stream = stack.enter_context(Path(stdin).open('rb')) if stdin else subprocess.DEVNULL
            proc = subprocess.Popen(command, cwd=cwd, env=env, stdin=input_stream,
                                    stdout=output, stderr=error, start_new_session=True)
        self.children[role] = proc
        atomic_json(self.path / 'processes.json', {k: {'pid': v.pid, 'start': process_start(v.pid)} for k, v in self.children.items()})
        self.log(f'{role} pid={proc.pid}')
        return proc

    def assert_alive(self, *roles):
        for role in roles:
            proc = self.children[role]
            code = proc.poll()
            if code is not None:
                raise RuntimeError(f'{role} exited ({code}); see {self.path / "logs" / (role + ".log")}')

    def prepare(self):
        self.path.mkdir(parents=True, exist_ok=False)
        self.created = True
        (self.path / 'logs').mkdir()
        (self.path / 'operator').mkdir()
        atomic_json(self.path / 'plan.json', self.plan)
        nofile = ensure_file_limit(self.config['nofile_soft_limit'])
        self.log(f'File descriptor limit: soft={nofile["soft"]}, hard={nofile["hard"]}')
        atomic_json(self.path / 'runtime_config.json', {**{
            key: self.config[key] for key in ('interface_python', 'evaluator_python', 'agent_python',
                'data_path', 'unmask_evaluator_cuda', 'interface_dependencies', 'evaluator_dependencies',
                'session_timeout_s', 'model_request_timeout_s', 'model_stream_idle_timeout_s',
                'nofile_soft_limit')}, 'texture_memory_fraction': self.config.get('texture_memory_fraction'),
                'write_head_video': self.config.get('write_head_video', False),
                'file_descriptor_limit': nofile})
        # No inherited source checkout, plugin cache, simulator root or stale session.
        env = {k: v for k, v in os.environ.items() if not k.startswith(
            ('BEHAVIOR_', 'OMNIGIBSON_', 'EMBODIED_', 'CLAUDE_', 'QWEN_', 'ROBOHARNESS_'))
            and k not in {'PYTHONPATH', 'PYTHONHOME', 'CUDA_VISIBLE_DEVICES'}}
        gpu = str(self.plan['gpu'])
        cache = Path(self.config['cache_dir']) / f'gpu{gpu}'
        temp = cache / 'r' / self.token.rsplit('-', 1)[-1]
        for sub in ('tmp', 'appdata', 'warp', 'cuda', 'inductor', 'runtime'):
            (temp / sub).mkdir(parents=True, exist_ok=True)
        env.update({
            'PYTHONPATH': os.pathsep.join([str(ROOT / 'eval'), str(INTERFACE)]),
            'PYTHONUNBUFFERED': '1', 'PYTHONDONTWRITEBYTECODE': '1',
            'ROBOHARNESS_RUN_TOKEN': self.token,
            'ROBOHARNESS_ROOT': str(ROOT), 'ROBOHARNESS_HTTP_PORT': str(self.port),
            'ROBOHARNESS_TASK_ID': str(self.task['task_index']), 'ROBOHARNESS_GPU': gpu,
            'ROBOHARNESS_MAX_STEPS': str(self.task['max_steps']),
            'ROBOHARNESS_PROTOCOL': self.task['protocol'],
            'CUDA_VISIBLE_DEVICES': gpu, 'BEHAVIOR_EVAL_TEST_PHYSICAL_GPU': gpu,
            'BEHAVIOR_INTERFACE_PHYSICAL_GPU': gpu, 'OMNIGIBSON_GPU_ID': '0',
            'BEHAVIOR_EVAL_TEST_PORT': str(self.port), 'PORT': str(self.port),
            'BEHAVIOR_ROBOT_CONFIG': str(INTERFACE / 'configs/r1pro_8dof_high_force.yaml'),
            'BEHAVIOR_AGENT_MAX_TICKS': str(self.task['max_steps']),
            'BEHAVIOR_EVAL_TEST_POLICY_PORT': str(self.policy_port),
            'BEHAVIOR_EVAL_OPERATOR_DIR': str(self.path / 'operator'),
            'BEHAVIOR_EVAL_SESSION_GUARD': str(self.path / 'active_session.json'),
            'BEHAVIOR_AGENT_RUNS': str(self.path / 'recordings'),
            'BEHAVIOR_AGENT_MONITOR_ROOT': str(self.path / 'monitor'),
            'BEHAVIOR_INTERFACE_WORK_DIR': str(self.path / 'work'),
            'BEHAVIOR_INTERFACE_RUNTIME_TMP_ROOT': str(temp / 'tmp'),
            'BEHAVIOR_INTERFACE_AUTO_STORAGE_CLEANUP': '0',
            'BEHAVIOR_INTERFACE_START_MIN_FREE_GIB': '0',
            'BEHAVIOR_INTERFACE_TEXCACHE_MAX_GIB': '8',
            'BEHAVIOR_EVAL_TEST_ROBOT_PROFILE': self.task['robot_profile'],
            'BEHAVIOR_EVAL_TEST_RGBD_ANNOTATOR_DEVICE': self.task['annotator'],
            'BEHAVIOR_EVAL_TEST_KIT_GPU_MAP': 'auto',
            'BEHAVIOR_EVAL_TEST_TASKING_THREADS': '8',
            'BEHAVIOR_EVAL_TEST_OBSERVATION_MAX_AGE_S': '86400',
            'BEHAVIOR_EVAL_TEST_ENABLE_PRIVILEGED_GRASP_ORACLE': '0',
            'BEHAVIOR_EVAL_TEST_ENABLE_WRIST_ROLL_TOOL': '0',
            'BEHAVIOR_SPATIAL_MAP': '0', 'INTERFACE_TOOL_VERSION': 'v2',
            'OFFICIAL_V2_LITE_OCCUPANCY_DEVICE': 'cuda:0',
            'OMNIGIBSON_HEADLESS': '1', 'OMNI_KIT_ACCEPT_EULA': 'YES',
            'TMPDIR': str(temp / 'tmp'), 'TMP': str(temp / 'tmp'), 'TEMP': str(temp / 'tmp'),
            'XDG_RUNTIME_DIR': str(temp / 'runtime'),
            'WARP_CACHE_PATH': str(cache / 'warp'), 'CUDA_CACHE_PATH': str(cache / 'cuda'),
            'TORCHINDUCTOR_CACHE_DIR': str(cache / 'inductor'),
            'TORCHINDUCTOR_COMPILE_THREADS': '2', 'OMP_NUM_THREADS': '1',
            'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'NUMEXPR_NUM_THREADS': '1',
            'NO_PROXY': 'localhost,127.0.0.1,::1', 'no_proxy': 'localhost,127.0.0.1,::1',
        })
        env.pop('DISPLAY', None)
        if self.config.get('texture_memory_fraction') is not None:
            env['BEHAVIOR_EVAL_TEST_TEXTURE_MEMORY_FRACTION'] = str(self.config['texture_memory_fraction'])
        if self.config.get('write_head_video'):
            env['BEHAVIOR_EVAL_TEST_WRITE_HEAD_VIDEO'] = '1'
        # The native cache remains private to this release, and only numerical
        # dependencies may be taken from a separately configured installation.
        py = self.config['interface_python']
        data = subprocess.check_output([py, str(PROFILE / 'install.py'), '--data-root', self.config['data_path']], env=env, text=True).strip().splitlines()[-1]
        env['OMNIGIBSON_DATA_PATH'] = data
        self.env = env
        atomic_json(self.path / 'active_session.json', {})
        (self.path / 'runtime.txt').write_text('BEHAVIOR=' + COMMIT + '\ndata=' + data + '\n')
        self.spawn('guardian', [sys.executable, '-m', 'runner.guardian', str(os.getpid()), process_start(os.getpid()), self.token],
                   {k: v for k, v in env.items() if k != 'ROBOHARNESS_RUN_TOKEN'})

    def start_stack(self):
        self.log(f'Starting {self.task["task"]} on GPU {self.plan["gpu"]}, '
                 f'HTTP {self.port}, policy {self.policy_port}, gate {self.gate_port}')
        py = self.config['interface_python']
        env = dict(self.env)
        if self.config['interface_dependencies']:
            env['PYTHONPATH'] += os.pathsep + self.config['interface_dependencies']
        self.spawn('interface', [py, '-m', 'behavior_interface_eval_test.official_policy_interface',
            '--task', self.task['task_name'], '--scene', self.task['scene'], '--robot-dof', '8',
            '--tool-version', 'official_v2', '--ui-tool-version', 'v2', '--policy-host', '127.0.0.1',
            '--policy-port', str(self.policy_port), '--http-host', '127.0.0.1', '--http-port', str(self.port)], env)
        deadline = time.monotonic() + 180
        while True:
            self.assert_alive('interface')
            try:
                health = request_json(self.port, '/__official__/healthz')
                if health.get('session_isolation', {}).get('enabled'):
                    break
            except (OSError, ValueError):
                pass
            if time.monotonic() >= deadline:
                raise TimeoutError('Interface did not become healthy in 180 seconds.')
            time.sleep(2)
        self.spawn('gate', [py, '-m', 'official_idle_step_gate.proxy', '--listen-host', '127.0.0.1',
            '--listen-port', str(self.gate_port), '--backend-policy-uri', f'ws://127.0.0.1:{self.policy_port}',
            '--backend-http-url', f'http://127.0.0.1:{self.port}', '--fail-closed', '--max-idle-wait-s', '0'], env)
        deadline = time.monotonic() + 60
        while True:
            self.assert_alive('gate')
            try:
                status = request_json(self.gate_port, '/status')
                if status.get('fail_closed') is True and status.get('max_idle_wait_s') == 0:
                    break
            except (OSError, ValueError):
                pass
            if time.monotonic() >= deadline:
                raise TimeoutError('Idle gate did not become ready with the required configuration.')
            time.sleep(1)
        evaluator_env = dict(self.env)
        evaluator_env['OMNIGIBSON_APPDATA_PATH'] = str(Path(self.env['TMPDIR']).parent / 'appdata')
        if self.config['unmask_evaluator_cuda']:
            evaluator_env.pop('CUDA_VISIBLE_DEVICES', None)
            evaluator_env['BEHAVIOR_EVAL_TEST_UNMASK_CUDA'] = '1'
            evaluator_env['OMNIGIBSON_GPU_ID'] = str(self.plan['gpu'])
        evaluator_env['PYTHONPATH'] = os.pathsep.join(filter(None, [
            str(ROOT / '3rd_party/BEHAVIOR/OmniGibson'), str(ROOT / '3rd_party/BEHAVIOR/bddl3'), str(ROOT / '3rd_party/BEHAVIOR/joylo'),
            self.config['evaluator_dependencies'], self.env['PYTHONPATH'],
        ]))
        self.spawn('evaluator', [self.config['evaluator_python'], '-m', 'behavior_interface_eval_test.official_evaluator_entrypoint',
            '--task-name', self.task['task_name'], '--robot-config', str(PROFILE / 'evaluator_robot.yaml'),
            '--host', '127.0.0.1', '--port', str(self.gate_port), '--mode', 'public_test',
            '--instance-indices', *[str(c['slot']) for c in self.plan['cases']], '--num-rollouts', '1',
            '--max-steps', str(self.task['max_steps']),
            '--env-wrapper', 'behavior_interface_eval_test.official_rgbd_wrapper.OfficialRGBDFullResWrapper',
            '--output-dir', str(self.path / 'output'),
            *(['--write-video'] if self.plan['write_video'] else [])], evaluator_env)

    def wait_ready(self, case):
        iid = case['instance_id']
        deadline = time.monotonic() + self.config['startup_timeout_s']
        last_log, stable = 0, 0
        while time.monotonic() < deadline:
            self.assert_alive('interface', 'gate', 'evaluator')
            health = {}
            try:
                health = request_json(self.port, '/__official__/healthz')
                status_path = self.path / 'operator' / f'behavior_eval_operator_status_p{self.port}.json'
                status = read_json(status_path) if status_path.exists() else {}
                request_path = self.path / 'operator' / f'behavior_eval_operator_request_p{self.port}.json'
                request = read_json(request_path) if request_path.exists() else {}
                ready = handoff_ready(iid, health, status, request)
                stable = stable + 1 if ready else 0
                if stable >= 2:
                    self.log(f'instance {iid} ready'); return
            except (OSError, ValueError):
                stable = 0
            if time.monotonic() - last_log > 60:
                self.log(f'Waiting for instance {iid}: connected={health.get("evaluator_connected")} initialization={health.get("episode_initialization", {}).get("state")}')
                last_log = time.monotonic()
            time.sleep(2)
        raise TimeoutError(f'Evaluator initialization timed out for {iid}.')

    def start_agent(self, case):
        iid, slot = case['instance_id'], case['slot']
        for caveat in case.get('reproduction_caveats', []):
            self.log(f'instance {iid} reproduction limitation: {caveat}')
        sid = f't{self.task["task_index"]:02d}p{self.port}i{slot}-{uuid.uuid4().hex[:16]}'
        case_dir = self.path / f'instance_{iid}'
        case_dir.mkdir()
        agent_cwd = (create_workspace(Path(self.env['XDG_RUNTIME_DIR']), iid)
                     if self.plan['harness'] == 'claude_code' else ROOT)
        raw = (ROOT / case['prompt']).read_text()
        # Preserve the archived bytes; only the connection-port hint is rendered.
        rendered = re.sub(r'\b1506\d\b', str(self.port), raw)
        (case_dir / 'prompt.source.txt').write_text(raw)
        (case_dir / 'prompt.txt').write_text(rendered)
        atomic_json(case_dir / 'case.json', {**case, 'session_id': sid,
                    'agent_cwd': str(agent_cwd), 'rendered_prompt_sha256': sha(rendered.encode())})
        atomic_json(self.path / 'active_session.json', {
            'port': self.port, 'session_id': sid, 'owner_pid': os.getpid(),
            'owner_start': process_start(os.getpid()), 'run_id': self.token,
        })
        response = request_json(self.port, '/api/agent_monitor/session_begin', {'session_id': sid}, timeout=60)
        if response.get('ok') is not True or response.get('session_id') != sid:
            raise RuntimeError(f'Could not begin session: {response}')
        env = dict(self.env)
        env.update({
            'BEHAVIOR_SESSION_ID': sid, 'BEHAVIOR_PORT': str(self.port),
            'ROBOHARNESS_MCP_NAME': case['claude_mcp_name'],
            'BEHAVIOR_BASE_URL': f'http://127.0.0.1:{self.port}', 'BEHAVIOR_ALLOW_REMOTE': '0',
            'BEHAVIOR_EVAL_OWNER_PORT': str(self.port), 'BEHAVIOR_EVAL_OWNER_RUN': self.token,
            'EMBODIED_ANTHROPIC_BASE_URL': self.config['model_url'], 'QWEN_MODEL': self.config['model'],
            'EMBODIED_CLAUDE_PYTHON': self.config['agent_python'],
            'EMBODIED_CODEX_PYTHON': self.config['agent_python'],
            'CLAUDE_BIN': self.config['claude_bin'], 'CODEX_BIN': self.config['codex_bin'],
            'CLAUDE_CONFIG_DIR': str(case_dir / 'claude-home'),
            'CLAUDE_PLUGIN_DATA': str(case_dir / 'plugin-data'),
            'BEHAVIOR_RECORD_ROOT': str(case_dir / 'trajectory'),
        })
        harness = ROOT / 'legacy/agent_harness' / self.plan['harness']
        if self.plan['harness'] == 'claude_code':
            # Optional longer deadlines for slow remote inference. They apply
            # only to this evaluation's child; unset leaves the CLI defaults.
            for key, variable in (('model_request_timeout_s', 'API_TIMEOUT_MS'),
                                  ('model_stream_idle_timeout_s', 'CLAUDE_STREAM_IDLE_TIMEOUT_MS')):
                if self.config[key] is not None:
                    env[variable] = str(self.config[key] * 1000)
            # Do not let shell-level Git overrides reintroduce a source checkout
            # into the independent native workspace. This affects only this child.
            for key in list(env):
                if key.startswith('GIT_'):
                    env.pop(key)
            from .native_context import seed as seed_native_context
            env.update(seed_native_context(case_dir / 'claude-home', self.task['task'],
                                           case.get('context_reference_instance_id', iid)))
            command = [str(harness / 'scripts/run'), '--port', str(self.port), '--qwen-model', self.config['model'],
                       '--', 'exec', '--output-format', 'json', '-']
        else:
            env['CODEX_HOME'] = str(case_dir / 'codex-home')
            env['ROBOHARNESS_CODEX_MODEL'] = self.config['model']
            env['ROBOHARNESS_CODEX_BASE_URL'] = self.config['model_url']
            command = [str(harness / 'scripts/run'), '--port', str(self.port), '--', 'exec', '--json', '-']
        proc = self.spawn('agent', command, env, stdin=case_dir / 'prompt.txt',
                          stdout=case_dir / 'agent.json', stderr=case_dir / 'agent.stderr.log', cwd=agent_cwd)
        self.write_summary('running')
        self.log(f'instance {iid} session {sid} prompt={case["prompt"]}')
        return proc, case_dir

    def finish_episode(self, reason):
        sys.path.insert(0, str(INTERFACE))
        from behavior_interface_eval_test.operator_scene_control import write_finish_request
        old = os.environ.get('BEHAVIOR_EVAL_OPERATOR_DIR')
        os.environ['BEHAVIOR_EVAL_OPERATOR_DIR'] = str(self.path / 'operator')
        try:
            write_finish_request(self.port, reason=reason)
        finally:
            if old is None:
                os.environ.pop('BEHAVIOR_EVAL_OPERATOR_DIR', None)
            else:
                os.environ['BEHAVIOR_EVAL_OPERATOR_DIR'] = old

    def wait_score(self, case, agent, case_dir):
        iid = case['instance_id']
        path = self.path / 'output/json' / f'{self.task["task_name"]}_{iid}_0.json'
        timeout = self.config['session_timeout_s']
        deadline = time.monotonic() + timeout if timeout > 0 else None
        finished_at, reason, last_log = None, None, 0
        expected_context = (native_contract(self.task['task'], case.get('context_reference_instance_id', iid))
                            if self.plan['harness'] == 'claude_code' else None)
        context_verified = False

        def check_context(*, finished=False):
            audit = inspect_native_case(case_dir / 'claude-home', expected_context, finished=finished)
            if 'transcript' in audit:
                audit['transcript'] = str(Path(audit['transcript']).relative_to(case_dir))
            if audit['state'] in ('pending', 'not_started'):
                return False
            atomic_json(case_dir / 'native-context.check.json', audit)
            if audit['state'] != 'match':
                raise RuntimeError(
                    f'instance {iid}: initial native context {audit["state"]}; '
                    f'see {case_dir / "native-context.check.json"}. '
                    'This rollout cannot satisfy the archived context contract.'
                )
            if not context_verified:
                self.log(f'instance {iid}: archived native context verified')
            return True

        while True:
            result = official_result(path, self.task, iid)
            if expected_context is not None and (not context_verified or result is not None):
                # Reject known startup divergence while the run is still active,
                # then re-read the actual transcript at completion. A saved
                # successful audit alone must never certify a finished rollout.
                context_verified = check_context(finished=result is not None)
            if result is not None:
                break
            self.assert_alive('interface', 'gate', 'evaluator')
            code = agent.poll()
            timed_out = deadline is not None and time.monotonic() >= deadline
            if finished_at is None and (code is not None or timed_out):
                if code not in (None, 0):
                    raise RuntimeError(f'Agent failed ({code}); see {case_dir / "agent.stderr.log"}')
                if self.plan['harness'] == 'claude_code' and code == 0:
                    body = read_json(case_dir / 'agent.json')
                    if body.get('is_error') or body.get('type') != 'result':
                        raise RuntimeError('Agent returned an error or no final result; not a valid evaluation.')
                    context_verified = check_context(finished=True)
                reason = 'model_done' if code == 0 else 'wall_timeout'
                self.finish_episode(reason)
                finished_at = time.monotonic()
                self.log(f'instance {iid}: {reason}; waiting for evaluator JSON')
            if finished_at is not None and time.monotonic() - finished_at > 600:
                raise TimeoutError('Evaluator did not write a result after finish request.')
            if time.monotonic() - last_log > 60:
                try:
                    monitor = request_json(self.port, '/api/agent_monitor')
                    self.log(f'instance {iid}: agent={"running" if code is None else code} ticks={monitor.get("session_ticks")}')
                except (OSError, ValueError) as exc:
                    self.log(f'instance {iid}: agent={"running" if code is None else code}; '
                             f'monitor poll failed ({type(exc).__name__}: {exc}); no official result yet')
                last_log = time.monotonic()
            time.sleep(2)
        atomic_json(self.path / 'active_session.json', {})
        if agent.poll() is None:
            os.killpg(agent.pid, signal.SIGTERM)
            try:
                agent.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(agent.pid, signal.SIGKILL)
                agent.wait(timeout=5)
        reference_q = case['reference_q']
        row = {'instance_id': iid, 'q': result['q_score']['final'], 'reference_q': reference_q,
               'delta_q': result['q_score']['final'] - reference_q if reference_q is not None else None,
               'evaluation_scope': case.get('evaluation_scope', 'archived'), 'steps': result['steps'],
               'success': result['success'], 'result': str(path.relative_to(self.path)),
               'result_sha256': sha(path.read_bytes()), 'finish_reason': reason or 'evaluator_end'}
        row['archive_reported_q'] = case.get('archive_reported_q', case['reference_q'])
        row['delta_archive_q'] = row['q'] - row['archive_reported_q'] if row['archive_reported_q'] is not None else None
        atomic_json(case_dir / 'comparison.json', row)
        self.results.append(row)
        self.write_summary('running')
        comparison = (f'reference={reference_q:.6f}, delta={row["delta_q"]:+.6f}'
                      if reference_q is not None else 'supplemental instance; no archived reference score')
        self.log(f'instance {iid}: Q={row["q"]:.6f}, {comparison}')

    def write_summary(self, status, error=None):
        result = {'status': status, 'run_id': self.token, 'task': self.task['task'],
                  'evaluation_scope': self.plan.get('evaluation_scope', 'archived'),
                  'harness': self.plan['harness'], 'model': self.config['model'], 'protocol': self.task['protocol'],
                  'n_expected': len(self.plan['cases']), 'n_finished': len(self.results), 'cases': self.results,
                  'mean_q': sum(x['q'] for x in self.results) / len(self.results) if self.results else None,
                  'reference_mean_q': mean_or_none([x['reference_q'] for x in self.plan['cases']])}
        result['archive_reported_mean_q'] = mean_or_none([
            x.get('archive_reported_q', x['reference_q']) for x in self.plan['cases']])
        result['reproduction_caveats'] = [
            {'instance_id': case['instance_id'], 'reason': reason}
            for case in self.plan['cases'] for reason in case.get('reproduction_caveats', [])]
        result['delta_archive_mean_q'] = (result['mean_q'] - result['archive_reported_mean_q']
                                         if len(self.results) == len(self.plan['cases'])
                                         and result['archive_reported_mean_q'] is not None
                                         and not result['reproduction_caveats'] else None)
        if error:
            result['error'] = str(error)
        atomic_json(self.path / 'summary.json', result)

    def execute(self):
        try:
            self.prepare()
            self.write_summary('starting')
            self.start_stack()
            for case in self.plan['cases']:
                self.wait_ready(case)
                agent, case_dir = self.start_agent(case)
                self.wait_score(case, agent, case_dir)
            self.write_summary('complete')
        except BaseException as exc:
            if self.created:
                self.write_summary('failed', exc)
            raise
        finally:
            cleanup(self.token)
            for proc in self.children.values():
                with contextlib.suppress(subprocess.TimeoutExpired):
                    if proc is self.children.get('guardian'):
                        proc.terminate()
                    proc.wait(timeout=3)


def preflight(config, harness):
    if harness == 'claude_code':
        validate_workspace_root(Path(config['cache_dir']))
    for key in ('interface_python', 'evaluator_python', 'agent_python'):
        if not Path(config[key]).is_file():
            raise ValueError(f'{key} does not exist: {config[key]}; run scripts/setup.sh or configure configs/local.json.')
    code = subprocess.check_output(['git', '-C', str(ROOT / '3rd_party/BEHAVIOR'), 'rev-parse', 'HEAD'], text=True).strip()
    if code != COMMIT:
        raise ValueError(f'BEHAVIOR must be the archived v3.9.1 commit {COMMIT}; found {code}')
    for entry in ('behavior-1k-assets', 'omnigibson-robot-assets', '2026-challenge-task-instances', 'omnigibson.key'):
        if not (Path(config['data_path']) / entry).exists():
            raise ValueError(f'Missing data: {entry}; see docs/setup.md. The dataset and key are external to this repository.')
    binary = config['claude_bin' if harness == 'claude_code' else 'codex_bin']
    if not shutil.which(binary):
        raise ValueError(f'Agent CLI is not executable: {binary}')
    if harness == 'claude_code':
        version = subprocess.check_output([binary, '--version'], text=True, timeout=20).strip()
        if not version.startswith(CLAUDE_VERSION + ' '):
            raise ValueError(f'Archived runs require Claude Code {CLAUDE_VERSION}; found {version}')
    cache = Path(config['cache_dir'])
    cache.mkdir(parents=True, exist_ok=True)
    free_gib = shutil.disk_usage(cache).free / (1024 ** 3)
    if free_gib < 10:
        raise ValueError(f'Only {free_gib:.1f} GiB free at cache_dir {cache}; '
                         'at least 10 GiB is required before each simulator launch. '
                         'Remove caches of stopped runs or configure a larger cache_dir.')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--task', default='task00', help='task00, 0, or task name')
    selection = ap.add_mutually_exclusive_group()
    selection.add_argument('--instances', help='Actual IDs, e.g. 301,304 (default: all five archived cases)')
    selection.add_argument('--supplemental-instances', help='Additional public IDs, e.g. 302,303; no archived scores')
    ap.add_argument('--context-instance', type=int, help='Archived instance whose prompt/context supplemental cases inherit')
    ap.add_argument('--gpu', type=int, default=0)
    ap.add_argument('--port', type=int, help='HTTP port override; all listeners can be set with task_ports in --config')
    ap.add_argument('--harness', choices=['claude_code', 'codex', 'v2'], default='claude_code',
                    help='claude_code/codex: V1 plugin harnesses (archived runs use claude_code); v2: workspace harness')
    ap.add_argument('--config', type=Path)
    ap.add_argument('--model-url')
    ap.add_argument('--model')
    ap.add_argument('--run-dir', type=Path)
    ap.add_argument('--write-video', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--smoke', action='store_true', help='v2 only: unscored physical check on the first instance')
    args = ap.parse_args(argv)
    try:
        if args.list:
            for path in sorted((ROOT / 'tasks').glob('*.json')):
                task = load_task(path.stem)
                print(f'{task["task"]}  {task["task_name"]:42s} archive Q={task["archive_reported_mean_q"]:.6f}  JSON Q={task["reference_mean_q"]:.6f}')
            return 0
        if args.harness == 'v2':
            from .workspace import main as workspace_main
            return workspace_main(args, sys.argv[1:] if argv is None else list(argv))
        if args.smoke:
            raise ValueError('--smoke requires --harness v2.')
        task = load_task(args.task)
        if args.context_instance is not None and args.supplemental_instances is None:
            raise ValueError('--context-instance is only valid with --supplemental-instances.')
        cases = (supplemental_cases(task, args.supplemental_instances, args.context_instance)
                 if args.supplemental_instances is not None else select_cases(task, args.instances))
        config = read_config(args.config)
        for key in ('model_url', 'model'):
            if getattr(args, key):
                config[key] = getattr(args, key)
        ports = listener_ports(task, config, args.port)
        port = ports['http']
        if args.gpu < 0:
            raise ValueError('Use GPU >= 0.')
        run_id = task['task'] + '-' + time.strftime('%Y%m%d-%H%M%S') + '-' + uuid.uuid4().hex[:8]
        path = args.run_dir.resolve() if args.run_dir else ROOT / 'runs' / run_id
        if path.exists():
            raise ValueError(f'Run directory must be new: {path}')
        plan = {'run_id': run_id, 'run_dir': str(path), 'port': port,
                'policy_port': ports['policy'], 'gate_port': ports['gate'], 'gpu': args.gpu,
                'harness': args.harness, 'model': config['model'], 'model_url': config['model_url'],
                'diagnostic_only': (args.harness != task['harness'] or config['model'] != task['model']),
                'evaluation_scope': 'supplemental' if args.supplemental_instances is not None else 'archived',
                'write_video': args.write_video, 'task_config': task, 'cases': cases}
        if args.dry_run:
            print(json.dumps(plan, indent=2, ensure_ascii=False)); return 0
        preflight(config, args.harness)
        from .assets import prepare_robot_asset
        prepare_robot_asset()
        lock_root = Path(config['cache_dir']) / 'locks'
        lock_root.mkdir(parents=True, exist_ok=True)
        with contextlib.ExitStack() as stack:
            for selected in sorted(ports.values()):
                handle = stack.enter_context((lock_root / f'port-{selected}.lock').open('a'))
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    raise ValueError(f'Another RoboHarness run owns port {selected}.')
                with socket.socket() as sock:
                    # A recently closed connection may remain in TIME_WAIT.
                    # Match the servers' reuse policy while still rejecting a live listener.
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    sock.bind(('127.0.0.1', selected))
            def stop(signum, frame):
                raise KeyboardInterrupt(f'Received signal {signum}')
            signal.signal(signal.SIGTERM, stop)
            Run(plan, config).execute()
        print(f'Results: {path / "summary.json"}')
        return 0
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f'RoboHarness: {exc}', file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == '__main__':
    raise SystemExit(main())
