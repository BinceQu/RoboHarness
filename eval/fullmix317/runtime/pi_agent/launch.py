"""Launch pi in one initialized robot workspace, traced token by token.

Equivalent of the workspace's tools/util/launch.py for Claude Code: the
prompt arrives on stdin, the working directory is the workspace, and the
same Bash/Read/Glob/Grep tool surface is exposed (pi: bash, read, find,
grep, ls). The workspace hooks are mirrored by robot_workspace.ts. All model
traffic goes through trace_proxy, which stores every prompt and completion
token. stdout receives one JSON result object, like ``claude -p --output-format
json``, so the runner's completion check is unchanged.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import trace_proxy  # noqa: E402

def _discover_pi_root() -> Path:
    if os.environ.get('ROBOT_PI_ROOT'):
        return Path(os.environ['ROBOT_PI_ROOT'])
    default = Path.home() / '.local/opt/pi-1.3.0'
    if default.exists():
        return default
    pi_bin = shutil.which('pi')
    if pi_bin:
        return Path(pi_bin).resolve().parents[2]
    return default


def _discover_node_bin() -> Path:
    if os.environ.get('ROBOT_PI_NODE_BIN'):
        return Path(os.environ['ROBOT_PI_NODE_BIN'])
    node_bin = shutil.which('node')
    if node_bin:
        return Path(node_bin).resolve().parent
    return Path.home() / '.local/opt/node-v22.20.0-linux-x64/bin'


PI_ROOT = _discover_pi_root()
NODE_BIN = _discover_node_bin()
PI_CLI = PI_ROOT / 'node_modules/@earendil-works/pi-coding-agent/dist/bundle/cli.js'
PROVIDER = 'vllm'
CONTEXT_WINDOW = 262144
MAX_TOKENS = 32768
TOOLS = 'read,bash,grep,find,ls'


def limits():
    """Context limits; a run may set them (e.g. a 64k SFT window) via ROBOT_PI_*.

    pi compacts before a request whose projected prompt exceeds
    context_window - reserve_tokens, so prompt + completion stays within the
    window when reserve_tokens >= max_tokens.
    """
    window = int(os.environ.get('ROBOT_PI_CONTEXT_WINDOW', CONTEXT_WINDOW))
    output = int(os.environ.get('ROBOT_PI_MAX_TOKENS', MAX_TOKENS))
    reserve = int(os.environ.get('ROBOT_PI_RESERVE_TOKENS', output + 8192))
    keep = int(os.environ.get('ROBOT_PI_KEEP_RECENT_TOKENS', 20000))
    if not output <= reserve < window or keep >= window - reserve:
        raise ValueError(f'Inconsistent pi context limits {window=} {output=} {reserve=} {keep=}')
    return window, output, reserve, keep


def segment_limit():
    """Optional hard prompt + completion limit of one sub-trajectory (see trace_proxy).

    pi compacts once the projected prompt passes window - reserve; the proxy
    cuts the one response that would still pass the segment limit.
    """
    value = os.environ.get('ROBOT_PI_SEGMENT_TOKENS')
    if not value:
        return None
    window, _, reserve, _ = limits()
    segment = int(value)
    if not window - reserve <= segment <= window:
        raise ValueError(f'Segment limit {segment} outside [{window - reserve}, {window}]')
    return segment


def write_config(home, proxy_url, model):
    window, output, reserve, keep = limits()
    home.mkdir(parents=True, exist_ok=True)
    models = {'providers': {PROVIDER: {
        'baseUrl': proxy_url + '/v1', 'api': 'openai-completions', 'apiKey': 'local-qwen',
        'compat': {'thinkingFormat': 'qwen-chat-template', 'supportsDeveloperRole': False,
                   'supportsReasoningEffort': False, 'supportsStore': False,
                   'maxTokensField': 'max_tokens', 'supportsUsageInStreaming': True},
        'models': [{'id': model, 'name': model, 'reasoning': True, 'input': ['text', 'image'],
                    'contextWindow': window, 'maxTokens': output,
                    'cost': {'input': 0, 'output': 0, 'cacheRead': 0, 'cacheWrite': 0}}]}}}
    settings = {
        'defaultProvider': PROVIDER, 'defaultModel': model, 'defaultThinkingLevel': 'high',
        'quietStartup': True, 'cacheWarming': 'off', 'enableSkillCommands': False,
        # The workspace's .agents/skills are its own frozen skills.
        'defaultProjectTrust': 'always',
        'httpIdleTimeoutMs': 3600000,
        # Observation images are already sized by the workspace hook.
        'images': {'autoResize': False},
        # Compaction only near the window; it is the sole prefix rewrite.
        'compaction': {'enabled': True, 'reserveTokens': reserve, 'keepRecentTokens': keep},
        'retry': {'enabled': True, 'maxRetries': 10, 'baseDelayMs': 5000, 'maxAgentDelayMs': 300000,
                  'provider': {'timeoutMs': 3600000, 'maxRetries': 0}},
    }
    (home / 'models.json').write_text(json.dumps(models, indent=2) + '\n')
    (home / 'settings.json').write_text(json.dumps(settings, indent=2) + '\n')


def private_tmp(case):
    """Per-case /tmp inside the worker's own TMPDIR.

    Agents write fixed names such as /tmp/o.json; with a shared /tmp,
    concurrent episodes (and other benchmarks on the host) overwrite each
    other's files between two tool calls. The key is the case directory, so
    a --resume of the same session sees the same files. The scheduler
    removes the directory when the worker takes a new job or stops.
    """
    root = os.environ.get('TMPDIR')
    if not root or not shutil.which('bwrap'):
        return None
    key = '-'.join(case.parts[-3:])
    path = Path(root) / 'agent-tmp' / ''.join(c if c.isalnum() or c in '-_.' else '_' for c in key)
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    return path


def last_assistant(session_dir):
    files = sorted(Path(session_dir).glob('*.jsonl'), key=lambda p: p.stat().st_mtime)
    if not files:
        return None, None
    last = None
    for line in files[-1].open():
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        message = entry.get('message') if entry.get('type') == 'message' else None
        if message and message.get('role') == 'assistant':
            last = message
    return str(files[-1]), last


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--case-dir', type=Path, required=True)
    parser.add_argument('--url', default=os.environ.get('EMBODIED_OPENAI_BASE_URL'))
    parser.add_argument('--model', default=os.environ.get('QWEN_MODEL'))
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if not args.url or args.url.rstrip('/').endswith('/v1'):
        parser.error('Pass the vLLM origin without /v1')
    workspace = args.workspace.resolve()
    case = args.case_dir.resolve()
    state_dir = workspace / '.runtime'
    marker = state_dir / 'agent-started'
    if marker.exists() and not args.resume:
        parser.error('Initialize a fresh workspace for every new session; --resume continues this exact session')
    if args.resume and not marker.exists():
        parser.error('Nothing to resume in this workspace')
    marker.touch(exist_ok=True)
    trace_dir, session_dir, home = case / 'llm_trace', case / 'pi-sessions', case / 'pi-home'
    authorization = None
    fallback_authorizations = []
    api_key_file = os.environ.get('ROBOT_UPSTREAM_API_KEY_FILE') or os.environ.get('BEHAVIOR_UPSTREAM_API_KEY_FILE')
    api_key = os.environ.get('ROBOT_API_KEY') or os.environ.get('OPENAI_API_KEY')
    if api_key_file:
        key = Path(api_key_file).read_text().strip()
        if not key:
            parser.error(f'Empty API key file: {api_key_file}')
        authorization = 'Bearer ' + key
    elif api_key:
        authorization = 'Bearer ' + api_key.strip()
    server, proxy_url = trace_proxy.start(
        args.url, trace_dir, segment_tokens=segment_limit(), authorization=authorization,
        fallback_authorizations=fallback_authorizations)
    write_config(home, proxy_url, args.model)
    env = {k: v for k, v in os.environ.items() if k.lower() not in (
        'http_proxy', 'https_proxy', 'all_proxy')}
    if authorization:
        for secret in ('ROBOT_API_KEY', 'ROBOT_UPSTREAM_API_KEY_FILE', 'BEHAVIOR_UPSTREAM_API_KEY_FILE',
                       'ANTHROPIC_AUTH_TOKEN', 'ANTHROPIC_API_KEY', 'OPENAI_API_KEY'):
            env.pop(secret, None)
    env.update(PI_CODING_AGENT_DIR=str(home), PI_OFFLINE='1', PI_SKIP_VERSION_CHECK='1',
               PI_TELEMETRY='0', ROBOT_WORKSPACE=str(workspace),
               ROBOT_PI_HOOK_PYTHON=sys.executable, ROBOT_PI_HOOK_BRIDGE=str(HERE / 'workspace_hooks.py'),
               PYTHONDONTWRITEBYTECODE='1',
               PATH=os.pathsep.join([str(Path(sys.executable).parent), str(NODE_BIN), env['PATH']]))
    command = [str(NODE_BIN / 'node'), str(PI_CLI), '-p', '--model', f'{PROVIDER}/{args.model}',
               '--thinking', 'high', '--tools', TOOLS, '-ne', '-e', str(HERE / 'robot_workspace.ts'),
               '--session-dir', str(session_dir)]
    if args.resume:
        command.append('--continue')
    scratch = private_tmp(case)
    if scratch:
        # Same uid and pid namespace, so worker-token cleanup still sees pi
        # and its tools. bwrap does not forward signals; --info-fd reports
        # the inner pid for forward() below.
        info, info_write = os.pipe()
        command = ['bwrap', '--dev-bind', '/', '/', '--bind', str(scratch), '/tmp',
                   '--info-fd', str(info_write), '--', *command]
    print(f'Starting pi at {workspace} via {args.url} ({args.model}); trace {trace_dir}; '
          f'private /tmp {scratch or "unavailable (shared /tmp)"}', file=sys.stderr, flush=True)
    started = time.time()
    child = subprocess.Popen(command, cwd=workspace, env=env, stdin=sys.stdin,
                             stdout=subprocess.PIPE, stderr=sys.stderr,
                             pass_fds=(info_write,) if scratch else ())
    target = child.pid
    if scratch:
        os.close(info_write)
        with os.fdopen(info) as stream:
            started_info = stream.read()
        if started_info:
            target = json.loads(started_info)['child-pid']

    def forward(sig, frame):
        with contextlib.suppress(ProcessLookupError):
            os.kill(target, sig)
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, forward)
    text = child.stdout.read().decode(errors='replace')
    code = child.wait()
    server.shutdown()
    session_file, last = last_assistant(session_dir)
    stop = (last or {}).get('stopReason')
    is_error = code != 0 or last is None or stop in ('error', 'aborted')
    summary = json.loads((trace_dir / 'summary.json').read_text()) if (trace_dir / 'summary.json').exists() else {}
    print(json.dumps({'type': 'result', 'subtype': 'error' if is_error else 'success',
                      'is_error': is_error, 'exit_code': code, 'stop_reason': stop,
                      'error_message': (last or {}).get('errorMessage'),
                      'result': text, 'session_file': session_file, 'trace': summary,
                      'duration_ms': int((time.time() - started) * 1000)}, ensure_ascii=False))
    sys.exit(code if code != 0 else (1 if is_error else 0))


if __name__ == '__main__':
    main()
