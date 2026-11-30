"""Launch pi in one initialized R1_pro workspace inside the allow-list sandbox.

stdin carries the rendered user message (workspace instructions + archived prompt).
Every action-model and summary request goes through a host-side trace proxy that
records it and verifies the served weights; inside the sandbox the agent reaches
those proxies only through unix-socket relays (no host network). stdout receives
one JSON result object like ``claude -p --output-format json``.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import relay  # noqa: E402
import sandbox  # noqa: E402
import trace_proxy  # noqa: E402

def _discover_pi_root() -> Path:
    if os.environ.get('ROBOT_PI_ROOT'):
        return Path(os.environ['ROBOT_PI_ROOT']).resolve()
    default = Path.home() / '.local/opt/pi-1.3.0'
    if default.exists():
        return default
    pi_bin = shutil.which('pi')
    if pi_bin:
        return Path(pi_bin).resolve().parents[2]
    return default


def _discover_node_bin() -> Path:
    if os.environ.get('ROBOT_PI_NODE_BIN'):
        return Path(os.environ['ROBOT_PI_NODE_BIN']).resolve()
    node_bin = shutil.which('node')
    if node_bin:
        return Path(node_bin).resolve().parent
    for cand in sorted((Path.home() / '.local/opt').glob('node-*/bin'), reverse=True):
        if (cand / 'node').is_file():
            return cand
    return Path('/usr/bin')


PI_ROOT = _discover_pi_root()
NODE_BIN = _discover_node_bin()
PI_CLI = PI_ROOT / 'node_modules/@earendil-works/pi-coding-agent/dist/bundle/cli.js'
NATIVE_TOOLS = Path(os.environ['ROBOT_NATIVE_TOOLS_DIR']) if os.environ.get('ROBOT_NATIVE_TOOLS_DIR') else (HERE.parent / 'native-tools')
PROVIDER = 'vllm'
TOOLS = 'read,bash,grep,find,ls'
ACTION_PORT, SUMMARY_PORT = 41001, 41002


def write_config(home, model, limits, *, thinking='high', use_session_buffer=False):
    home.mkdir(parents=True, exist_ok=True)
    compat = {'thinkingFormat': 'qwen-chat-template', 'supportsDeveloperRole': False,
              'supportsReasoningEffort': False, 'supportsStore': False,
              'maxTokensField': 'max_tokens', 'supportsUsageInStreaming': True}
    model_config = {'id': model, 'name': model, 'reasoning': True, 'input': ['text', 'image'],
                    'contextWindow': limits['context_window'], 'maxTokens': limits['max_tokens'],
                    'cost': {'input': 0, 'output': 0, 'cacheRead': 0, 'cacheWrite': 0}}
    if thinking == 'xhigh':
        # Pi exposes xhigh only when the model declares support. Qwen reads effort
        # from its chat template arguments, alongside the existing thinking switches.
        model_config['thinkingLevelMap'] = {'xhigh': 'xhigh'}
        compat['thinkingFormat'] = 'chat-template'
        compat['chatTemplateKwargs'] = {
            'enable_thinking': {'$var': 'thinking.enabled'},
            'preserve_thinking': True,
            'reasoning_effort': {'$var': 'thinking.effort', 'omitWhenOff': True},
        }
    models = {'providers': {PROVIDER: {
        'baseUrl': f'http://127.0.0.1:{ACTION_PORT}/v1', 'api': 'openai-completions', 'apiKey': 'local-qwen',
        'compat': compat, 'models': [model_config]}}}
    settings = {
        'defaultProvider': PROVIDER, 'defaultModel': model, 'defaultThinkingLevel': thinking,
        'quietStartup': True, 'cacheWarming': 'off', 'enableSkillCommands': False,
        'defaultProjectTrust': 'always', 'httpIdleTimeoutMs': 3600000,
        'images': {'autoResize': False},
        'compaction': {'enabled': True, 'reserveTokens': limits['reserve_tokens'],
                       'keepRecentTokens': limits['keep_recent_tokens']},
        'retry': {'enabled': True, 'maxRetries': 10, 'baseDelayMs': 5000, 'maxAgentDelayMs': 300000,
                  'provider': {'timeoutMs': 3600000, 'maxRetries': 0}},
    }
    if use_session_buffer:
        settings['httpIdleTimeoutMs'] = 0
        del settings['retry']['provider']['timeoutMs']
    (home / 'models.json').write_text(json.dumps(models, indent=2) + '\n')
    (home / 'settings.json').write_text(json.dumps(settings, indent=2) + '\n')
    return models, settings


def infra_event(case, event, **fields):
    with (case / 'infrastructure_events.jsonl').open('a') as out:
        out.write(json.dumps({'at': time.time(), 'source': 'launch.py', 'event': event, **fields}, default=str) + '\n')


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
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--contract', type=Path, required=True, help='agent_contract.json written by the case runner')
    ap.add_argument('--resume', action='store_true')
    args = ap.parse_args()
    c = json.loads(args.contract.read_text())
    workspace, case = Path(c['workspace']).resolve(), Path(c['case_dir']).resolve()
    marker = workspace / '.runtime' / 'agent-started'
    if marker.exists() and not args.resume:
        ap.error('Initialize a fresh workspace for every new session; --resume continues this exact session')
    marker.touch(exist_ok=True)
    limits = c['limits']
    thinking = c.get('thinking', 'high')
    if not limits['max_tokens'] <= limits['reserve_tokens'] < limits['context_window']:
        ap.error(f'inconsistent limits {limits}')
    a, s = c['action'], c['summary']
    key = c.get('session_key')
    use_session_buffer = c.get('use_action_session_buffer', False)
    action_srv, action_port, action_id = trace_proxy.start(
        a['upstream'], case / 'llm_trace', role='action', model=a['model'], root=a['root'],
        expect_tools=True, allowed_models=[a['model']], enforce=a.get('identity', 'enforce') == 'enforce',
        session_key=key, use_session_buffer=use_session_buffer)
    summary_srv, summary_port, summary_id = trace_proxy.start(
        s['upstream'], case / 'summary_trace', role='summary', model=s['model'], root=s['root'],
        expect_tools=False, allowed_models=[s['model']], enforce=s.get('identity', 'enforce') == 'enforce',
        session_key=key)
    deadline = time.time() + 1800
    while True:
        identities = {'action': action_id.check(), 'summary': summary_id.check()}
        if identities['action'].get('served') is not None or time.time() > deadline:
            break
        infra_event(case, 'identity_listing_retry', identities=identities)
        time.sleep(15)
        action_id.cached = summary_id.cached = None
    (case / 'MODEL_IDENTITY_AT_START.json').write_text(json.dumps(identities, indent=2))
    if not identities['action']['ok']:
        print(json.dumps({'type': 'result', 'subtype': 'error', 'is_error': True,
                          'error_message': 'action model identity check failed', 'identity': identities}))
        sys.exit(3)
    # Unix socket paths are limited to 108 bytes; the NAS case path is too long.
    sock = Path(tempfile.mkdtemp(prefix='parity-sock-', dir='/tmp'))
    (case / 'SOCKET_DIR').write_text(str(sock) + '\n')
    relay.start('outside', [f'{sock}/action.sock:{action_port}', f'{sock}/summary.sock:{summary_port}'])
    home, pi_home, sessions, tmp = case / 'home', case / 'pi-home', case / 'pi-sessions', case / 'sandbox-tmp'
    audit = case / 'agent-audit'  # bound rw: the extension's summary audit must survive the sandbox
    for d in (home, sessions, tmp, audit):
        d.mkdir(exist_ok=True)
    models, settings = write_config(pi_home, a['model'], limits, thinking=thinking, use_session_buffer=use_session_buffer)
    (pi_home / 'bin').mkdir(exist_ok=True)
    for name in ('rg', 'fd'):
        target = pi_home / 'bin' / name
        if not target.exists():
            src_tool = NATIVE_TOOLS / name if (NATIVE_TOOLS / name).is_file() else (Path(shutil.which(name)) if shutil.which(name) else None)
            if src_tool and src_tool.is_file():
                shutil.copy2(src_tool, target)
    wpy = str(workspace / '.venv/bin/python')
    env = {
        'HOME': str(home), 'TMPDIR': '/tmp', 'LANG': 'C.UTF-8', 'TERM': 'dumb',
        'PATH': os.pathsep.join([str(workspace / '.venv/bin'), str(pi_home / 'bin'), str(NODE_BIN), '/usr/local/bin', '/usr/bin', '/bin']),
        'PI_CODING_AGENT_DIR': str(pi_home), 'PI_OFFLINE': '1', 'PI_SKIP_VERSION_CHECK': '1', 'PI_TELEMETRY': '0',
        'ROBOT_WORKSPACE': str(workspace), 'ROBOT_PI_HOOK_PYTHON': wpy,
        'ROBOT_PI_HOOK_BRIDGE': str(HERE / 'workspace_hooks.py'), 'PYTHONDONTWRITEBYTECODE': '1',
        'ROBOT_PI_SUMMARY_URL': f'http://127.0.0.1:{SUMMARY_PORT}/v1', 'ROBOT_PI_SUMMARY_MODEL': s['model'],
        'ROBOT_PI_SUMMARY_ROUTE': s['upstream'], 'ROBOT_PI_SUMMARY_MAX_TOKENS': str(s['max_tokens']),
        'ROBOT_PI_SUMMARY_AUDIT': str(audit / 'summary-routing-audit.jsonl'),
        'ROBOT_PI_COMPACT_PROMPT': str(HERE / 'claude_2.1.259_compact_prompt.txt'),
        'ROBOT_PI_XHIGH_MODE': '1' if thinking == 'xhigh' else '',
        'ROBOT_PI_SUMMARY_XHIGH': '1' if c.get('summary_xhigh') else '',
        'CUDA_DEVICE_ORDER': 'PCI_BUS_ID', 'NO_PROXY': '*', 'no_proxy': '*',
        'ROBOT_PI_NO_EARLY_HANDIN': '1' if c.get('no_early_handin') else '',
        'ROBOT_PI_KEEP_GOING_AUDIT': str(audit / 'keep-going-audit.jsonl'),
    }
    def build(resume):
        pi_argv = [str(NODE_BIN / 'node'), str(PI_CLI), '-p', '--model', f'{PROVIDER}/{a["model"]}',
                   '--thinking', thinking, '--tools', TOOLS, '-ne', '-ns', '-np', '--no-themes', '--no-mcp',
                   '-e', str(HERE / 'robot_workspace.ts'), '--session-dir', str(sessions)]
        if resume:
            pi_argv.append('--continue')
        inner = (f'{wpy} {HERE / "relay.py"} inside {ACTION_PORT}:{sock}/action.sock {SUMMARY_PORT}:{sock}/summary.sock'
                 f' >/dev/null 2>&1 & exec ' + ' '.join(f"'{x}'" for x in pi_argv))
        return sandbox.command(
            workspace=workspace, evidence=Path(c['evidence_dir']).resolve(), home=home, tmp=tmp,
            shared_env=Path(c['shared_env']).resolve(),
            readonly=[PI_ROOT, NODE_BIN.parent, HERE.parent],
            writable=[pi_home, sessions, sock, audit, Path(c['driver_socket_dir']).resolve()],
            env=env, argv=['/bin/bash', '-c', inner])
    command = build(args.resume)
    (case / 'AGENT_LAUNCH.json').write_text(json.dumps({
        'at': time.time(), 'sandbox_command': command, 'limits': limits, 'action': a, 'summary': s,
        'pi_models': models, 'pi_settings': settings, 'proxy_ports': {'action': action_port, 'summary': summary_port},
        'tools': TOOLS, 'thinking': thinking}, indent=2))
    print(f'Starting pi in sandbox at {workspace}; action {a["upstream"]} summary {s["upstream"]}', file=sys.stderr, flush=True)
    started = time.time()
    state = {'child': None}

    def forward(sig, frame):
        state['stop'] = True
        try:
            os.killpg(state['child'].pid, sig)
        except (ProcessLookupError, AttributeError):
            pass
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, forward)
    stdin_data = sys.stdin.buffer.read()
    texts, retries = [], 0
    while True:
        child = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=sys.stderr,
                                 start_new_session=True)
        state['child'] = child
        out, _ = child.communicate(stdin_data)
        code = child.returncode
        texts.append(out.decode(errors='replace'))
        _, last_msg = last_assistant(sessions)
        stop_reason = (last_msg or {}).get('stopReason')
        failed = code != 0 or last_msg is None or stop_reason in ('error', 'aborted')
        # Infrastructure recovery (API/transport errors, crashed client): continue the same
        # pi session on the same episode with backoff. Signals from the orchestrator stop it.
        if not failed or state.get('stop') or code < 0 or retries >= 12:
            break
        retries += 1
        delay = min(300, 30 * retries)
        infra_event(case, 'pi_exit_continue', exit_code=code, stop_reason=stop_reason,
                    error=(last_msg or {}).get('errorMessage'), retry=retries, delay_s=delay)
        time.sleep(delay)
        command = build(True)
        stdin_data = b'Continue.'
    text = ''.join(texts)
    action_srv.shutdown()
    summary_srv.shutdown()
    shutil.rmtree(sock, ignore_errors=True)
    session_file, last = last_assistant(sessions)
    stop = (last or {}).get('stopReason')
    is_error = code != 0 or last is None or stop in ('error', 'aborted')
    print(json.dumps({'type': 'result', 'subtype': 'error' if is_error else 'success', 'is_error': is_error,
                      'exit_code': code, 'stop_reason': stop, 'error_message': (last or {}).get('errorMessage'),
                      'result': text, 'session_file': session_file,
                      'action_trace': json.loads((case / 'llm_trace/summary.json').read_text()) if (case / 'llm_trace/summary.json').exists() else {},
                      'duration_ms': int((time.time() - started) * 1000)}, ensure_ascii=False))
    sys.exit(code if code != 0 else (1 if is_error else 0))


if __name__ == '__main__':
    main()
