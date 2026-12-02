"""Run the Agent Dev Pi launcher against the configured OpenAI-compatible router."""
import argparse
import http.client
import json
from pathlib import Path
import runpy
import socket
import sys
import time
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
HARNESS = HERE / 'roboharness_v2_runtime/harness/pi_rd'
BOOTSTRAP_ERROR = "bwrap: Can't create file at /run/robodojo-harness-v2-hooks.py: Permission denied"


def _load_binding() -> dict:
    path = HERE / 'MODEL_BINDING.json'
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def recover_unstarted_pi(argv):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--workspace', type=Path)
    parser.add_argument('--case-dir', type=Path)
    parser.add_argument('--resume', action='store_true')
    args, _ = parser.parse_known_args(argv)
    if args.resume or args.workspace is None or args.case_dir is None:
        return
    marker = args.workspace / '.runtime' / 'agent-started'
    if not marker.is_file() or any((args.case_dir / 'pi-sessions').glob('*.jsonl')):
        return
    requests = args.case_dir / 'llm_trace' / 'requests.jsonl'
    if requests.is_file() and requests.stat().st_size:
        return
    recovered = marker.with_name('agent-started.failed-bwrap-bootstrap')
    if recovered.exists():
        return
    for path in args.case_dir.parent.glob('agent-*.stderr'):
        if BOOTSTRAP_ERROR in path.read_text(errors='replace'):
            marker.rename(recovered)
            return
    session_dir = args.case_dir / 'pi-sessions'
    request_log = args.case_dir / 'llm_trace' / 'requests.jsonl'
    if not any(session_dir.glob('*.jsonl')) and not (request_log.is_file() and request_log.stat().st_size):
        marker.rename(marker.with_name(f'agent-started.failed-unstarted-{time.time_ns()}'))


def preserve_router_queue_position(trace_proxy):
    """Enable TCP keepalive on long-running HTTP /chat/completions connections."""
    original = trace_proxy.make_handler

    def make_handler(upstream, trace, *args, **kwargs):
        handler = original(upstream, trace, *args, **kwargs)
        origin = urlsplit(upstream)
        if origin.scheme != 'http' or not origin.hostname:
            return handler
        port = origin.port or 80
        original_connect = handler.connect

        def connect(self):
            if self.command != 'POST' or not self.path.rstrip('/').endswith('/chat/completions'):
                return original_connect(self)
            connection = http.client.HTTPConnection(origin.hostname, port, timeout=10)
            try:
                connection.connect()
                connection.sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
                connection.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, 60)
                connection.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, 15)
                connection.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPCNT, 4)
                connection.sock.settimeout(None)
            except OSError:
                connection.close()
                raise
            return connection

        handler.connect = connect
        return handler

    trace_proxy.make_handler = make_handler


def main():
    recover_unstarted_pi(sys.argv[1:])
    binding = _load_binding()
    configured_model = binding.get('model')
    reasoning_effort = binding.get('reasoning_effort') or 'xhigh'
    summary_model = binding.get('summary_model')
    summary_policy = HERE / 'SUMMARY_POLICY.json'

    sys.path[:0] = [str(HARNESS), str(HARNESS.parent.parent / 'pi_agent')]
    import flashnext_summary
    import launch
    import trace_proxy

    preserve_router_queue_position(trace_proxy)
    write_config = launch.write_config
    popen = launch.subprocess.Popen
    launch.subprocess = type(launch.subprocess)('harness_v2_subprocess')
    launch.subprocess.__dict__.update(sys.modules['subprocess'].__dict__)

    def launch_harness_v2(command, *args, **kwargs):
        if not isinstance(command, list) or str(launch.PI_CLI) not in command:
            return popen(command, *args, **kwargs)
        command = list(command)
        if command[0] != 'bwrap' or '--' not in command:
            raise RuntimeError('Finaltest requires the private Pi bubblewrap sandbox')
        command[command.index('--thinking') + 1] = reasoning_effort
        env = kwargs['env']
        local = Path.home() / '.cache' / HERE.name
        clocks = local / 'evaluation-clocks' / env['ROBOT_RUN_ID']
        hooks = Path(__file__).resolve().with_name('final_hooks.py')
        workspace_hooks = HERE / 'roboharness_v2_runtime' / 'pi_agent' / 'workspace_hooks.py'
        if not workspace_hooks.is_file():
            raise FileNotFoundError(f'isolated workspace hook bridge missing: {workspace_hooks}')
        index = command.index('--')
        command[index:index] = [
            '--ro-bind', str(hooks), '/tmp/robodojo-harness-v2-hooks.py',
            '--ro-bind', str(workspace_hooks), '/tmp/robodojo-harness-v2-workspace-hooks.py',
            '--ro-bind', str(clocks), '/tmp/robodojo-harness-v2-clock',
        ]
        env['ROBOT_PI_HOOK_BRIDGE'] = '/tmp/robodojo-harness-v2-hooks.py'
        env['ROBOT_PI_WORKSPACE_HOOK_BRIDGE'] = '/tmp/robodojo-harness-v2-workspace-hooks.py'
        return popen(command, *args, **kwargs)

    launch.subprocess.Popen = launch_harness_v2

    def write_fullmix_config(home, proxy_url, model):
        write_config(home, proxy_url, model)
        if not configured_model or model == configured_model:
            path = home / 'settings.json'
            settings = json.loads(path.read_text())
            settings['defaultThinkingLevel'] = reasoning_effort
            models_path = home / 'models.json'
            models = json.loads(models_path.read_text())
            provider = models['providers'][launch.PROVIDER]
            provider['models'][0]['thinkingLevelMap'] = {reasoning_effort: reasoning_effort}
            provider['compat'].update(thinkingFormat='chat-template', chatTemplateKwargs={
                'enable_thinking': {'$var': 'thinking.enabled'},
                'preserve_thinking': True,
                'reasoning_effort': {'$var': 'thinking.effort', 'omitWhenOff': True},
            })
            models_path.write_text(json.dumps(models, indent=2) + '\n')
            settings['httpIdleTimeoutMs'] = 0
            settings['retry']['provider'].pop('timeoutMs', None)
            path.write_text(json.dumps(settings, indent=2) + '\n')

    launch.write_config = write_fullmix_config

    if summary_policy.is_file() and summary_model:
        orig_install = flashnext_summary.install

        def install_summary(proxy, *args, **kwargs):
            flashnext_summary.MODEL = summary_model
            kwargs['policy_file'] = summary_policy
            return orig_install(proxy, *args, **kwargs)

        flashnext_summary.install = install_summary
    else:
        flashnext_summary.POLICY_FILE = None

    runpy.run_path(str(HARNESS / 'launch_pi_rd.py'), run_name='__main__')


if __name__ == '__main__':
    main()
