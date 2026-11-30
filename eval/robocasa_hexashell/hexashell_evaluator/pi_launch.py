"""Launch native Pi using the repository's bundled pi_agent launcher and extensions."""
import importlib.util
import json
import os
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hexashell_evaluator.agent_isolation import IsolatedSubprocess
from hexashell_evaluator.agent_lifecycle import retry_policy, write_receipt
from hexashell_evaluator import native_trace_proxy
from hexashell_evaluator.provenance import resolve_pi_agent


if __name__ == '__main__':
    pi_agent_dir = resolve_pi_agent()
    source = pi_agent_dir / 'launch.py'
    spec = importlib.util.spec_from_file_location('hexashell_native_pi_launcher', source)
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    launcher.trace_proxy = native_trace_proxy
    original_write_config = launcher.write_config

    def write_config(home, proxy_url, model):
        original_write_config(home, proxy_url, model)
        settings = home / 'settings.json'
        config = json.loads(settings.read_text())
        if wall_seconds := os.environ.get('HEXA_AGENT_WALL_SECONDS'):
            config['retry'] = retry_policy(int(wall_seconds))
            write_receipt(settings, config)

    launcher.write_config = write_config
    launcher.PI_CLI = Path(__file__).with_name('pi_entry.mjs')
    workspace = Path(sys.argv[sys.argv.index('--workspace') + 1]).resolve()
    case = Path(sys.argv[sys.argv.index('--case-dir') + 1]).resolve()
    (case / 'pi-sessions').mkdir(parents=True, exist_ok=True)
    launcher.subprocess = IsolatedSubprocess(workspace, case, pi_agent_dir, Path(__file__).parent)
    launcher.main()
