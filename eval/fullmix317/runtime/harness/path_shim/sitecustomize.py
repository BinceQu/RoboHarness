"""Evaluator-only relocation of the checked-out X5 robot assets."""
import os
from pathlib import Path

if os.environ.get('ROBODOJO_HARNESS_RUN_DIR'):
    from robodojo_eval_harness.selection import install
    install()

robot_path = os.environ.get('ROBOHARNESS_ROBOTS_PATH')
if robot_path:
    resolved = Path(robot_path).resolve(strict=True)
    from env import global_configs
    global_configs.ROBOTS_PATH = str(resolved)

config_path = os.environ.get('ROBOHARNESS_ENV_CONFIG_PATH')
if config_path:
    from env import global_configs
    global_configs.ENV_CONFIG_PATH = str(Path(config_path).resolve(strict=True))

# A private Kit portable root per evaluator (cache/, data/, logs/): concurrent evaluators
# that reuse another process's Kit DerivedDataCache hang at reset with blank camera
# frames (10-31). Appended to --kit_args, which AppLauncher hands to Kit after the
# evaluator's own argument parsing.
kit_root = os.environ.get('ROBOHARNESS_KIT_PORTABLE_ROOT')
if kit_root:
    import sys
    if sys.argv and sys.argv[0].endswith('src/eval_client/main.py') and '--kit_args' in sys.argv:
        index = sys.argv.index('--kit_args') + 1
        if index < len(sys.argv) and '--portable-root' not in sys.argv[index]:
            sys.argv[index] = sys.argv[index] + ' --portable-root ' + kit_root
        # Optional host-local Kit extension folder: ROBOHARNESS_KIT_EXTRA_ARGS adds a local
        # --ext-folder, as RDLIVE_KIT_ARGS does for shared_live (unset: unchanged behaviour).
        extra = os.environ.get('ROBOHARNESS_KIT_EXTRA_ARGS')
        if extra and index < len(sys.argv) and extra not in sys.argv[index]:
            sys.argv[index] = sys.argv[index] + ' ' + extra

# Hint data generation: run the episode on a reconstructed demo layout instead of the
# official one. Applied after the harness selection has verified the official layout,
# so every selected slot loads this file; the substitution is recorded in the run dir.
# (Wrapping selection.select keeps one import hook: two hooks on the same module would
# shadow each other.)
layout_file = os.environ.get('ROBOHARNESS_LAYOUT_FILE')
if layout_file:
    import json as _json

    def _substitute(manager):
        path = str(Path(layout_file).resolve(strict=True))
        replaced = {}
        for index, info in manager.seed_info.items():
            replaced[index] = info['scene_layout']
            info['scene_layout'] = path
        run_dir = os.environ.get('ROBODOJO_HARNESS_RUN_DIR')
        if run_dir:
            Path(run_dir, 'layout_substitution.json').write_text(_json.dumps(
                {'layout_file': path, 'replaced': replaced}, indent=1))

    if os.environ.get('ROBODOJO_HARNESS_RUN_DIR'):
        from robodojo_eval_harness import selection as _selection
        _select = _selection.select

        def _select_then_substitute(manager, *args, **kwargs):
            _select(manager, *args, **kwargs)
            _substitute(manager)
        _selection.select = _select_then_substitute
    else:
        from robodojo_eval_harness.import_hook import after_import

        def _use_layout(module):
            original = module.SeedManager.init_eval

            def init_eval(self, *args, **kwargs):
                original(self, *args, **kwargs)
                _substitute(self)
            module.SeedManager.init_eval = init_eval
        after_import('env.seed_manager.seed_manager', _use_layout)
