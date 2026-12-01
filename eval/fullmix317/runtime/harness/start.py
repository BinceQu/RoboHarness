"""Start one independent ARX_X5 workspace and the unmodified RoboDojo evaluator."""
import argparse
from datetime import datetime
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from zoneinfo import ZoneInfo
from assets import prepare, prepare_joint_config

def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('--robodojo', type=Path, default=Path(os.environ.get('ROBODOJO_DIR', '3rd_party/RoboDojo')))
    parser.add_argument('--evaluator-env', type=Path, default=Path(os.environ.get('ROBODOJO_ENV', sys.prefix)))
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--task', default='general_pickup')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--id')
    parser.add_argument('--private-kit-cache', action='store_true',
                        help='give the evaluator its own Kit portable root (needed for concurrent evaluators)')
    parser.add_argument('--template', default='ARX_X5',
                        help='workspace template directory next to robodojo_evaluator (e.g. ARX_X5_V2)')
    parser.add_argument('--without-evaluator-planner', action='store_true',
                        help='Use native need_planner=False for joint-only evaluation')
    return parser

DDC_FILES = ('cacheindex.dat', 'smallcachedata_0', 'largecachedata_0')


def seed_derived_data(cache, task):
    """Copy the texture cache (DerivedDataCache) of the newest completed run of the same task.

    A fresh private cache recompresses every texture: the first render after reset then takes
    40-75 min (11-02: insert_tubes, swap_T timed out loading). Only finished runs are used as the
    source (no writer), and each run still gets its own copy (shared caches corrupted, 10-31)."""
    import json, shutil
    base = str(task).removesuffix('_random')
    best, fallback = None, None
    for status in (Path(__file__).resolve().parent/'runs').glob('rdhint-*/status.json'):
        try:
            state = json.loads(status.read_text())
        except (OSError, ValueError):
            continue
        source = status.parent/'kit_portable/cache/DerivedDataCache'
        if state.get('phase') != 'complete' or not all((source/name).is_file() for name in DDC_FILES):
            continue
        mtime = status.stat().st_mtime
        if str(state.get('task', '')).removesuffix('_random') == base:
            if best is None or mtime > best[0]:
                best = (mtime, source)
        elif fallback is None or mtime > fallback[0]:
            fallback = (mtime, source)  # another task: table, robot and shared assets are cached
    best = best or fallback
    if best is None:
        return None
    target = cache/'DerivedDataCache'
    target.mkdir(parents=True, exist_ok=True)
    for name in DDC_FILES:
        shutil.copy2(best[1]/name, target/name)
    return str(best[1])


def private_kit_root(evaluator_env, root, task=None):
    """A Kit portable root for one evaluator: shared shader caches hard-linked, DerivedDataCache
    seeded from a finished run of the same task when there is one (else fresh)."""
    import shutil
    shared = Path(evaluator_env)/'lib/python3.11/site-packages/isaacsim/kit/cache'
    cache = root/'cache'
    cache.mkdir(parents=True, exist_ok=True)
    for item in ('shadercache', 'nv_shadercache', 'ogn_generated', 'Kit'):
        source = shared/item
        if source.is_dir() and not (cache/item).exists():
            try:
                shutil.copytree(source, cache/item, copy_function=os.link)
            except OSError:
                shutil.copytree(source, cache/item)
    for item in ('data', 'logs'):
        (root/item).mkdir(exist_ok=True)
    if task and not (cache/'DerivedDataCache').exists():
        seeded = seed_derived_data(cache, task)
        (root/'seeded_from.txt').write_text(f'{seeded}\n')
    return root

def driver_environment(environment):
    """Hosts running NVIDIA kernel driver 550 with newer user-space Isaac libs need matching libs:
    without the matching libs Kit hangs while loading (11-01: pi runs stuck > 1 h in 'loading',
    zenity hang dialogs). Same setting as robodojo_demo_align/render_all.py --driver550."""
    try:
        version = Path('/sys/module/nvidia/version').read_text().strip()
    except OSError:
        return {}
    libs = Path.home()/'.local/lib/nvidia-550'
    if not version.startswith('550.') or not libs.is_dir():
        return {}
    icd = '/usr/share/vulkan/icd.d/nvidia_icd.json'
    return {'LD_LIBRARY_PATH': os.pathsep.join(p for p in (str(libs), environment.get('LD_LIBRARY_PATH', '')) if p),
            'VK_ICD_FILENAMES': icd, 'VK_DRIVER_FILES': icd}

WORKSPACE_ROOT = Path(os.environ.get('ROBOHARNESS_WORKSPACE_ROOT', Path.home() / '.cache/roboharness/rd_workspaces'))


def official_action_budget(robodojo, task):
    """The task's official evaluator step limit (`self.step_lim = N` in its task file)."""
    import re
    path = Path(robodojo)/'task/RoboDojo/tasks'/f'{task}.py'
    if not path.is_file():
        return None
    match = re.search(r'self\.step_lim\s*=\s*(\d+)', path.read_text())
    return int(match.group(1)) if match else None

def launch(args, *, benchmark=False):
    os.umask(0o077)
    here = Path(__file__).resolve().parent
    template = here.parent/getattr(args, 'template', 'ARX_X5')
    stamp = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d-%H%M%S')
    name = args.id or 'x5-'+stamp
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(('127.0.0.1', args.port))
    spec = importlib.util.spec_from_file_location('arx_session', template/'session.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    run = here/'runs'/name
    # The agent's workspace lives outside this repository: from runs/<id>/ARX_X5 a `cd ..` reached the
    # harness source, the scoring notes and other episodes' hints (pi runs 11-02 grepped them). Like the
    # hint-sameinst workspaces, its siblings are only other workspaces. runs/<id>/ARX_X5 links to it.
    real = WORKSPACE_ROOT/name/'ARX_X5'
    if getattr(args, 'template', 'ARX_X5') == 'ARX_X5_V2' and not (run/'ARX_X5').exists():
        run.mkdir(parents=True, exist_ok=True)
        if real.parent.exists():  # a relaunch under the same id: keep the old workspace aside
            real.parent.rename(real.parent.with_name(f'{name}.old-{int(time.time())}'))
        real.parent.mkdir(parents=True)
        workspace = module.create(real, name, args.task)
        (run/'ARX_X5').symlink_to(workspace)
    else:
        workspace = module.create(run/'ARX_X5', name, args.task)
    budget = official_action_budget(args.robodojo, args.task)
    if budget is not None:
        session = json.loads((workspace/'.session.json').read_text())
        session['action_budget'] = budget
        (workspace/'.session.json').write_text(json.dumps(session, indent=2)+'\n')
    if benchmark:
        from lifecycle import prepare_plan, identity, write_json
        prepare_plan(args, run)
        write_json(run/'owner.json', identity(os.getpid()))
    assets = prepare(args.robodojo, run/'evaluator_assets')
    environment = dict(os.environ)
    for key in list(environment):
        if key.startswith('ROBODOJO_HARNESS_') or key.startswith('ROBODOJO_INTERFACE_'):
            environment.pop(key)
    for key in ['PYTHONPATH','PYTHONHOME','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','http_proxy','https_proxy','all_proxy']:
        environment.pop(key, None)
    environment.update(ROBODOJO_RUN_ID=name, EVAL_NUM='1', ROBODOJO_MAX_BASH_RETRIES='0', PYTHONDONTWRITEBYTECODE='1',
                       ROBODOJO_USD_ASSET_PREFIX=environment.get('ROBODOJO_USD_ASSET_PREFIX',''))
    environment.update(OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='2')
    environment['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    server_args = [str(workspace/'.venv/bin/python'), str(here/'server.py'), '--workspace', str(workspace),
                   '--robodojo', str(args.robodojo), '--port', str(args.port)]
    with (run/'policy.log').open('w') as output:
        policy_environment = {**environment, 'MALLOC_ARENA_MAX': '2'}
        server = subprocess.Popen(server_args, stdout=output, stderr=subprocess.STDOUT, env=policy_environment,
                                  start_new_session=True, cwd=workspace)
    from lifecycle import identity, write_json
    children = {'policy': identity(server.pid)}
    write_json(run/'children.json', children)
    # Cold imports on NFS can exceed ten seconds after a host reboot.
    # This deadline covers service readiness only, before evaluation starts.
    policy_deadline = time.monotonic() + 300
    while time.monotonic() < policy_deadline:
        if server.poll() is not None:
            raise RuntimeError(f'Policy failed: see {run}/policy.log')
        try:
            with socket.create_connection(('127.0.0.1',args.port), timeout=.3):
                break
        except OSError:
            time.sleep(.1)
    else:
        server.terminate()
        raise RuntimeError('Policy did not bind its assigned port within 300 seconds')
    environment['PATH'] = str(args.evaluator_env/'bin')+os.pathsep+environment.get('PATH','')
    # The upstream CuRobo YAML contains an installation-specific absolute path.
    # Relocate paths in a per-run overlay; do not change assets or task physics.
    environment['ROBOHARNESS_ROBOTS_PATH'] = str(assets)
    if args.without_evaluator_planner:
        config_root = prepare_joint_config(args.robodojo, run/'evaluator_config')
        environment['ROBOHARNESS_ENV_CONFIG_PATH'] = str(config_root)
        if benchmark:
            from lifecycle import digest, read_json
            plan = read_json(run/'plan.json')
            plan['evaluator_config_override'] = {
                'key': 'robot.robots[*].need_planner', 'value': False,
                'reason': 'workspace sends joint actions; evaluator IK is unused',
                'source_sha256': digest(args.robodojo/'env_cfg/robot/dual_x5.yml'),
                'effective_path': str(config_root/'robot/dual_x5.yml'),
                'effective_sha256': digest(config_root/'robot/dual_x5.yml')}
            write_json(run/'plan.json', plan)
    else:
        environment.pop('ROBOHARNESS_ENV_CONFIG_PATH', None)
    environment['PYTHONPATH'] = os.pathsep.join([str(here/'path_shim'), str(args.robodojo.resolve())])
    if getattr(args, 'private_kit_cache', False):
        environment['ROBOHARNESS_KIT_PORTABLE_ROOT'] = str(private_kit_root(args.evaluator_env, run/'kit_portable',
                                                                            getattr(args, 'task', None)))
    if benchmark:
        environment.update(ROBODOJO_HARNESS_RUN_DIR=str(run),
                           ROBODOJO_HARNESS_CHUNK=f's{args.seed}_{args.task}')
    environment.update(driver_environment(environment))
    evaluator_args = ['bash',str(args.robodojo/'scripts/robodojo.sh'),'client',
        '--policy-name','RoboDojoInterface','--policy-host','127.0.0.1','--policy-port',str(args.port),
        '--env-gpu',str(args.gpu),'--task',args.task,'--env-cfg','robodojo_interface_arx_x5',
        '--seed',str(args.seed),'--ckpt','workspace-v2','--action-type','joint','--eval-num','1']
    with (run/'evaluator.log').open('w') as output:
        evaluator = subprocess.Popen(evaluator_args, cwd=args.robodojo, stdout=output, stderr=subprocess.STDOUT,
                                     env=environment, start_new_session=True)
    children['evaluator'] = identity(evaluator.pid)
    write_json(run/'children.json', children)
    record = {'created_at':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(), 'workspace':str(workspace),
              'gpu':args.gpu,'task':args.task,'seed':args.seed,'port':args.port,
              'policy_pid':server.pid,'evaluator_pid':evaluator.pid,
              'without_evaluator_planner': args.without_evaluator_planner,
              'policy_command':server_args,'evaluator_command':evaluator_args,
              'kind':'official evaluator, selected standard episode' if benchmark else
                     'development acceptance; no score until official evaluator completes'}
    (run/'run.json').write_text(json.dumps(record, indent=2)+'\n')
    return record, server, evaluator

def main():
    record, _, _ = launch(arguments().parse_args())
    print(json.dumps(record, indent=2))

if __name__ == '__main__':
    main()
