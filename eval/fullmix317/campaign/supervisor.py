"""One independent official simulator; preload remains frozen until model binding."""
import argparse
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
import traceback

from fleet_common import E, H, LOCAL, LOOPBACK_WS_PING_TIMEOUT_S, SIM, read, write


def ensure_local_template(plan):
    """Materialize a host-local workspace template on the same filesystem as LOCAL."""
    LOCAL.mkdir(parents=True, exist_ok=True)
    ready = LOCAL / 'template-ready.json'
    template = LOCAL / 'template'
    if ready.is_file() and (template / '.venv').exists():
        return

    candidates = []
    if plan.get('local_template_dir'):
        candidates.append(Path(plan['local_template_dir']))
    cache_home = Path.home() / '.cache'
    if cache_home.is_dir():
        for marker in sorted(cache_home.glob('*/template-ready.json')):
            candidates.append(marker.parent)
    source = next(
        (p for p in candidates
         if (p / 'template-ready.json').is_file()
         and (p / 'template' / '.venv').exists()
         and (p / 'template' / '.venv').stat().st_dev == LOCAL.stat().st_dev),
        None,
    )
    if source is not None:
        for target in (ready, template):
            if target.is_symlink() or target.exists():
                if target.is_dir() and not target.is_symlink():
                    raise RuntimeError(f'unsafe non-symlink template path: {target}')
                target.unlink()
        ready.symlink_to(source / 'template-ready.json')
        template.symlink_to(source / 'template', target_is_directory=True)
        return

    bundled = H.parent / 'ARX_X5_V2'
    if not (bundled / '.venv').exists():
        raise RuntimeError(
            f'no verified local template available for {LOCAL} and bundled {bundled}/.venv is missing; '
            'run harness/ARX_X5_Agent-dev/setup.sh first or set tool_interpreter_workspace in the profile'
        )
    if template.is_symlink():
        template.unlink()
    elif template.exists():
        shutil.rmtree(template)
    shutil.copytree(bundled, template, symlinks=False, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    write(ready, {'at': time.time(), 'source': str(bundled)})


def _resolve_cache_seed(plan):
    if plan.get('cache_seed_root'):
        p = Path(plan['cache_seed_root'])
        if p.is_dir():
            return p
    cache_home = Path.home() / '.cache'
    if cache_home.is_dir():
        for candidate in sorted(cache_home.glob('*/kit/*/cache')):
            if candidate.is_dir():
                return candidate
    return None


def _resolve_evaluator_python(plan):
    configured = plan.get('evaluator_python') or os.environ.get('ROBODOJO_EVALUATOR_PYTHON')
    if configured:
        return Path(configured)
    if os.environ.get('CONDA_PREFIX'):
        cand = Path(os.environ['CONDA_PREFIX']) / 'bin/python'
        if cand.is_file():
            return cand
    found = shutil.which('python') or shutil.which('python3')
    if found:
        return Path(found)
    raise RuntimeError('evaluator_python is not configured in profile/PLAN.json')


def stop(p):
    if p is None or p.poll() is not None:
        return
    try:
        os.killpg(p.pid, signal.SIGTERM)
        p.wait(15)
    except ProcessLookupError:
        pass
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        p.wait()


def main(host, jobid, gpu, batchid):
    plan = read(E / 'PLAN.json')
    job = next(j for j in plan['jobs'] if j['id'] == jobid)
    assigned = read(E / 'assignments' / f'{host}.json').get('jobs', [])
    if jobid not in assigned:
        raise RuntimeError(f'{jobid} is no longer assigned to {host}')
    C = E / 'campaigns' / host
    batch = C / 'batches' / batchid
    assert not (batch / 'manifest.json').exists() or read(batch / 'manifest.json').get('admission_placeholder') is True
    env = {
        k: v for k, v in os.environ.items()
        if not k.startswith(('ROBODOJO_', 'ROBOHARNESS_', 'BEHAVIOR_'))
        and k not in ['PYTHONPATH', 'PYTHONHOME']
        and k.lower() not in ['http_proxy', 'https_proxy', 'all_proxy']
    }
    cache = _resolve_cache_seed(plan)
    env.update(
        RDLIVE_HARNESS=str(H),
        RDLIVE_CAMPAIGN=str(C),
        RDLIVE_LOCAL=str(LOCAL),
        RDLIVE_VIDEO_ENCODER_POLICY='low_buffer_v1',
        RDLIVE_SEED_NV_SHADERCACHE='0',
        OMP_NUM_THREADS='1',
        OPENBLAS_NUM_THREADS='1',
        MKL_NUM_THREADS='1',
        MALLOC_ARENA_MAX='2',
        PYTHONDONTWRITEBYTECODE='1',
        PYTHONUNBUFFERED='1',
    )
    if cache is not None:
        env['RDLIVE_CACHE_SEED_ROOT'] = str(cache)
    if plan.get('layouts'):
        env['ROBOHARNESS_LAYOUTS'] = str(plan['layouts'])
    if plan.get('sandbox_hide_paths'):
        env['ROBOT_SANDBOX_HIDE_PATHS'] = os.pathsep.join(plan['sandbox_hide_paths'])
    if plan.get('sandbox_ro_paths'):
        env['ROBOT_SANDBOX_RO_PATHS'] = os.pathsep.join(plan['sandbox_ro_paths'])
    if plan.get('cpu_camera_copy_hosts') and host in plan['cpu_camera_copy_hosts']:
        env['ROBOHARNESS_CPU_CAMERA_COPY'] = '1'
    if plan.get('pi_root'):
        env['ROBOT_PI_ROOT'] = str(plan['pi_root'])
    if plan.get('node_bin'):
        env['ROBOT_PI_NODE_BIN'] = str(plan['node_bin'])

    os.environ.update(env)
    sys.path[:0] = [str(SIM / 'shared_live'), str(H)]
    from final_cases import check_case
    import common

    common.check_case = check_case
    from prepare import prepare
    from start import driver_environment
    from tool_snapshot import verify

    ensure_local_template(plan)
    template = LOCAL / 'template'
    assert (LOCAL / 'template-ready.json').is_file() and (template / '.venv').stat().st_dev == LOCAL.stat().st_dev
    row = dict(job['row'])
    row['reuse_workspace'] = str(LOCAL / 'workspaces' / batchid / 'ARX_X5')
    prompt_path = Path(job['prompt_file'])
    if not prompt_path.is_absolute():
        prompt_path = E / prompt_path
    if not prompt_path.is_file():
        raise FileNotFoundError(f'evaluation prompt not found: {prompt_path}')
    manifest = {
        'id': batchid,
        'round_id': plan['id'],
        'model_role': job['group'],
        'task': job['task'],
        'seed': job['seed'],
        'gpu': gpu,
        'execution_host': host,
        'cases': [row],
        'case_source': 'objset',
        'physics_policy': 'cohort_barrier_v1',
        'action_lease_policy': 'request_lease_v1',
        'hot_refill': False,
        'hint': False,
        'mock_model': False,
        'production_policy': 'official_seed012_instance0_harness_v2',
        'group': job['group'],
        'loopback_ws_ping_timeout_s': LOOPBACK_WS_PING_TIMEOUT_S,
        'finish_policy': {**plan['finish_policy'], 'telemetry_file': str(C / 'model-queue-metrics.json')},
        'kit_root': str(Path('/dev/shm/rdhint-fm317repro-kit') / batchid),
        'evaluation_prompt': str(prompt_path),
        'case_specs': [{
            'case_key': row['case_key'],
            'eval_seed': job['seed'],
            'layout_id': job['instance'],
            'rng_seed': 0,
            'layout_path': row['layout_path'],
            'layout_sha256': row['layout_sha256'],
        }],
    }
    write(batch / 'manifest.json', manifest)
    manifest = prepare(batch)
    verify(manifest)
    from finish3_policy import workspace_policy

    workspace_policy(manifest['cases'][0], manifest['finish_policy'])
    (LOCAL / 'evaluation-clocks' / manifest['cases'][0]['run_id']).mkdir(parents=True, exist_ok=True)
    sock = socket.socket()
    sock.bind(('127.0.0.1', 0))
    manifest['cases'][0]['port'] = sock.getsockname()[1]
    write(batch / 'manifest.json', manifest)
    sock.close()

    broker = sim = agent = None

    def spawn(command, log, cwd, se):
        with (batch / log).open('w') as output:
            return subprocess.Popen(command, cwd=cwd, env=se, stdout=output, stderr=subprocess.STDOUT, start_new_session=True)

    try:
        broker = spawn([str(H.parent / 'ARX_X5_V2/.venv/bin/python'), str(E / 'broker_wrapper.py'), str(batch)],
                       'broker.log', H.parent / 'ARX_X5_V2', env)
        while True:
            if broker.poll() is not None:
                raise RuntimeError('Broker exited before startup')
            try:
                socket.create_connection(('127.0.0.1', manifest['cases'][0]['port']), timeout=.3).close()
                break
            except OSError:
                time.sleep(.5)
        python = _resolve_evaluator_python(plan)
        se = {
            **env,
            'CUDA_VISIBLE_DEVICES': str(gpu),
            'RD_SHARED_ROBOTS_PATH': manifest['assets'],
            'PYTHONPATH': f'{SIM}:{SIM}/XPolicyLab',
            'PATH': str(python.parent) + ':' + env.get('PATH', ''),
        }
        se.update(driver_environment(se))
        kit = '--enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera --portable-root ' + manifest['kit_root']
        ext_folder = Path(plan['ov_ext_folder']) if plan.get('ov_ext_folder') else (Path.home() / '.local/share/ov/data/exts/v2')
        if ext_folder.is_dir():
            kit += f' --ext-folder {ext_folder}'
        kit += ' --/app/hangDetector/enabled=false'
        sim = spawn([str(python), '-u', str(E / 'simulate_wrapper.py'), '--batch', str(batch),
                     '--device_id', str(gpu), '--headless', '--enable_cameras', '--kit_args', kit],
                    'simulator.log', SIM, se)
        agent = spawn([sys.executable, str(E / 'live_driver.py'), str(batch), jobid], 'driver.log', SIM, env)
        write(batch / 'owned_processes.json', {'supervisor': os.getpid(), 'broker': broker.pid, 'simulator': sim.pid, 'driver': agent.pid})

        def identity(pid):
            return {'pid': pid, 'start_ticks': int((Path('/proc') / str(pid) / 'stat').read_text().rsplit(')', 1)[1].split()[19])}

        write(batch / 'children.json', {'broker': identity(broker.pid), 'simulator': identity(sim.pid), 'driver': identity(agent.pid)})
        while sim.poll() is None:
            if broker.poll() is not None:
                raise RuntimeError('Broker exited during evaluation')
            if agent.poll() not in (None, 0) and not (batch / 'results/slot-0.json').exists():
                raise RuntimeError('Agent driver failed; see driver.log')
            if (batch / 'results/slot-0.json').exists():
                write(batch / 'scored.json', {'at': time.time(), 'waiting_for_video_finalization': True})
            time.sleep(2)
        write(batch / 'supervisor_result.json', {'state': 'complete' if sim.returncode == 0 else 'failed', 'exit_code': sim.returncode, 'at': time.time()})
    except BaseException as exc:
        write(batch / 'supervisor_result.json', {'state': 'failed', 'error': str(exc), 'traceback': traceback.format_exc(), 'at': time.time()})
        write(batch / 'stop.json', {'reason': 'infrastructure error: ' + str(exc)})
        raise
    finally:
        stop(agent)
        stop(sim)
        stop(broker)


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, lambda s, f: sys.exit(128 + s))
    p = argparse.ArgumentParser()
    p.add_argument('host')
    p.add_argument('jobid')
    p.add_argument('gpu', type=int)
    p.add_argument('batchid')
    a = p.parse_args()
    main(a.host, a.jobid, a.gpu, a.batchid)
