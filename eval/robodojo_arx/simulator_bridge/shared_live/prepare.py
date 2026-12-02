"""Prepare isolated agent workspaces and genuinely private writable Kit caches."""
import argparse
import importlib.util
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from common import *
from physics_policy import enforce_physics_policy
from cache_seed import copy_cache_seed

def prepare(batch):
    manifest = read(batch / 'manifest.json')
    enforce_physics_policy(manifest)
    leased = manifest.get('action_lease_policy') == 'request_lease_v1'
    if leased:
        from tool_snapshot import fingerprint
        manifest['tool_code_sha256'] = fingerprint(TEMPLATE)
        manifest['shell_timeout_policy'] = 'cohort_active_time_v1'
        manifest['bash_default_timeout_seconds'] = 600
        manifest['shell_wait_clock'] = 'per_session_v1'
    write(batch / 'phase.json', {'phase': 'preparing', 'at': now(), 'loaded_slots': 0, 'agent_running': 0})
    sys.path.insert(0, str(HARNESS))
    from assets import prepare as assets_prepare
    from start import seed_derived_data, official_action_budget
    # Only symlinks and a relocated curobo.yml; an interrupted earlier prepare left a partial tree.
    shutil.rmtree(batch / 'assets', ignore_errors=True)
    assets = assets_prepare(ROOT, batch / 'assets')
    local=LOCAL
    ready=(local/'template-ready.json').exists()
    template=local/'template' if ready else TEMPLATE
    kit = Path(manifest.get('kit_root',str(local/'kit'/batch.name if ready else batch/'kit')))
    manifest['kit_root']=str(kit)
    cache = kit / 'cache'
    cache.mkdir(parents=True, exist_ok=True)
    previous = Path(os.environ.get('RDLIVE_CACHE_SEED_ROOT',
                    str(ROOT / 'measurements/rdself-shared10-n10-b/kit/cache')))
    # nv_shadercache holds architecture-specific GPU shader binaries; set RDLIVE_SEED_NV_SHADERCACHE=0 on heterogeneous GPUs
    # it is useless, so RDLIVE_SEED_NV_SHADERCACHE=0 skips it.
    for name in ('data', 'logs'):
        (kit / name).mkdir(exist_ok=True)
    if not (cache / 'DerivedDataCache').exists():
        seed_derived_data(cache, manifest['task'])
    copy_cache_seed(previous, cache, os.environ.get('RDLIVE_SEED_NV_SHADERCACHE', '1') == '1')
    spec = importlib.util.spec_from_file_location('session_factory', template / 'session.py')
    factory = importlib.util.module_from_spec(spec)
    factory_source=(template/'session.py').read_text()
    original_copy='    shutil.copytree(template, target, symlinks=True, ignore=ignore)'
    efficient_copy='''    def copy_runtime(source, destination):
        relative=Path(source).relative_to(template)
        if relative.parts[0]=='.python' or relative.parts[:2]==('.venv','lib'):
            try:return os.link(source,destination)
            except OSError:pass
        return shutil.copy2(source,destination)
    shutil.copytree(template, target, symlinks=True, ignore=ignore, copy_function=copy_runtime)'''
    assert factory_source.count(original_copy)==1
    exec(compile(factory_source.replace(original_copy,efficient_copy),str(template/'session.py'),'exec'),factory.__dict__)
    budget = official_action_budget(ROOT, manifest['task'])
    if not budget:
        raise ValueError('Missing official task budget')
    prompt = Path(manifest['evaluation_prompt']).read_text() if manifest.get('evaluation_prompt') else (HARNESS / 'prompts_v3' / (manifest['task'] + '.txt')).read_text()
    import re
    if int(re.search(r'Budget:\s*(\d+) action steps', prompt)[1]) != budget:
        raise ValueError('Prompt/official budget mismatch')
    manifest.update(budget=budget, assets=str(assets), task_source_sha256=digest(ROOT / 'task/RoboDojo/tasks' / (manifest['task']+'.py')))
    def prepare_slot(slot, row):
        check_case(row)
        if row['source'] not in ('official_layout', 'demo_recon', 'objset'):
            raise ValueError(f"Unknown case source {row['source']}")
        name = manifest['id'] + f'-s{slot:02d}'
        if manifest.get('asset_group'):
            name += f'-seed{row["official_seed"]}-{row["model_role"]}-' + ('hint' if row['hint_enabled'] else 'nohint')
        agent_dir = CAMPAIGN / 'agents' / name
        agent_dir.mkdir(parents=True, exist_ok=True)
        workspace = Path(row['reuse_workspace']) if row.get('reuse_workspace') else (local/'workspaces' if ready else Path(os.environ.get('ROBOHARNESS_WORKSPACE_ROOT', Path.home() / '.cache/roboharness/rd_workspaces'))) / name / 'ARX_X5'
        if row.get('reuse_workspace') and any((workspace/'tool_call_history').glob('*/result.json')):
            raise ValueError('Cannot reuse a workspace that has agent history')
        if not workspace.exists():
            workspace.parent.mkdir(parents=True, exist_ok=True)
            factory.create(workspace, name, manifest['task'])
        if manifest.get('action_lease_policy') == 'request_lease_v1':
            if any((workspace/'tool_call_history').glob('*/result.json')):
                raise ValueError('Cannot update code in a workspace that has already acted')
            # The cached interpreter stays shared, while new episode code is a
            # private snapshot. Never mutate a running workspace or its inodes.
            shutil.rmtree(workspace/'tools')
            shutil.rmtree(workspace/'skills')
            shutil.copytree(TEMPLATE/'tools', workspace/'tools', dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
            shutil.copytree(TEMPLATE/'skills', workspace/'skills', dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
            for filename in ('README.md', 'AGENTS.md'):
                shutil.copy2(TEMPLATE/filename, workspace/filename)
            if fingerprint(workspace) != manifest['tool_code_sha256']:
                raise ValueError('Source changed during preparation; refuse a mixed tool revision')
        config = read(workspace / '.session.json')
        if row.get('reuse_workspace'):
            config.update(session_id=name,created_at=now())
        if config['session_id'] != name:
            raise ValueError('Workspace identity mismatch')
        config['action_budget'] = budget
        if leased:
            config.update(shell_timeout_policy=manifest['shell_timeout_policy'],
                          bash_default_timeout_seconds=manifest['bash_default_timeout_seconds'])
        write(workspace / '.session.json', config)
        (agent_dir / 'prompt.txt').write_text(prompt)
        row.update(slot=slot, run_id=name, agent_dir=str(agent_dir), workspace=str(workspace))
        # Evaluator metadata is outside the only run directory visible to this agent.
        print('prepared', name, flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(prepare_slot,slot,row) for slot,row in enumerate(manifest['cases'])]
        for future in as_completed(futures):
            future.result()
            write(batch / 'manifest.json', manifest)
    write(batch / 'prepared.json', {'at': now(), 'slots': len(manifest['cases'])})
    return manifest

def prepare_refill(batch, slot, attempt, row):
    """Workspace, agent dir and identity for attempt `attempt` (>= 1) of `slot`: a hot refill starts a new episode
    with a fresh agent in the same simulator slot (same port), exactly like prepare_slot above."""
    manifest = read(batch / 'manifest.json')
    check_case(row)
    if row['source'] != 'objset':
        raise ValueError(f"Hot refill only for object-set cases, got {row['source']}")
    local = LOCAL
    ready = (local / 'template-ready.json').exists()
    template = local / 'template' if ready else TEMPLATE
    spec = importlib.util.spec_from_file_location('session_factory', template / 'session.py')
    factory = importlib.util.module_from_spec(spec)
    factory_source=(template/'session.py').read_text()
    original_copy='    shutil.copytree(template, target, symlinks=True, ignore=ignore)'
    efficient_copy='''    def copy_runtime(source, destination):
        relative=Path(source).relative_to(template)
        if relative.parts[0]=='.python' or relative.parts[:2]==('.venv','lib'):
            try:return os.link(source,destination)
            except OSError:pass
        return shutil.copy2(source,destination)
    shutil.copytree(template, target, symlinks=True, ignore=ignore, copy_function=copy_runtime)'''
    assert factory_source.count(original_copy)==1
    exec(compile(factory_source.replace(original_copy,efficient_copy),str(template/'session.py'),'exec'),factory.__dict__)
    prompt = (HARNESS / 'prompts_v3' / (manifest['task'] + '.txt')).read_text()
    name = manifest['id'] + f'-s{slot:02d}-r{attempt}'
    agent_dir = CAMPAIGN / 'agents' / name
    agent_dir.mkdir(parents=True, exist_ok=True)
    workspace = (local / 'workspaces' if ready else Path(os.environ.get('ROBOHARNESS_WORKSPACE_ROOT', Path.home() / '.cache/roboharness/rd_workspaces'))) / name / 'ARX_X5'
    if not workspace.exists():
        workspace.parent.mkdir(parents=True, exist_ok=True)
        factory.create(workspace, name, manifest['task'])
        if ready and (template / '.venv').is_dir():
            subprocess.run(['hardlink', '-c', '-m', '-q', str(template / '.venv'), str(workspace / '.venv')], check=True)
    config = read(workspace / '.session.json')
    if config['session_id'] != name:
        raise ValueError('Workspace identity mismatch')
    config['action_budget'] = manifest['budget']
    write(workspace / '.session.json', config)
    (agent_dir / 'prompt.txt').write_text(prompt)
    row.update(slot=slot, run_id=name, agent_dir=str(agent_dir), workspace=str(workspace), attempt=attempt,
               result_file=f'slot-{slot}-r{attempt}.json')
    return row

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('batch', type=Path)
    prepare(p.parse_args().batch)
