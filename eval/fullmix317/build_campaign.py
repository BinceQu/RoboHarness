#!/usr/bin/env python3
"""Materialize a self-contained RoboDojo FullMix317 Agent-dev campaign directory.

The repository holds the campaign code (`campaign/`), the Pi runtime
(`runtime/`), the simulator bridge (`simulator_bridge/`), the frozen case list
(`data/finaltest_cases.json`), the prompt release (`prompt/ARX_X5_Agent-dev`)
and the workspace template (`harness/ARX_X5_Agent-dev`). This script copies
them into a state directory (default `runs/fullmix317-<label>-<stamp>`) that
per-host workers write into, and writes the plan, assignments, model binding,
summary policy, and release files.

Deployment facts (RoboDojo checkout or prebuilt simulator dir, evaluator Python,
router URLs, model binding) are supplied via `--profile` (see
`profile.example.json`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SELECTION = 'official_seed012_instance0_harness_v2'
PREFIX = 'rdhint-fm317repro'
SKIP_WORKSPACE = {'dependencies', 'prompts', '__pycache__', '.venv', '.python', 'perception', 'tool_call_history'}

sys.path.insert(0, str(HERE))
from prepare_simulator import materialize_simulator  # noqa: E402


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tree_fingerprint(root: Path):
    paths = [root / 'README.md', root / 'AGENTS.md']
    for name in ('tools', 'skills'):
        paths += [p for p in (root / name).rglob('*')
                  if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc']
    files = {str(p.relative_to(root)): sha(p) for p in sorted(paths)}
    return files, hashlib.sha256((json.dumps(files, sort_keys=True) + '\n').encode()).hexdigest()


def copy_workspace(src: Path, dst: Path, venv_from: Path | None):
    dst.mkdir(parents=True)
    for item in src.iterdir():
        if item.name in SKIP_WORKSPACE:
            continue
        target = dst / item.name
        if item.is_dir():
            shutil.copytree(item, target, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        else:
            shutil.copy2(item, target)
    for name in ('perception', 'tool_call_history'):
        (dst / name).mkdir(exist_ok=True)
    if venv_from is not None:
        for name in ('.venv', '.python'):
            if (venv_from / name).exists():
                (dst / name).symlink_to((venv_from / name).resolve())


def default_profile() -> Path:
    for name in ('profile.local.json', 'profile.lab.json', 'profile.example.json'):
        cand = HERE / name
        if cand.is_file():
            return cand
    return HERE / 'profile.example.json'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--profile', type=Path, default=default_profile())
    ap.add_argument('--out', type=Path)
    ap.add_argument('--tasks', nargs='+', required=True, help='task names, or "all"')
    ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    ap.add_argument('--assign', nargs='+', required=True,
                    help='HOST=N pairs; jobs are dealt round-robin by case order, e.g. local=15')
    ap.add_argument('--label', default='repro')
    args = ap.parse_args()

    profile = json.loads(args.profile.read_text())
    stamp = time.strftime('%Y%m%d-%H%M%S')
    out = (args.out or REPO / 'runs' / f'fullmix317-{args.label}-{stamp}').resolve()
    if out.exists():
        raise SystemExit(f'refusing to reuse {out}')
    out.mkdir(parents=True)

    # Copy campaign scripts & Pi runtime so the campaign is immutable once started.
    for path in (HERE / 'campaign').iterdir():
        if path.is_file():
            shutil.copy2(path, out / path.name)
    runtime = out / 'roboharness_v2_runtime'
    runtime.mkdir()
    for name in ('harness', 'pi_agent'):
        shutil.copytree(HERE / 'runtime' / name, runtime / name, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))

    venv_src_raw = profile.get('tool_interpreter_workspace')
    venv_src = Path(venv_src_raw) if venv_src_raw else (REPO / 'harness/ARX_X5_Agent-dev')
    template = runtime / 'ARX_X5_V2'
    copy_workspace(REPO / 'harness/ARX_X5_Agent-dev', template, venv_src)

    # Simulator: use prebuilt simulator dir if supplied, else build overlay from RoboDojo checkout.
    if profile.get('simulator'):
        sim_path = Path(profile['simulator']).resolve()
        (out / 'simulator').symlink_to(sim_path)
    elif profile.get('robodojo'):
        sim_path = materialize_simulator(Path(profile['robodojo']), out / 'simulator')
    else:
        default_rd = REPO / '3rd_party/RoboDojo'
        if not (default_rd / 'env').is_dir():
            raise SystemExit('profile must specify "robodojo" (checkout path) or "simulator" (prebuilt overlay)')
        sim_path = materialize_simulator(default_rd, out / 'simulator')

    layouts_raw = profile.get('layouts')
    if layouts_raw:
        layouts_dir = Path(layouts_raw).resolve()
    elif profile.get('robodojo'):
        layouts_dir = Path(profile['robodojo']).resolve() / 'Assets/Eval_Layout/RoboDojo/arx_x5'
    else:
        layouts_dir = sim_path / 'Assets/Eval_Layout/RoboDojo/arx_x5'

    # Prompts: only the repository release, verified against its manifest.
    manifest = json.loads((REPO / 'prompt/ARX_X5_Agent-dev/manifest.json').read_text())
    expected = {t['task']: t['sha256'] for t in manifest['tasks']}
    prompts = out / 'prompts'
    prompts.mkdir()
    # Compatibility link for any legacy prepare.py reading HARNESS/prompts_v3.
    (runtime / 'harness' / 'prompts_v3').symlink_to(Path('../../prompts'))

    cases = json.loads((HERE / 'data/finaltest_cases.json').read_text())
    roster = {c['task'] for c in cases}
    tasks = sorted(roster) if args.tasks == ['all'] else args.tasks
    unknown = [t for t in tasks if t not in roster]
    if unknown:
        raise SystemExit(f'unknown tasks: {unknown}')
    for task in tasks:
        src = REPO / 'prompt/ARX_X5_Agent-dev' / f'{task}.txt'
        if sha(src) != expected[task]:
            raise SystemExit(f'prompt {task} does not match prompt/ARX_X5_Agent-dev/manifest.json')
        shutil.copy2(src, prompts / src.name)

    files, digest = tree_fingerprint(template)
    header = json.loads((HERE / 'data/plan_header.json').read_text())
    plan = dict(header['header'])
    jobs = []
    for case in cases:
        if case['task'] not in tasks or case['seed'] not in args.seeds:
            continue
        job = json.loads(json.dumps(case))
        job['id'] = f"{PREFIX}-t{case['rank']:02d}-{case['task']}-s{case['seed']}-l{case['instance']}"
        row = job['row']
        row['test_id'] = f"s{case['seed']}:l0:fm317repro:nohint"
        row['selection_policy'] = SELECTION
        row['eligible_for_sft'] = False
        rel_layout = Path(row['layout_path'])
        abs_layout = rel_layout if rel_layout.is_absolute() else (layouts_dir / rel_layout)
        row['layout_path'] = str(abs_layout)
        if sha(abs_layout) != row['layout_sha256']:
            raise SystemExit(f'layout hash mismatch: {abs_layout}')
        job['prompt_file'] = str(prompts / f"{case['task']}.txt")
        job['prompt_sha256'] = sha(Path(job['prompt_file']))
        job['kit_root_base'] = str(out / 'private-kit')
        job['host'] = None
        jobs.append(job)

    hosts = {}
    for pair in args.assign:
        host, count = pair.split('=')
        hosts[host] = int(count)
    if sum(hosts.values()) != len(jobs):
        raise SystemExit(f'--assign totals {sum(hosts.values())} but plan has {len(jobs)} jobs')

    spread = {h: [] for h in hosts}
    names = list(hosts)
    left = dict(hosts)
    i = 0
    for job in jobs:
        while left[names[i % len(names)]] == 0:
            i += 1
        host = names[i % len(names)]
        left[host] -= 1
        i += 1
        job['host'] = host
        spread[host].append(job['id'])

    ids = [t['task'] for t in header['tasks'] if t['task'] in tasks]
    binding = dict(profile['model_binding'], ready=True)
    binding['urls'] = profile['router_urls']

    plan.update(
        id=out.name,
        name=f'robodojo-fullmix317-repro-{args.label}',
        created_at=time.time(),
        jobs=jobs,
        total=len(jobs),
        tasks=[dict(t, rank=n + 1) for n, t in enumerate(t for t in header['tasks'] if t['task'] in ids)],
        harness=str(runtime / 'harness'),
        harness_commit=f'repo-workspace:{digest}',
        simulator=str(out / 'simulator'),
        layouts=str(layouts_dir),
        evaluator_python=profile.get('evaluator_python'),
        ov_ext_folder=profile.get('ov_ext_folder'),
        cache_seed_root=profile.get('cache_seed_root'),
        local_template_dir=profile.get('local_template_dir'),
        sandbox_hide_paths=profile.get('sandbox_hide_paths', []),
        sandbox_ro_paths=profile.get('sandbox_ro_paths', []),
        cpu_camera_copy_hosts=profile.get('cpu_camera_copy_hosts', []),
        pi_root=profile.get('pi_root'),
        node_bin=profile.get('node_bin'),
        model=binding['model'],
        model_binding=binding,
        workspace_snapshot={'template': str(template), 'files': files, 'fingerprint': digest},
        selection={'seeds': args.seeds, 'instance': 0, 'total': len(jobs)},
        selection_policy=SELECTION,
        slug=out.name,
        baseline='repo:eval/fullmix317',
        hosts={
            h: {
                'loading_limit': profile.get('loading_limit', {}).get(h, 4),
                'gpus': profile['gpus'][h],
            }
            for h in hosts
        },
    )
    plan['finish_policy']['allowed_reasons'] = ['full_score', 'max_ticks']
    plan['finish_policy']['id'] = 'full_score_or_max_ticks'
    plan['summary_policy'] = {'model': binding.get('summary_model'), 'fallback': None}
    plan['groups']['clean_sft']['label'] = 'Agent Dev Pi 路 256K (repository reproduction)'
    plan['groups']['clean_sft']['instance'] = 0
    plan['groups']['clean_sft']['total'] = len(jobs)
    (out / 'PLAN.json').write_text(json.dumps(plan, indent=2) + '\n')

    (out / 'assignments').mkdir()
    for host, ids_ in spread.items():
        (out / 'assignments' / f'{host}.json').write_text(json.dumps({'host': host, 'jobs': ids_}, indent=2) + '\n')

    (out / 'MODEL_BINDING.json').write_text(json.dumps(binding, indent=2) + '\n')
    (out / 'RELEASE.json').write_text(json.dumps({
        'id': out.name,
        'start_at': time.time(),
        'state': 'committed',
        'fingerprint': binding['fingerprint'],
        'release_policy': 'isolated_harness_v2_after_model_binding',
    }, indent=2) + '\n')
    (out / 'CAMPAIGN_READY.json').write_text(json.dumps({
        'at': time.time(),
        'model_index_sha256': binding['fingerprint'],
        'campaign_id': out.name,
    }, indent=2) + '\n')

    summary_origin = binding.get('summary_origin')
    summary_model = binding.get('summary_model')
    if summary_origin and summary_model:
        endpoints = (
            dict(summary_origin)
            if isinstance(summary_origin, dict)
            else {h: summary_origin for h in hosts}
        )
        policy = {
            'id': 'robodojo_summary_flashnext_only_v1',
            'model': summary_model,
            'fallback': 'none',
            'endpoints': endpoints,
            'scope': [out.name],
            'allowed_response_models': [summary_model],
        }
        (out / 'SUMMARY_POLICY.json').write_text(json.dumps(policy, indent=2) + '\n')

    for host in hosts:
        (out / 'campaigns' / host).mkdir(parents=True)
    print(json.dumps({
        'campaign': str(out),
        'jobs': len(jobs),
        'hosts': {h: len(v) for h, v in spread.items()},
        'tool_snapshot': digest,
        'simulator': str(sim_path),
    }, indent=2))


if __name__ == '__main__':
    main()
