#!/usr/bin/env python3
"""Run RoboCasa HexaShell FullMix5 Matched-OOD 256K evaluation cases in parallel."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import time

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CASES_FILE = HERE / 'data/ood_cases_100.json'


def default_profile() -> Path:
    for name in ('profile.local.json', 'profile.lab.json', 'profile.example.json'):
        cand = HERE / name
        if cand.is_file():
            return cand
    return HERE / 'profile.example.json'


def select_cases(all_cases, tasks, case_ids, limit):
    selected = list(all_cases)
    if case_ids:
        wanted = set(case_ids)
        selected = [c for c in selected if c['case_id'] in wanted]
    if tasks and tasks != ['all']:
        wanted = set(tasks)
        selected = [c for c in selected if c['task'] in wanted]
    if limit is not None:
        selected = selected[:limit]
    return selected


def run_one(case, gpu, out_dir: Path, profile: dict):
    case_id = case['case_id']
    case_file = out_dir / 'cases' / f'{case_id}.json'
    case_file.parent.mkdir(parents=True, exist_ok=True)
    case_file.write_text(json.dumps(case, indent=2) + '\n')

    run_dir = out_dir / 'episodes' / case_id
    if (run_dir / 'result.json').is_file():
        return case_id, json.loads((run_dir / 'result.json').read_text())

    env = {
        **os.environ,
        'MUJOCO_GL': 'egl',
        'MUJOCO_EGL_DEVICE_ID': str(gpu),
        'HEXA_EGL_DEVICE': str(gpu),
        'PYTHONDONTWRITEBYTECODE': '1',
    }
    if profile.get('robocasa_assets_dir'):
        env['HEXA_ROBOCASA_ASSETS'] = str(profile['robocasa_assets_dir'])
    if profile.get('wheelhouse'):
        env['HEXA_WHEELHOUSE'] = str(profile['wheelhouse'])
    if profile.get('pi_root'):
        env['ROBOT_PI_ROOT'] = str(profile['pi_root'])
    if profile.get('node_bin'):
        env['ROBOT_PI_NODE_BIN'] = str(profile['node_bin'])
    if profile.get('summary_allowed_models'):
        env['HEXA_SUMMARY_ALLOWED_MODELS'] = ','.join(profile['summary_allowed_models'])

    cmd = [
        str(profile['simulator_python']),
        '-u', '-m', 'hexashell_evaluator.episode',
        *(['--native-source', str(profile['native_source'])] if profile.get('native_source') else []),
        '--run-dir', str(run_dir),
        '--task', case['task'],
        '--seed', str(case['rng_seed']),
        '--split', case['split'],
        '--ood-case', str(case_file),
        '--model-url', str(profile['model_url']),
        '--model', str(profile['model']),
        '--sam3-url', str(profile.get('sam3_url', 'http://127.0.0.1:18300')),
        '--wall-seconds', str(profile.get('wall_seconds', 0)),
        '--max-summaries', str(profile.get('max_summaries', 5)),
        '--context-window', str(profile.get('context_window', 262144)),
        '--max-tokens', str(profile.get('max_tokens', 8192)),
        '--reserve-tokens', str(profile.get('reserve_tokens', 16384)),
        '--keep-recent-tokens', str(profile.get('keep_recent_tokens', 16000)),
        '--tool-python', str(profile.get('tool_python', profile['simulator_python'])),
    ]
    if profile.get('tool_venv'):
        cmd += ['--tool-venv', str(profile['tool_venv'])]
    if profile.get('summary_url') and profile.get('summary_model'):
        cmd += ['--summary-url', str(profile['summary_url']), '--summary-model', str(profile['summary_model'])]

    log_dir = out_dir / 'logs'
    log_dir.mkdir(parents=True, exist_ok=True)
    with (log_dir / f'{case_id}.log').open('w') as log:
        proc = subprocess.run(cmd, cwd=HERE, env=env, stdout=log, stderr=subprocess.STDOUT)

    res_path = run_dir / 'result.json'
    if res_path.is_file():
        return case_id, json.loads(res_path.read_text())
    return case_id, {'scored': False, 'official_score': None, 'reason': f'exit_{proc.returncode}'}


def write_summary(out_dir: Path, cases: list[dict], results: dict[str, dict]):
    scored = [r for r in results.values() if r.get('scored') is True and r.get('official_score') is not None]
    mean = sum(float(r['official_score']) for r in scored) / len(scored) if scored else None
    summary = {
        'updated_at': time.time(),
        'total': len(cases),
        'completed': len(results),
        'scored': len(scored),
        'successes': sum(1 for r in scored if r.get('success') is True),
        'mean_score': round(mean, 6) if mean is not None else None,
        'cases': {c['case_id']: results.get(c['case_id']) for c in cases},
    }
    tmp = out_dir / '.summary.json.tmp'
    tmp.write_text(json.dumps(summary, indent=2) + '\n')
    tmp.replace(out_dir / 'summary.json')
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--profile', type=Path, default=default_profile())
    ap.add_argument('--robocasa-assets', type=Path, help='Override HEXA_ROBOCASA_ASSETS directory')
    ap.add_argument('--out', type=Path)
    ap.add_argument('--label', default='ood256k')
    ap.add_argument('--tasks', nargs='+', default=['all'])
    ap.add_argument('--case-ids', nargs='+')
    ap.add_argument('--limit', type=int)
    ap.add_argument('--gpus', nargs='+', type=int)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()

    data = json.loads(CASES_FILE.read_text())
    cases = select_cases(data['cases'], args.tasks, args.case_ids, args.limit)
    if not cases:
        raise SystemExit('No matching cases selected')

    if args.dry_run:
        print(json.dumps({
            'campaign': data['campaign'],
            'selected_cases': len(cases),
            'tasks': sorted({c['task'] for c in cases}),
            'case_ids': [c['case_id'] for c in cases],
            'workspace': str(REPO / 'harness/Panda_HexaShell_port'),
            'prompt_manifest': str(REPO / 'prompt/Panda_HexaShell_port/manifest.json'),
        }, indent=2))
        return

    profile = json.loads(args.profile.read_text())
    if args.robocasa_assets:
        profile['robocasa_assets_dir'] = str(args.robocasa_assets.resolve())
    gpus = args.gpus or profile.get('gpus') or [0]
    stamp = time.strftime('%Y%m%d-%H%M%S')
    out_dir = (args.out or REPO / 'runs' / f'robocasa-hexashell-{args.label}-{stamp}').resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'selected_cases.json').write_text(json.dumps(cases, indent=2) + '\n')

    results = {}
    write_summary(out_dir, cases, results)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {}
        for idx, case in enumerate(cases):
            gpu = gpus[idx % len(gpus)]
            futs[pool.submit(run_one, case, gpu, out_dir, profile)] = case
        for fut in as_completed(futs):
            cid, res = fut.result()
            results[cid] = res
            s = write_summary(out_dir, cases, results)
            print(f"[{s['completed']}/{s['total']}] {cid}: score={res.get('official_score')} reason={res.get('reason')} step={res.get('step')}/{res.get('horizon')}", flush=True)

    final = write_summary(out_dir, cases, results)
    print(json.dumps({'out_dir': str(out_dir), 'scored': final['scored'], 'successes': final['successes'], 'mean_score': final['mean_score']}, indent=2))


if __name__ == '__main__':
    main()
