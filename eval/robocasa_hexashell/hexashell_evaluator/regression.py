"""Sealed, user-requested regression cohorts; original outcomes stay immutable.

This is evaluator scheduling and provenance only. Neither baseline outcomes nor
selection labels are included in the model workspace or task prompt.
"""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def selected_cases(baseline, native):
    """Select every exact officially scored native-success/new-failure pair."""
    old = {c['case_id']: c for c in native['cases']}
    if len(old) != len(native['cases']):
        raise ValueError('Duplicate native case')
    selected, seen = [], set()
    for case in baseline['cases']:
        pair = (case['task'], case['seed'])
        if pair in seen:
            raise ValueError('Duplicate baseline task/seed')
        seen.add(pair)
        ref = old.get(case.get('source_case_id', case['case_id']))
        if ref is None or (ref['task'], ref['seed']) != pair:
            raise ValueError('Missing exact native task/seed')
        if case['phase'] != 'completed' or ref['phase'] != 'completed':
            continue
        a, b = ref.get('score'), case.get('official_score')
        ra, rb = ref.get('result') or {}, case.get('result') or {}
        if (type(a) not in (int, float) or type(b) not in (int, float)
                or a not in (0, 1) or b not in (0, 1)
                or ra.get('score') != a or rb.get('official_score') != b
                or rb.get('scored') is not True):
            raise ValueError('Unverified official baseline result')
        if a > b:
            selected.append(case)
    return selected


def validate_manifest(manifest):
    if (manifest.get('cohort_kind') != 'regression'
            or manifest.get('campaign_purpose') != 'qualification'
            or manifest.get('qualification') is not True
            or manifest.get('training_eligible') is not False):
        raise ValueError('Regression is held-out qualification, never generation')
    evidence = manifest['regression_selection']
    states = {}
    for key in ('baseline', 'native'):
        item = evidence[key]
        if digest(item['path']) != item['sha256']:
            raise ValueError('Regression selection snapshot changed')
        states[key] = json.loads(Path(item['path']).read_text())
    expected = {c['case_id']: c for c in selected_cases(states['baseline'], states['native'])}
    cases = manifest['cases']
    if (not cases or manifest['total'] != len(cases)
            or len({c['case_id'] for c in cases}) != len(cases)
            or len({c['baseline_case_id'] for c in cases}) != len(cases)
            or {c['baseline_case_id'] for c in cases} != set(expected)):
        raise ValueError('Regression must contain every selected pair exactly once')
    fields = ('task', 'seed', 'seed_set', 'split', 'task_set', 'horizon',
              'source_case_id', 'skill_file', 'skill_sha256')
    for case in cases:
        before = expected[case['baseline_case_id']]
        if (type(case['seed']) is not int or not 20 <= case['seed'] <= 24
                or case['seed_set'] != 'test'
                or any(case.get(k) != before.get(k) for k in fields)
                or case['case_id'] == case['baseline_case_id']
                or case.get('baseline_run_dir') != before.get('run_dir')):
            raise ValueError('Regression changed an official case or reused its identity')
    return manifest


def validate_admission(task, seed, case_id, manifest):
    validate_manifest(manifest)
    if not any(c['case_id'] == case_id and (c['task'], c['seed']) == (task, seed)
               for c in manifest['cases']):
        raise ValueError('Admission is outside the sealed regression cohort')


def priority_hold(root, manifest, rows, pending=()):
    """Defer only new generation admissions until regression slots are assigned.

    Running workers, model requests, reservations and other operator pauses are
    untouched. The same queue service releases its own hold when all admissions
    are resolved, so no additional timer or coordinator is needed.
    """
    target = manifest.get('deferred_generation_root')
    if target is None:
        return None
    if Path(target).is_symlink():
        raise ValueError('Priority target must not be a symlink')
    root, target = Path(root).resolve(), Path(target).resolve()
    if root.parent != target.parent or root == target:
        raise ValueError('Priority target is outside this campaign')
    gm = json.loads((target / 'manifest.json').read_text())
    if gm.get('campaign_purpose') != 'generation' or gm.get('training_eligible') is not True:
        raise ValueError('Only independent generation admissions can be deferred')
    token = {'owner': 'regression-admission-priority', 'root': str(root),
             'manifest_sha256': digest(root / 'manifest.json')}
    needed = bool(pending) or any(c['phase'] in
        ('queued', 'dispatch_intent', 'dispatch_unknown', 'host_unknown', 'record_invalid') for c in rows)
    pause = target / 'pause-admission.json'
    with (target / 'regression-priority.lock').open('a') as fence:
        fcntl.flock(fence, fcntl.LOCK_EX)
        try:
            current = json.loads(pause.read_text())
        except FileNotFoundError:
            current = None
        ours = current is not None and all(current.get(k) == v for k, v in token.items())
        if needed and current is None:
            try:
                fd = os.open(pause, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            except FileExistsError:
                return 'existing_operator_pause_preserved'
            with os.fdopen(fd, 'w') as stream:
                json.dump({**token, 'created_unix': time.time(),
                           'reason': 'User-authorized regression admissions have priority'}, stream)
                stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
            return 'generation_admissions_deferred'
        if not needed and ours:
            before = pause.read_bytes()
            if json.loads(before) != current:
                raise RuntimeError('Priority pause changed during release')
            pause.unlink()
            return 'generation_admissions_resumed'
        return 'priority_hold_active' if ours else 'existing_operator_pause_preserved' if current else 'no_hold'
