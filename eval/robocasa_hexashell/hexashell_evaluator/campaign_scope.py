"""Evaluator-only separation of held-out qualification and learn-layout data.

Purpose never reaches the agent's task prompt or changes physical control.
Generation is an independent, sealed ledger, not a retry of a test case.
"""

QUALIFICATION = 'qualification'
GENERATION = 'generation'
PURPOSES = (QUALIFICATION, GENERATION)


def protocol():
    import importlib.util
    from pathlib import Path
    from .provenance import resolve_template
    path = resolve_template() / 'hexashell/benches/robocasa/protocol.py'
    spec = importlib.util.spec_from_file_location('generation_layout_protocol', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate_contract(spec, contract):
    scope = spec_metadata(spec)
    if scope['campaign_purpose'] == GENERATION:
        facts = contract['facts']
        # Upstream P.kitchen selects layout and style independently after task
        # exclusions, within the same seed set. A legal learn fallback such as
        # (56, 28) need not occur as an original PRETRAIN50 pair. Fence both
        # axes: rejecting/accepting by the seed label alone could leak layouts.
        learn = protocol().PRETRAIN50[:10]
        kitchen = facts.get('kitchen', ())
        valid_kitchen = (isinstance(kitchen, (list, tuple)) and len(kitchen) == 2
            and all(type(v) is int for v in kitchen)
            and kitchen[0] in {k[0] for k in learn}
            and kitchen[1] in {k[1] for k in learn}
            and all(facts.get(k, kitchen[i]) == kitchen[i]
                    for i, k in enumerate(('layout_id', 'style_id'))))
        if (facts.get('seed_set') != 'learn'
                or not valid_kitchen
                or any(facts.get(k) != spec.get(k) for k in ('task', 'seed', 'split'))):
            raise ValueError('Generation backend did not build its sealed learn layout')
    return scope


def metadata(purpose, seed, split):
    if purpose not in PURPOSES:
        raise ValueError('Unknown campaign purpose')
    if purpose == GENERATION:
        # The pinned native reset uses the FULL seed for object/RNG sampling,
        # and seed %50 only for kitchen selection. Fresh learn-kitchen
        # randomizations must retain both the full seed and the real kitchen.
        if (type(seed) is not int or not 0 <= seed < 2**32
                or seed %50 not in range(10) or split != 'pretrain50'):
            raise ValueError('Generation requires a nonnegative learn-kitchen RNG seed')
    return {'campaign_purpose': purpose, 'qualification': purpose == QUALIFICATION,
            'training_eligible': purpose == GENERATION}


def spec_metadata(spec):
    result = metadata(spec.get('campaign_purpose', QUALIFICATION), spec.get('seed'), spec.get('split'))
    if any(spec.get(k) is not result[k] for k in ('qualification', 'training_eligible')):
        raise ValueError('Conflicting qualification/training scope')
    return result


def validate_generation_manifest(manifest):
    if manifest.get('campaign_purpose') != GENERATION:
        raise ValueError('Not an independent generation manifest')
    if manifest.get('training_eligible') is not True or manifest.get('qualification') is not False:
        raise ValueError('Wrong generation eligibility')
    cases = manifest['cases']
    pairs = set()
    upstream = protocol()
    for case in cases:
        metadata(GENERATION, case['seed'], case.get('split', 'pretrain50'))
        if case['task'] not in upstream.HORIZON or case['horizon'] != upstream.HORIZON[case['task']]:
            raise ValueError('Unknown task or changed official physical horizon')
        pair = (case['task'], case['seed'])
        if (pair in pairs or case.get('campaign_purpose') != GENERATION
                or case.get('seed_set') != 'learn'):
            raise ValueError('Duplicate or unbound generation case')
        pairs.add(pair)
    if (not cases or len({c['case_id'] for c in cases}) != len(cases)
            or manifest['total'] != len(cases)):
        raise ValueError('Generation ledger count/identity mismatch')
    return manifest


def generation_terminal(cases):
    """Never retry a zero or unscored generation item automatically."""
    return bool(cases) and all(c['phase'] in ('completed', 'infrastructure_error') for c in cases)


def validate_admission(purpose, task, seed, case_id, manifest):
    if purpose != manifest.get('campaign_purpose', QUALIFICATION):
        raise ValueError('Admission purpose differs from the sealed campaign')
    if manifest.get('cohort_kind') == 'regression':
        from .regression import validate_admission as validate_regression
        validate_regression(task, seed, case_id, manifest)
    if purpose == GENERATION:
        validate_generation_manifest(manifest)
        if not any(c['case_id'] == case_id and (c['task'], c['seed']) == (task, seed)
                   for c in manifest['cases']):
            raise ValueError('Generation task/seed/case is outside its independent ledger')


def qualification_wait(state, now):
    """Give pending official admissions first claim; unknown state blocks."""
    if not isinstance(state, dict):
        return 'Official evaluation state is absent or stale'
    if (state.get('total') == state.get('completed') == 250
            and state.get('phases') == {'completed': 250} and not state.get('pending_admissions')):
        return None
    if not 0 <= now - state.get('updated_unix', 0) <= 90:
        return 'Official evaluation state is absent or stale'
    phases = state.get('phases', {})
    if (state.get('pending_admissions') or any(phases.get(k, 0) for k in
            ('queued', 'dispatch_intent', 'dispatch_unknown'))):
        return 'Official evaluation admissions have priority'
    return None
