"""Preserve an already terminal official score after wrapper interruption.

Evaluator-only. No stepping, model requests, action replay, or score inference.
A score without complete session/termination/command evidence is rejected.
"""
import hashlib
import json
import math
from pathlib import Path

from .campaign_scope import validate_contract


class ScoreEvidenceError(ValueError):
    pass


def _require(condition, reason):
    if not condition:
        raise ScoreEvidenceError(reason)


def terminal_result(root, *, error, wall_seconds):
    """Validate and materialize a result from immutable evaluator evidence.

    Call only when the episode wrapper would otherwise report an infrastructure
    error. Unknown or partial execution stays unscored. Genuine official zeroes
    are preserved by exactly the same checks as successes.
    """
    root = Path(root).resolve()
    evidence = {}

    def read(relative):
        path = root / relative
        _require(not path.is_symlink(), 'Symlinked terminal evidence: ' + relative)
        raw = path.read_bytes()
        evidence[relative] = hashlib.sha256(raw).hexdigest()
        value = json.loads(raw)
        _require(isinstance(value, dict), 'Terminal evidence must be an object: ' + relative)
        return value

    score = read('private/score.json')
    spec = read('spec.json')
    contract = read('private/contract.json')
    _require(all(r.get("recovered") is True for r in contract.get("render_recoveries", [])),
             "RGB-D recovery exhausted in this episode")
    ready = read('private/ready.json')
    manifest = read('agent/agent_manifest.json')
    _require(spec.get('profile') == 'joint_actuator', 'Wrong result profile')
    try:
        scope = validate_contract(spec, contract)
    except ValueError as error:
        raise ScoreEvidenceError(str(error)) from error
    _require(spec.get('run_dir') == str(root), 'Wrong run path')
    _require(contract.get('profile') == ready.get('profile') == manifest.get('profile')
             == 'robocasa_joint_actuator' and contract.get('joint_command_only') is True,
             'Wrong backend/session profile')
    sid = score.get('session_id')
    _require(isinstance(sid, str) and bool(sid) and
             sid == contract.get('session_id') == ready.get('session_id') == manifest.get('session_id'),
             'Session identity mismatch')
    _require(ready.get('workspace') == str(root / 'workspace'), 'Wrong backend workspace')
    facts = contract['facts']
    _require(isinstance(facts, dict), 'Invalid contract facts')
    _require(all(facts.get(k) == spec.get(k) for k in ('task', 'seed', 'split')),
             'Task/seed/split mismatch')
    horizon, step, value = score.get('horizon'), score.get('step'), score.get('official_score')
    _require(type(horizon) is int and horizon > 0 and horizon == facts.get('horizon'),
             'Horizon mismatch')
    _require(type(step) is int and 0 <= step <= horizon, 'Invalid official step')
    _require(score.get('scored') is True and type(value) in (int, float)
             and value in (0.0, 1.0) and type(score.get('success')) is bool
             and score['success'] == bool(value), 'Not an official binary score')
    _require(contract.get('substeps_per_control') == 25 and contract.get('physics_step_s') == .002,
             'Unqualified control period')
    pending = root / 'workspace/.runtime/pending.json'
    _require(not pending.exists() and not pending.is_symlink(), 'Uncertain action fence')
    reason = score.get('reason')
    _require(reason in ('agent_finish', 'official_success', 'official_horizon', 'summary_limit'),
             'Not a terminal official reason')

    sequence, accepted, last = 0, None, None
    path = root / 'private/commands.jsonl'
    _require(not path.is_symlink(), 'Symlinked command evidence')
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for raw in stream:
            digest.update(raw)
            event = json.loads(raw)
            _require(isinstance(event, dict), 'Invalid command event')
            kind = event.get('kind')
            _require(kind in ('begin', 'end', 'accepted_joint', 'committed_joint'),
                     'Unknown or uncertain execution event')
            if kind == 'accepted_joint':
                _require(accepted is None and event.get('sequence') == sequence,
                         'Overlapping or noncontiguous acceptance')
                accepted = (event['request_id'], event['call_id'], sequence)
            elif kind == 'committed_joint':
                _require(accepted == (event['request_id'], event['call_id'], event['sequence'] - 1),
                         'Unmatched command acknowledgement')
                sequence += 1
                _require(event['sequence'] == event.get('physics_substeps') == sequence
                         and event.get('step') == sequence // 25, 'Wrong physical ACK counters')
                accepted, last = None, event
    _require(accepted is None and sequence == step * 25, 'Incomplete terminal control period')
    evidence['private/commands.jsonl'] = digest.hexdigest()
    if reason in ('agent_finish', 'summary_limit'):
        if reason == 'summary_limit':
            summary = read('agent/summary_limit_receipt.json')
            expected_limit = int(spec.get('max_summaries') or summary.get('limit') or 0)
            _require(expected_limit > 0 and
                     summary.get('limit') == summary.get('completed_summaries') == expected_limit and
                     summary.get('segment') == expected_limit + 1 and
                     len(summary.get('last_compaction_ids') or []) == expected_limit,
                     'Missing validated summary limit receipt')
        marker = read('workspace/.runtime/model_finished.json')
        _require(marker.get('session_id') == sid and marker.get('sequence') == sequence,
                 'Finish marker identity/counter mismatch')
        _require(isinstance(score.get('detail'), str) and bool(score['detail'].strip())
                 and marker.get('reason') == score['detail'], 'Missing matching explicit finish reason')
        _require(value == 0.0, 'Success must use the official-success reason')
    elif reason == 'official_success':
        _require(value == 1.0 and last is not None and last.get('success') is True,
                 'Success is not confirmed by the final physical ACK')
    else:
        _require(value == 0.0 and step == horizon and last is not None
                 and last.get('success') is False, 'Official horizon is not reached')
    _require(type(wall_seconds) in (int, float) and math.isfinite(wall_seconds)
             and wall_seconds >= 0, 'Invalid elapsed wall time')
    result = {**score, 'wall_seconds': wall_seconds, 'profile': 'joint_actuator',
              **scope, 'task_notes': read('private/task_prompt.json')}
    if reason == 'summary_limit':
        expected_limit = int(spec.get('max_summaries') or 0)
        result.update(completed_summaries=expected_limit, segments=expected_limit + 1)
    if error is None:
        return result
    return {**result,
        'post_termination_infrastructure': {'error': str(error),
            'official_result_preserved': True, 'verifier': 'terminal-score-v36',
            'evidence_sha256': evidence, 'accepted_substeps': sequence,
            'committed_substeps': sequence, 'actions_or_requests_replayed': 0}}
