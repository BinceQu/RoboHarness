"""Pi stop bridge for the isolated RoboHarness V2 campaign."""

import json
import os
from pathlib import Path
import runpy
import sys
import time


POLICY = 'full_score_or_max_ticks'
FROZEN_BRIDGE = os.environ.get('ROBOT_PI_WORKSPACE_HOOK_BRIDGE',
                               '/tmp/robodojo-harness-v2-workspace-hooks.py')
NATIVE_CLOCK = Path('/tmp/robodojo-harness-v2-clock/clock.json')


def finish_check(clock_path, run_id):
    try:
        clock = json.loads(clock_path.read_text())
    except (OSError, ValueError):
        clock = {}
    if clock.get('id') == POLICY and clock.get('run_id') == run_id:
        used, budget, left = (clock.get(k) for k in ('steps_used', 'official_budget', 'steps_left'))
        if all(type(n) is int for n in (used, budget, left)) and budget > 0 and 0 <= used <= budget and left == budget - used:
            if clock.get('terminal_reason') == 'full_score' and clock.get('full_success') is True:
                return {'feedback': None, 'reason': 'full_score', 'clock': clock}
            if clock.get('terminal_reason') == 'max_ticks' and left == 0:
                return {'feedback': None, 'reason': 'max_ticks', 'clock': clock}
            if left:
                return {
                    'feedback': f'The task is incomplete. The evaluator reports {left} ticks remaining '
                                f'({used} of {budget} used). Your last reply did not submit the episode. '
                                'Continue the same episode now. Inspect the latest observation and try '
                                'a useful robot action within the remaining ticks.',
                    'reason': None, 'clock': clock,
                }
    return {
        'feedback': 'The evaluator has not confirmed completion. Check the latest official tick '
                    'receipt and continue this episode while ticks remain.',
        'reason': None, 'clock': {},
    }


def main():
    if sys.argv[1] != 'stop':
        sys.path.insert(0, str(Path(FROZEN_BRIDGE).parent))
        runpy.run_path(FROZEN_BRIDGE, run_name='__main__')
        return
    request = json.load(sys.stdin)
    result = finish_check(NATIVE_CLOCK, os.environ['ROBOT_RUN_ID'])
    ledger = Path('.runtime/evaluation-stop-checks-harness-v2.jsonl')
    with ledger.open('a') as out:
        out.write(json.dumps({'at': time.time(), 'session_id': request['session_id'],
                              'blocked': bool(result['feedback']), **result}) + '\n')
    print(json.dumps({'feedback': result['feedback']}))


if __name__ == '__main__':
    main()
