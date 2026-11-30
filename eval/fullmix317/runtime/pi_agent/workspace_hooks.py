"""Run the workspace's own Claude hook logic for the pi extension.

Executed with the workspace interpreter and cwd. The frozen workspace modules
(observation_hook, stop_check, session_context) decide everything; this file
only converts their Claude hook payloads to pi content blocks.

    python workspace_hooks.py context|pre|post|stop  < request.json
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.getcwd())


def pi_blocks(blocks):
    converted = []
    for block in blocks:
        if block.get('type') == 'text':
            converted.append({'type': 'text', 'text': block['text']})
        elif block.get('type') == 'image' and block.get('source', {}).get('type') == 'base64':
            converted.append({'type': 'image', 'data': block['source']['data'],
                              'mimeType': block['source']['media_type']})
    return converted


def context(request):
    from tools.util import session_context
    try:
        text = session_context.build_context(session_context.current_state())
    except (OSError, ValueError, TypeError) as exc:
        text = (f"Workspace skill state could not be restored: {exc}. "
                "Do not infer an active skill from history. Recover the matching robot session state "
                "from skills/active.json and read the baseline and current skill files before acting.")
    return {'text': '<workspace_skill_context>\n' + text + '\n</workspace_skill_context>'}


def observation(request, kind):
    from tools.util import observation_hook
    event = {'hook_event_name': kind, 'tool_name': 'Bash',
             'session_id': request['session_id'], 'tool_use_id': request['tool_call_id']}
    if kind != 'PreToolUse':
        event['tool_response'] = {'stdout': request.get('text', ''), 'stderr': ''}
    try:
        result = observation_hook.process(event)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        return {'append': (f"Robot image attachment failed: {exc}. Original Bash output is unchanged. "
                           "Read the latest saved image paths with native Read before another visual decision.")}
    output = result.get('hookSpecificOutput') or {}
    if 'updatedToolOutput' in output:
        return {'content': pi_blocks(output['updatedToolOutput']['structuredContent'])}
    if output.get('additionalContext'):
        return {'append': output['additionalContext']}
    return {}


def stop(request):
    from tools.util import stop_check
    try:
        output = stop_check.process({'hook_event_name': 'Stop', 'session_id': request['session_id']})
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        print(f'Workspace completion self-check unavailable: {exc}', file=sys.stderr)
        return {}
    feedback = (output.get('hookSpecificOutput') or {}).get('additionalContext')
    return {'feedback': feedback} if feedback else {}



def evaluation_stop_policy(command, request, result):
    from pathlib import Path
    import time
    root = Path.cwd()
    policy_path = root / '.runtime' / 'evaluation-stop-policy.json'
    if not policy_path.exists():
        return result
    policy = json.loads(policy_path.read_text())
    if policy.get('id') != 'ticks_until_exhausted_20261108_v1':
        return result
    text = policy['text']
    marker = root / '.runtime' / 'evaluation-stop-policy-delivered.json'
    if command == 'context':
        result['text'] = result.get('text', '') + '\n\n' + text
        marker.write_text(json.dumps({'id': policy['id'], 'at': time.time(), 'via': command}))
    elif command == 'post' and not marker.exists():
        if result.get('content') is not None:
            result['content'].append({'type': 'text', 'text': text})
        else:
            result['append'] = result.get('append', '') + '\n\n' + text
        marker.write_text(json.dumps({'id': policy['id'], 'at': time.time(), 'via': command}))
    elif command == 'stop':
        session = json.loads((root / '.session.json').read_text())
        budget = int(session['action_budget'])
        used = 0
        ended = False
        latest_receipt = None
        for path in sorted((root / 'tool_call_history').glob('[0-9]*/result.json')):
            try:
                receipt = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
            value = receipt.get('steps_used')
            if isinstance(value, (int, float)) and not isinstance(value, bool) and value >= used:
                used = int(value)
                latest_receipt = str(path.relative_to(root))
            ended = ended or receipt.get('episode_ended') is True
            error = receipt.get('error')
            ended = ended or (isinstance(error, str) and 'episode_ended' in error)
        remaining = max(0, budget - used)
        event = {'id': policy['id'], 'at': time.time(), 'steps_used': used,
                 'steps_left': remaining, 'official_budget': budget, 'episode_ended': ended,
                 'latest_receipt': latest_receipt, 'blocked': bool(remaining and not ended)}
        with (root / '.runtime' / 'evaluation-stop-checks.jsonl').open('a') as out:
            out.write(json.dumps(event) + '\n')
        if remaining and not ended:
            result = {'feedback': text + '\n\nVerified official budget from this workspace: '
                      + str(used) + ' ticks used, ' + str(remaining) + ' ticks remain out of '
                      + str(budget) + '. Continue the assigned robot task now. Latest receipt: '
                      + str(latest_receipt or 'no action receipt yet') + '.'}
        else:
            result = {}
    return result


def main():
    command = sys.argv[1]
    request = json.load(sys.stdin)
    if command == 'context':
        result = context(request)
    elif command == 'pre':
        result = observation(request, 'PreToolUse')
    elif command == 'post':
        # pi delivers images on failed commands too, so no failure variant.
        result = observation(request, 'PostToolUse')
    elif command == 'stop':
        result = stop(request)
    else:
        raise SystemExit(f'unknown command {command}')
    result = evaluation_stop_policy(command, request, result)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
