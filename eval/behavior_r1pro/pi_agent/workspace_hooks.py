"""Run the workspace's own Claude hook logic for the pi extension.

Executed inside the sandbox with the workspace interpreter and cwd. The frozen
workspace modules (session_context, observation_hook, stop_check) decide
everything; this file only converts their Claude hook payloads to pi blocks.
No evaluation stop policy is added: the parent prompt's own hand-in rule and
the workspace's one-shot Stop self-check are the only stop logic.

    python workspace_hooks.py context|pre|post|stop  < request.json
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.getcwd())


# One Bash command may run a script that makes hundreds of robot calls. The
# workspace hook attaches every receipt with its image, which once produced a
# single 59 MB result above the 262144-token window that compaction cannot
# shrink (the newest turn is always kept). Attach the newest receipts in full;
# fold older ones into a list of their saved results and images.
MAX_FULL_RECEIPTS = 2
MAX_FOLDED_LINES = 40


def receipt_start(block):
    return block.get('type') == 'text' and block['text'].startswith('{"tool_name":')


def folded_line(text):
    try:
        receipt = json.loads(text)
    except ValueError:
        return 'unparsed receipt'
    response = receipt.get('response') if isinstance(receipt.get('response'), dict) else {}
    error = response.get('error') or receipt.get('error')
    record = receipt.get('record')
    if isinstance(record, dict):
        record = record.get('path') or record.get('directory')
    images = [m.get('path') for m in receipt.get('images') or [] if isinstance(m, dict)]
    return (f"{receipt.get('tool_name')} error={json.dumps(str(error)[:120]) if error else 'null'}"
            f" record={record} images={json.dumps(images)}")


def bound_receipts(blocks):
    starts = [i for i, block in enumerate(blocks) if receipt_start(block)]
    if len(starts) <= MAX_FULL_RECEIPTS:
        return blocks
    folded = starts[:-MAX_FULL_RECEIPTS]
    lines = [folded_line(blocks[i]['text']) for i in folded]
    if len(lines) > MAX_FOLDED_LINES:
        keep = MAX_FOLDED_LINES // 2
        lines = lines[:keep] + [f'... {len(lines) - 2 * keep} more ...'] + lines[-keep:]
    notice = (f"This command produced {len(starts)} robot results. To keep the context bounded, the "
              f"{len(folded)} older ones are listed here and were not attached; their full results and "
              f"images are saved under tool_call_history (use native Read if needed). The newest "
              f"{MAX_FULL_RECEIPTS} follow in full.\n" + "\n".join(lines))
    return blocks[:starts[0]] + [{'type': 'text', 'text': notice}] + blocks[starts[-MAX_FULL_RECEIPTS]:]


def pi_blocks(blocks):
    blocks = bound_receipts(blocks)
    converted = []
    for block in blocks:
        if block.get('type') == 'text':
            converted.append({'type': 'text', 'text': block['text']})
        elif block.get('type') == 'image' and block.get('source', {}).get('type') == 'base64':
            converted.append({'type': 'image', 'data': block['source']['data'],
                              'mimeType': block['source']['media_type']})
    return converted


def context(request):
    # Same text as the workspace's SessionStart hook (startup and compact).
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


def main():
    command = sys.argv[1]
    request = json.load(sys.stdin)
    if command == 'context':
        result = context(request)
    elif command == 'pre':
        result = observation(request, 'PreToolUse')
    elif command == 'post':
        result = observation(request, 'PostToolUse')
    elif command == 'stop':
        result = stop(request)
    else:
        raise SystemExit(f'unknown command {command}')
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
