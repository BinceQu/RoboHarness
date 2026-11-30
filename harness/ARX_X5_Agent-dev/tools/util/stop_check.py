"""One completion self-check per robot-call state and agent session (pi Stop hook).

Same contract as the R1 workspace's stop_check: no robot or model calls, no task judging,
no restart loop. The agent receives ordinary feedback once and decides whether work remains;
a second stop without a new workspace tool call is always allowed.
"""
from __future__ import annotations

import json
from pathlib import Path
import re

FEEDBACK = (
    "Before ending, check the parent task's completion and stop conditions "
    "against current observations. A statement of the next action is not its "
    "execution. If work remains and no permitted stop condition applies, carry "
    "out the next action with workspace tools. Otherwise finish with the "
    "observed outcome and reason. Do not reset, repeat a completed action, or "
    "make an unnecessary robot call merely to satisfy this check."
)
WORKSPACE = Path(__file__).resolve().parents[2]


def process(event):
    if event.get("hook_event_name") != "Stop":
        return {}
    session = event.get("session_id", "")
    if not isinstance(session, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", session):
        raise ValueError("invalid agent session id")
    calls = len(list((WORKSPACE / "tool_call_history").glob("[0-9]*")))
    state_path = WORKSPACE / ".runtime" / f"stop_check_{session}.json"
    state_path.parent.mkdir(parents=True, exist_ok=True)
    seen = json.loads(state_path.read_text()) if state_path.exists() else {}
    if seen.get("tool_calls") == calls:
        return {}  # already reminded at this robot-call state: let it stop
    state_path.write_text(json.dumps({"tool_calls": calls}))
    return {"hookSpecificOutput": {"hookEventName": "Stop", "additionalContext": FEEDBACK}}
