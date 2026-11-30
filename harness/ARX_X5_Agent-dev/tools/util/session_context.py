"""Native SessionStart context; never edits or summarizes conversation history.

Claude runs this module as a hook script; pi's workspace_hooks.py bridge calls
current_state() and build_context() (same API as the R1 workspace).
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def current_state(environ=None):
    """This workspace has no per-session skill state: the baseline skill is always active."""
    return {"workspace": str(ROOT)}


def build_context(state, workspace=None):
    root = Path(workspace or state.get("workspace") or ROOT)
    return (root / "README.md").read_text() + "\n" + (root / "skills/robodojo-baseline/SKILL.md").read_text()


if __name__ == "__main__":
    print(
        json.dumps(
            {
                "hookSpecificOutput": {
                    "hookEventName": "SessionStart",
                    "additionalContext": build_context(current_state()),
                }
            }
        )
    )
