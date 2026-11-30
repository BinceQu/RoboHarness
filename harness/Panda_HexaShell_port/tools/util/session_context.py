"""Restore the readable robot contract after agent startup/compaction."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def current_state():
    session = json.loads((ROOT / ".session.json").read_text())
    return {"task": session.get("task"), "profile": session["profile"],
            "horizon": session.get("horizon"), "skills": session.get("skills", True)}


def build_context(state):
    text = (ROOT / "AGENTS.md").read_text()
    task = state.get("task")
    if state.get("skills") and isinstance(task, str) and task.isidentifier():
        skill = ROOT / "skills/robocasa" / (task + ".md")
        if skill.exists():
            text += "\n\nNotes for this task (unchanged upstream):\n" + skill.read_text()
    return text
