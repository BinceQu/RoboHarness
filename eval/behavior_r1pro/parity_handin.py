"""Completion validation rules for R1 Pro BEHAVIOR V2 parity arms."""
import json
import math

ARMS_NO_EARLY_HANDIN = frozenset({"statefix-230k-summary", "ckpt317-xhigh-256k-301"})
ARMS_SHARED_301 = frozenset({"ckpt317-xhigh-256k-301"})


def handin_valid(arm: str, comparison: dict, max_ticks: int) -> bool:
    score, steps = comparison.get("q"), comparison.get("steps")
    if (type(score) not in (float, int) or not math.isfinite(score) or not 0 <= score <= 1
            or type(steps) is not int or steps < 0 or comparison.get("max_ticks") != max_ticks):
        return False
    if arm in ARMS_SHARED_301:
        reason = comparison.get("finish_reason")
        return ((reason == "task_success" and comparison.get("success") is True)
                or (reason == "max_ticks" and steps >= max_ticks))
    if arm in ARMS_NO_EARLY_HANDIN:
        return score == 1 or steps >= max_ticks
    return score == 1 or steps >= max_ticks or comparison.get("finish_reason") == "model_done"


def completed_attempt(arm: str, attempt, max_ticks: int) -> bool:
    try:
        if (attempt / "SUPERSEDED.json").exists():
            return False
        if arm in ARMS_SHARED_301:
            status = json.loads((attempt / "status.json").read_text())
            if status.get("status") != "complete":
                return False
        score = json.loads((attempt / "comparison.json").read_text())
        return handin_valid(arm, score, max_ticks)
    except (OSError, ValueError, AttributeError):
        return False
