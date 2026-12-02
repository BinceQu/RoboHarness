"""Completion validation rules for R1 Pro BEHAVIOR-1K evaluation arms."""
import json
import math

ARM_ALIASES = {
    "qwen3.8-flashnext": "qwen3.8-flashnext",
    "robocoder-27b": "robocoder-27b",
    "statefix-230k-summary": "qwen3.8-flashnext",
    "ckpt317-xhigh-256k-301": "robocoder-27b",
}
ARMS_NO_EARLY_HANDIN = frozenset({"qwen3.8-flashnext", "robocoder-27b"})
ARMS_SHARED_301 = frozenset({"robocoder-27b"})


def normalize_arm(arm: str) -> str:
    return ARM_ALIASES.get(arm, arm)


def handin_valid(arm: str, comparison: dict, max_ticks: int) -> bool:
    arm = normalize_arm(arm)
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
    arm = normalize_arm(arm)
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
