"""Arm force guard decorator stub for dry-run / official evaluation interfaces."""

from __future__ import annotations

from typing import Any, Callable


def guard_arm_force_skill(name: str, fn: Callable[..., Any]) -> Callable[..., Any]:
    return fn
