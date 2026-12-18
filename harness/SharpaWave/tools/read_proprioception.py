#!/usr/bin/env python3
"""Read current measured robot proprioception without advancing physics."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.util.common import get_client, run_cli

SCHEMA: Dict[str, Any] = {
    "name": "read_proprioception",
    "description": "Read current measured joint angles, actuator ctrl, fingertip/palm sites, and step budget.",
    "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
}


def actions(params: Dict[str, Any]) -> Dict[str, Any]:
    del params
    with get_client() as robot:
        spec = robot.get_robot_spec()
        obs = robot.get_obs(capture=False, load_arrays=False)
    return {
        "ok": True,
        "step_index": obs["step_index"],
        "max_steps": obs["max_steps"],
        "done": obs["done"],
        "action_dim": spec.get("action_dim"),
        "action_names": spec.get("action_names"),
        "proprio": obs.get("proprio", {}),
    }


if __name__ == "__main__":
    run_cli("read_proprioception", SCHEMA, actions)
