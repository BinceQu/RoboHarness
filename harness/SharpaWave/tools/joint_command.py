#!/usr/bin/env python3
"""Send one low-level target position command via RobotClient."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.util.common import get_client, register_images_from_obs, run_cli

SCHEMA: Dict[str, Any] = {
    "name": "joint_command",
    "description": "Send a single low-level actuator target vector or named actuator overrides.",
    "parameters": {
        "type": "object",
        "properties": {
            "action": {"type": "array", "items": {"type": "number"}},
            "overrides": {
                "type": "object",
                "additionalProperties": {"type": "number"},
                "description": "Optional actuator-name -> target overrides applied on top of current ctrl.",
            },
            "capture": {"type": "boolean", "default": True},
        },
        "additionalProperties": False,
    },
}


def actions(params: Dict[str, Any]) -> Dict[str, Any]:
    capture = bool(params.get("capture", True))
    with get_client() as robot:
        spec = robot.get_robot_spec()
        names: List[str] = list(spec["action_names"])
        if "action" in params:
            act = [float(x) for x in params["action"]]
        else:
            obs0 = robot.get_obs(capture=False, load_arrays=False)
            act = [float(x) for x in obs0["proprio"]["ctrl"]]
        for k, v in (params.get("overrides") or {}).items():
            if k not in names:
                raise ValueError(f"Unknown actuator {k!r}")
            act[names.index(k)] = float(v)
        obs, done = robot.step(act, capture=capture, load_arrays=False)
    img_ids = register_images_from_obs(obs) if capture else {}
    return {
        "ok": True,
        "step_index": obs["step_index"],
        "max_steps": obs["max_steps"],
        "done": done,
        "image_ids": img_ids,
    }


if __name__ == "__main__":
    run_cli("joint_command", SCHEMA, actions)
