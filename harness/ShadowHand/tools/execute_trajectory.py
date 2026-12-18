#!/usr/bin/env python3
"""Execute a batched sequence of low-level target position commands via RobotClient."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.util.common import get_client, register_images_from_obs, run_cli, workspace_root

SCHEMA: Dict[str, Any] = {
    "name": "execute_trajectory",
    "description": "Send a sequence of low-level actuator target vectors (inline or JSON file).",
    "parameters": {
        "type": "object",
        "properties": {
            "actions": {
                "type": "array",
                "items": {"type": "array", "items": {"type": "number"}},
            },
            "actions_file": {
                "type": "string",
                "description": "Path (relative to workspace or absolute) to a JSON list of action vectors.",
            },
            "capture": {"type": "boolean", "default": True},
        },
        "additionalProperties": False,
    },
}


def actions(params: Dict[str, Any]) -> Dict[str, Any]:
    if "actions" in params:
        seq = params["actions"]
    elif "actions_file" in params:
        p = Path(params["actions_file"])
        if not p.is_absolute():
            p = workspace_root() / p
        seq = json.loads(p.read_text(encoding="utf-8"))
    else:
        raise ValueError("Provide either `actions` or `actions_file`.")
    capture = bool(params.get("capture", True))
    with get_client() as robot:
        obs, done = robot.step_sequence(seq, capture=capture, load_arrays=False)
    img_ids = register_images_from_obs(obs) if capture else {}
    return {
        "ok": True,
        "steps_requested": len(seq),
        "step_index": obs["step_index"],
        "max_steps": obs["max_steps"],
        "done": done,
        "image_ids": img_ids,
    }


if __name__ == "__main__":
    run_cli("execute_trajectory", SCHEMA, actions)
