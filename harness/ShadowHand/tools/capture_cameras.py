#!/usr/bin/env python3
"""Capture current calibrated RGB-D camera frames without advancing physics."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.util.common import get_client, register_images_from_obs, run_cli

SCHEMA: Dict[str, Any] = {
    "name": "capture_cameras",
    "description": "Capture calibrated RGB-D frames from active cameras without advancing physics.",
    "parameters": {
        "type": "object",
        "properties": {
            "cameras": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional subset of camera names to return.",
            }
        },
        "additionalProperties": False,
    },
}


def actions(params: Dict[str, Any]) -> Dict[str, Any]:
    wanted = set(params.get("cameras") or [])
    with get_client() as robot:
        obs = robot.get_obs(capture=True, load_arrays=False)
    img_ids = register_images_from_obs(obs)
    cams_out = {}
    for cname, cdata in obs.get("cameras", {}).items():
        if wanted and cname not in wanted:
            continue
        cams_out[cname] = {
            "image_id": img_ids.get(cname),
            "rgb_path": cdata.get("rgb_path"),
            "depth_path": cdata.get("depth_path"),
            "resolution": cdata.get("resolution"),
        }
    return {
        "ok": True,
        "step_index": obs["step_index"],
        "max_steps": obs["max_steps"],
        "done": obs["done"],
        "cameras": cams_out,
    }


if __name__ == "__main__":
    run_cli("capture_cameras", SCHEMA, actions)
