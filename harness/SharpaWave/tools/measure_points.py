#!/usr/bin/env python3
"""Back-project (u, v) image pixels using metric depth and camera K/T_wc."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from robot_config.robot_sdk.geometry import pixel_to_world
from tools.util.common import resolve_image_entry, run_cli

SCHEMA: Dict[str, Any] = {
    "name": "measure_points",
    "description": "Back-project raw integer pixel coordinates [u, v] to 3D world [x, y, z] metres.",
    "parameters": {
        "type": "object",
        "required": ["points"],
        "properties": {
            "image_id": {"type": "string"},
            "camera": {"type": "string"},
            "points": {
                "type": "array",
                "items": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                "minItems": 1,
            },
            "patch_radius": {"type": "integer", "minimum": 0, "maximum": 12, "default": 2},
        },
        "additionalProperties": False,
    },
}


def actions(params: Dict[str, Any]) -> Dict[str, Any]:
    entry = resolve_image_entry(params.get("image_id"), params.get("camera"))
    depth = np.load(entry["depth_path"]).astype(np.float64)
    cam_obs = {"depth": depth, "K": entry["K"], "T_wc": entry["T_wc"]}
    H, W = depth.shape
    rad = int(params.get("patch_radius", 2))
    out: List[Dict[str, Any]] = []
    for pt in params["points"]:
        u, v = float(pt[0]), float(pt[1])
        ui, vi = int(np.clip(round(u), 0, W - 1)), int(np.clip(round(v), 0, H - 1))
        patch = depth[max(0, vi - rad) : min(H, vi + rad + 1), max(0, ui - rad) : min(W, ui + rad + 1)]
        valid = patch[np.isfinite(patch) & (patch > 0.02) & (patch < 15.0)]
        xyz = pixel_to_world(cam_obs, ui, vi)
        out.append({
            "uv": [ui, vi],
            "world_xyz": [round(x, 5) for x in xyz] if xyz is not None else None,
            "depth_m": round(float(depth[vi, ui]), 5) if np.isfinite(depth[vi, ui]) else None,
            "patch_depth_std_mm": round(float(np.std(valid) * 1000.0), 3) if valid.size > 1 else 0.0,
        })
    return {"ok": True, "image_id": entry["image_id"], "camera": entry["camera"], "points": out}


if __name__ == "__main__":
    run_cli("measure_points", SCHEMA, actions)
