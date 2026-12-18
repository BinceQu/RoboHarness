#!/usr/bin/env python3
"""Crop and upscale a pixel ROI from a captured camera frame for visual inspection."""
from __future__ import annotations

import sys
import uuid
from pathlib import Path
from typing import Any, Dict

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.util.common import resolve_image_entry, run_cli, workspace_root

SCHEMA: Dict[str, Any] = {
    "name": "zoom_image",
    "description": "Crop a pixel bounding box [u_min, v_min, u_max, v_max] and upscale for inspection.",
    "parameters": {
        "type": "object",
        "required": ["bbox"],
        "properties": {
            "image_id": {"type": "string"},
            "camera": {"type": "string"},
            "bbox": {
                "type": "array",
                "items": {"type": "integer"},
                "minItems": 4,
                "maxItems": 4,
            },
            "scale": {"type": "number", "minimum": 1.0, "maximum": 8.0, "default": 3.0},
        },
        "additionalProperties": False,
    },
}


def actions(params: Dict[str, Any]) -> Dict[str, Any]:
    entry = resolve_image_entry(params.get("image_id"), params.get("camera"))
    im = Image.open(entry["rgb_path"]).convert("RGB")
    W, H = im.size
    u0, v0, u1, v1 = [int(x) for x in params["bbox"]]
    u0, u1 = max(0, min(W - 1, u0)), max(1, min(W, u1))
    v0, v1 = max(0, min(H - 1, v0)), max(1, min(H, v1))
    if u1 <= u0 or v1 <= v0:
        raise ValueError(f"Invalid bbox {[u0, v0, u1, v1]} for image {W}x{H}")
    scale = float(params.get("scale", 3.0))
    crop = im.crop((u0, v0, u1, v1))
    up = crop.resize((max(1, int(round(crop.width * scale))), max(1, int(round(crop.height * scale)))), Image.NEAREST)
    out_dir = workspace_root() / "perception" / "exteroception" / "zooms"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"zoom_{entry['camera']}_{uuid.uuid4().hex[:8]}.png"
    up.save(out_path)
    return {
        "ok": True,
        "camera": entry["camera"],
        "bbox": [u0, v0, u1, v1],
        "crop_path": str(out_path),
        "size": [up.width, up.height],
    }


if __name__ == "__main__":
    run_cli("zoom_image", SCHEMA, actions)
