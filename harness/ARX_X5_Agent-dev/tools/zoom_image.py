from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from tools.util.motion_common import _set_result

ZOOM_LONG_SIDE_PX = 896
GRID_STEPS = (5, 10, 20, 25, 50, 100, 200)


def zoom_image(ctx, session_id: str, image_id: str, box: list, **kwargs):
    """Enlarged crop of a captured image for close inspection. No motion, 0 steps.

    box: [u0, v0, u1, v1] in normalized 0..1000 clicks on `image_id` (at least 20 wide/high).
    The crop is upscaled and gridded; grid labels are 0..1000 clicks on `image_id` itself,
    so a point read off the zoom is passed unchanged to measure_points / planners with that
    `image_id`. The zoom is attached as an image.
    """
    try:
        u0, v0, u1, v1 = (float(c) for c in box)
        if not (0 <= u0 < u1 <= 1000 and 0 <= v0 < v1 <= 1000):
            raise ValueError("box must be [u0, v0, u1, v1] with 0 <= u0 < u1 <= 1000 and 0 <= v0 < v1 <= 1000")
        if u1 - u0 < 20 or v1 - v0 < 20:
            raise ValueError("box must be at least 20 x 20 (normalized units)")
        snapshot = ctx.snapshots.load(session_id, image_id)
        rgb = np.asarray(snapshot.rgb)[..., :3]
        h, w = rgb.shape[:2]
        x0, x1 = int(u0 / 1000 * w), max(int(u0 / 1000 * w) + 1, int(round(u1 / 1000 * w)))
        y0, y1 = int(v0 / 1000 * h), max(int(v0 / 1000 * h) + 1, int(round(v1 / 1000 * h)))
        crop = Image.fromarray(rgb[y0:y1, x0:x1].astype(np.uint8))
        scale = ZOOM_LONG_SIDE_PX / max(crop.size)
        crop = crop.resize((max(1, round(crop.size[0] * scale)), max(1, round(crop.size[1] * scale))),
                           Image.LANCZOS)
        draw = ImageDraw.Draw(crop)
        span = max(u1 - u0, v1 - v0)
        step = next((s for s in GRID_STEPS if span / s <= 8), 200)
        zw, zh = crop.size
        for value in np.arange(np.ceil(u0 / step) * step, u1, step):
            x = (value - u0) / (u1 - u0) * zw
            draw.line([(x, 0), (x, zh)], fill=(255, 255, 0), width=1)
            draw.text((x + 2, 2), f"u{value:g}", fill=(255, 255, 0))
        for value in np.arange(np.ceil(v0 / step) * step, v1, step):
            y = (value - v0) / (v1 - v0) * zh
            draw.line([(0, y), (zw, y)], fill=(0, 255, 255), width=1)
            draw.text((2, y + 2), f"v{value:g}", fill=(0, 255, 255))
        out_dir = Path(snapshot.paths["rgb_array"]).parent / "zoom"
        out_dir.mkdir(parents=True, exist_ok=True)
        tag = "_".join(f"{c:g}" for c in (u0, v0, u1, v1))
        path = out_dir / f"{image_id}.zoom_{tag}.png"
        crop.save(path)
        result = {"ok": True, "error": None, "image_id": str(image_id), "box": [u0, v0, u1, v1],
                  "grid_step": step, "zoom_image_path": str(path)}
    except (FileNotFoundError, KeyError, OSError, TypeError, ValueError) as exc:
        result = {"ok": False, "error": str(exc), "image_id": str(image_id)}
    _set_result(ctx, "zoom_image", result)
    yield ctx.world.hold_action()


if __name__ == "__main__":
    from tools.util.cli import run_cli

    run_cli("zoom_image", zoom_image)
