from __future__ import annotations

import math

import numpy as np

from tools.util.geometry import relative_uv_to_pixel
from tools.util.motion_common import _current_snapshot, _point, _set_result, _snapshot_geometry


def measure_points(ctx, session_id: str, image_id: str, points: list, radius_px: int = 3):
    """3D world points for clicks on one captured image. No motion, 0 steps.

    points: [[u, v], ...] normalized 0..1000 clicks on `image_id` (head or wrist).
    radius_px: median depth over this pixel radius. Near edges or thin parts the
    window may mix surfaces; inspect center_depth_m and depth_range_m, select an
    interior pixel, and compare radius_px=0. Neither sample identifies the object.
    A center/median difference above 0.02 m produces an ambiguity warning.
    Returns per point `world_m` [x, y, z] (world: +x right in the head image, +y forward,
    +z up; table top z = 0.765) and `depth_m`; with several points also their pairwise
    distances. Use it instead of hand-written back-projection, e.g. for a block's top
    center, a place target, or the height of a lifted object.
    """
    try:
        if not isinstance(points, list) or not points or len(points) > 60:
            raise ValueError("points must be a list of 1..60 [u, v] pairs")
        clicks = []
        for index, item in enumerate(points):
            error = (f"points[{index}] must be a [u, v] pair of finite numbers in 0..1000; "
                     "use points=[[500, 500]], not named pixel objects")
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise ValueError(error)
            try:
                u, v = float(item[0]), float(item[1])
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(error) from exc
            if not (0.0 <= u <= 1000.0 and 0.0 <= v <= 1000.0):
                raise ValueError(error)
            clicks.append((u, v))
        snapshot = _current_snapshot(ctx, ctx.snapshots.load(session_id, image_id))
        depth, _k, _t = _snapshot_geometry(snapshot)
        h, w = depth.shape[:2]
        radius = max(0, min(int(radius_px), 15))
        out = []
        for u, v in clicks:
            px, py = relative_uv_to_pixel(u, v, w, h)
            patch = depth[max(0, py - radius):py + radius + 1, max(0, px - radius):px + radius + 1]
            valid = patch[np.isfinite(patch) & (patch > 0)]
            if valid.size == 0:
                out.append({"uv": [u, v], "error": "no valid depth near this pixel"})
                continue
            d = float(np.median(valid))
            world, _meta = _point(snapshot, u, v, d)
            center = float(depth[py, px])
            center_valid = math.isfinite(center) and center > 0
            entry = {"uv": [u, v], "world_m": [round(float(c), 4) for c in world],
                     "depth_m": round(d, 4), "radius_px": radius,
                     "center_depth_m": round(center, 4) if center_valid else None,
                     "depth_range_m": [round(float(valid.min()), 4), round(float(valid.max()), 4)]}
            warnings = []
            if not center_valid:
                warnings.append("center pixel has no valid depth; the result uses neighboring pixels")
            elif abs(center - d) > 0.02:
                warnings.append("center and median differ by more than 0.02 m: the window may mix "
                                "different surfaces; inspect the image and compare radius_px=0")
            # Points far off the table usually mean pixel coordinates were passed instead of
            # 0..1000 ones (self-test 11-01: floor points at y 2.1 m looked plausible).
            if abs(float(world[0])) > 0.8 or not -0.7 <= float(world[1]) <= 0.8 or float(world[2]) < 0.6:
                warnings.append("far from the table (floor/background?): clicks are 0..1000, not pixels")
            if warnings:
                entry["warning"] = "; ".join(warnings)
            out.append(entry)
        result = {"ok": True, "error": None, "image_id": str(image_id), "image_size_px": [w, h], "points": out}
        good = [p for p in out if "world_m" in p]
        if len(good) > 1:
            result["pairwise_distance_m"] = [
                [i, j, round(math.dist(good[i]["world_m"], good[j]["world_m"]), 4)]
                for i in range(len(good)) for j in range(i + 1, len(good))
            ]
    except (FileNotFoundError, KeyError, OSError, TypeError, ValueError, IndexError) as exc:
        result = {"ok": False, "error": str(exc), "image_id": str(image_id)}
    _set_result(ctx, "measure_points", result)
    yield ctx.world.hold_action()


if __name__ == "__main__":
    from tools.util.cli import run_cli

    run_cli("measure_points", measure_points)
