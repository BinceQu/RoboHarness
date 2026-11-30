"""Read-only planar geometry helper for the isolated RoboHarness V2 campaign.

This tool is deliberately an observation wrapper around ``top_down_map``.  It does
not identify objects, read simulator state, or send a joint command.  The model
supplies world-space query points after inspecting the returned RGB/depth capture.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from tools.top_down_map import build_top_down, height_stats, query_points, render_top_down
from tools.util.motion_common import _head_snapshot, _set_result, _snapshot_geometry


def measure_planar_pose(
    ctx,
    session_id: str = "",
    image_id: str = "latest",
    x_range: list | None = None,
    y_range: list | None = None,
    points_world: list | None = None,
    resolution_m: float = 0.003,
    z_range: list | None = None,
):
    """Return an orthographic RGB/depth map and measured world XY points.

    ``points_world`` contains up to 40 ``[x, y]`` points in the same world frame
    used by ``measure_points``.  Each result includes the highest surface and the
    lowest/highest surface in a 2 cm neighbourhood.  The map is written under the
    current session's evidence directory and remains a read-only operation with
    zero evaluator action steps.
    """
    image = str(image_id or "latest")
    try:
        snapshot = _head_snapshot(ctx, {"session_id": session_id, "image_id": image})
        depth, intrinsic, extrinsic = _snapshot_geometry(snapshot)
        x_range = [-0.5, 0.5] if x_range is None else x_range
        y_range = [-0.45, 0.45] if y_range is None else y_range
        grid = build_top_down(depth, snapshot.rgb, intrinsic, extrinsic, x_range, y_range, resolution_m)
        if z_range is not None:
            # render_top_down validates the scale and gives the same colour legend
            # as the public top_down_map tool.
            render_z_range = z_range
        else:
            render_z_range = None
        queries = query_points(grid, points_world or []) if points_world else []
        tag = hashlib.sha1(json.dumps(
            [grid["x_range"], grid["y_range"], grid["resolution_m"], points_world],
            default=str,
        ).encode()).hexdigest()[:8]
        out_dir = Path(snapshot.paths["rgb_array"]).parent / "planar"
        out_dir.mkdir(parents=True, exist_ok=True)
        name = snapshot.image_id
        rgb_view = render_top_down(
            grid,
            out_dir / f"{name}.planar_{tag}.rgb.png",
            "rgb",
            f"{name} planar RGB",
            points_world,
        )
        height_view = render_top_down(
            grid,
            out_dir / f"{name}.planar_{tag}.height.png",
            "height",
            f"{name} planar height",
            points_world,
            render_z_range,
        )
        result = {
            "ok": True,
            "error": None,
            "image_id": snapshot.image_id,
            "x_range": grid["x_range"],
            "y_range": grid["y_range"],
            "resolution_m": grid["resolution_m"],
            "grid_size_cells": [grid["nx"], grid["ny"]],
            "top_down_rgb_path": rgb_view["path"],
            "top_down_height_path": height_view["path"],
            "heights_m": height_stats(grid),
            "points": queries,
            "warning": (
                "planar pose is geometric evidence only. It does not identify an object, "
                "prove contact, or verify a task score. Re-capture after every motion."
            ),
        }
    except (FileNotFoundError, KeyError, OSError, TypeError, ValueError, IndexError) as exc:
        result = {"ok": False, "error": str(exc), "image_id": image, "points": []}
    _set_result(ctx, "measure_planar_pose", result)
    yield ctx.world.hold_action()


if __name__ == "__main__":
    from tools.util.cli import run_cli

    run_cli("measure_planar_pose", measure_planar_pose)
