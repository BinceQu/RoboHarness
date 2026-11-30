from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from tools.util.motion_common import _head_snapshot, _set_result, _snapshot_geometry
from tools.util.x5_grasp_planner import _backproject_pixels

MAX_CELLS_PER_SIDE = 700
MAP_LONG_SIDE_PX = 900
GRID_STEP_M = 0.05
QUERY_RADIUS_M = 0.02
UNSEEN_RGB = (45, 45, 45)
# Viridis anchors (dark blue = low, yellow = high).
_COLORMAP = np.array([(68, 1, 84), (59, 82, 139), (33, 145, 140), (94, 201, 98), (253, 231, 37)], dtype=np.float64)


def _range(value, name: str) -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{name} must be [min, max] in world meters")
    lo, hi = float(value[0]), float(value[1])
    if not (math.isfinite(lo) and math.isfinite(hi)) or hi - lo < 0.02:
        raise ValueError(f"{name} must be [min, max] with max - min >= 0.02 m")
    return lo, hi


def build_top_down(depth, rgb, intrinsic, extrinsic, x_range, y_range, resolution_m: float = 0.003) -> dict:
    """Orthographic top view of one RGB-D capture on a world xy grid.

    Every valid depth pixel is back-projected with the capture's camera matrices (same
    convention as measure_points) and binned into cells of `resolution_m`; each cell keeps
    the highest z and that point's colour. Row 0 is the largest y (away from the robot),
    column 0 the smallest x. Small holes (cells with >= 4 of 8 seen neighbours) are filled.
    """
    xmin, xmax = _range(x_range, "x_range")
    ymin, ymax = _range(y_range, "y_range")
    res = float(resolution_m)
    if not math.isfinite(res) or not 0.001 <= res <= 0.05:
        raise ValueError("resolution_m must be in 0.001..0.05")
    nx, ny = int(round((xmax - xmin) / res)), int(round((ymax - ymin) / res))
    if max(nx, ny) > MAX_CELLS_PER_SIDE:
        raise ValueError(f"grid {nx} x {ny} cells is too large (max {MAX_CELLS_PER_SIDE} per side): "
                         "use a smaller range or a coarser resolution_m")
    depth = np.asarray(depth, dtype=np.float64)
    if depth.ndim == 3:
        depth = depth[..., 0]
    rgb = np.asarray(rgb)[..., :3]
    if rgb.shape[:2] != depth.shape:
        raise ValueError("rgb and depth sizes differ")
    k = np.asarray(intrinsic, dtype=np.float64).reshape(3, 3)
    transform = np.asarray(extrinsic, dtype=np.float64).reshape(4, 4)
    rows, cols = np.indices(depth.shape)
    valid = np.isfinite(depth) & (depth > 0)
    world = _backproject_pixels(cols[valid].astype(np.float64), rows[valid].astype(np.float64),
                                depth[valid], k, transform)
    colors = rgb[valid]
    col = np.floor((world[:, 0] - xmin) / res).astype(np.int64)
    row = ny - 1 - np.floor((world[:, 1] - ymin) / res).astype(np.int64)
    inside = (col >= 0) & (col < nx) & (row >= 0) & (row < ny) & np.isfinite(world[:, 2])
    col, row, z, colors = col[inside], row[inside], world[inside, 2], colors[inside]
    height = np.full((ny, nx), np.nan)
    color = np.zeros((ny, nx, 3), dtype=np.float64)
    if z.size:
        cell = row * nx + col
        order = np.lexsort((z, cell))  # by cell, then z: the last of each cell is its top
        last = np.r_[cell[order][1:] != cell[order][:-1], True]
        top = order[last]
        height.flat[cell[top]] = z[top]
        color.reshape(-1, 3)[cell[top]] = colors[top]
    seen = np.isfinite(height)
    for _ in range(2):  # fill pinholes left by the oblique view's sparse far rows
        empty = ~np.isfinite(height)
        if not empty.any():
            break
        hp = np.pad(height, 1, constant_values=np.nan)
        cp = np.pad(color, ((1, 1), (1, 1), (0, 0)))
        shifts = [(dr, dc) for dr in range(3) for dc in range(3) if (dr, dc) != (1, 1)]
        hs = np.stack([hp[dr:dr + ny, dc:dc + nx] for dr, dc in shifts])
        cs = np.stack([cp[dr:dr + ny, dc:dc + nx] for dr, dc in shifts])
        ok = np.isfinite(hs)
        count = ok.sum(axis=0)
        fill = empty & (count >= 4)
        if not fill.any():
            break
        safe = np.maximum(count, 1)
        mean_h = np.where(ok, hs, 0.0).sum(axis=0) / safe
        mean_c = (cs * ok[..., None]).sum(axis=0) / safe[..., None]
        height[fill] = mean_h[fill]
        color[fill] = mean_c[fill]
    return {"height": height, "color": np.clip(color, 0, 255).astype(np.uint8), "seen": seen,
            "x_range": [xmin, xmax], "y_range": [ymin, ymax], "resolution_m": res, "nx": nx, "ny": ny}


def cell_of(grid: dict, x: float, y: float) -> tuple[int, int] | None:
    col = int(math.floor((x - grid["x_range"][0]) / grid["resolution_m"]))
    row = grid["ny"] - 1 - int(math.floor((y - grid["y_range"][0]) / grid["resolution_m"]))
    if 0 <= col < grid["nx"] and 0 <= row < grid["ny"]:
        return row, col
    return None


def height_stats(grid: dict) -> dict:
    h = grid["height"][np.isfinite(grid["height"])]
    if h.size == 0:
        return {"seen_fraction": 0.0}
    bins = np.round(h / 0.005).astype(np.int64)
    values, counts = np.unique(bins, return_counts=True)
    return {"min": round(float(h.min()), 4), "median": round(float(np.median(h)), 4),
            "p95": round(float(np.percentile(h, 95)), 4), "max": round(float(h.max()), 4),
            "most_common": round(float(values[np.argmax(counts)] * 0.005), 4),
            "seen_fraction": round(float(h.size / grid["height"].size), 3)}


def query_points(grid: dict, points_world, radius_m: float = QUERY_RADIUS_M) -> list[dict]:
    """Top z at each world (x, y), and the lowest / highest top surface within `radius_m`."""
    if not isinstance(points_world, list) or len(points_world) > 40:
        raise ValueError("points_world must be a list of at most 40 [x, y] pairs")
    res = grid["resolution_m"]
    reach = int(math.ceil(radius_m / res))
    out = []
    for item in points_world:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            raise ValueError(f"point {item} must be [x, y]")
        x, y = float(item[0]), float(item[1])
        entry = {"xy": [round(x, 4), round(y, 4)]}
        cell = cell_of(grid, x, y)
        if cell is None:
            entry["error"] = "outside x_range / y_range"
            out.append(entry)
            continue
        r, c = cell
        top = grid["height"][r, c]
        entry["top_z"] = round(float(top), 4) if np.isfinite(top) else None
        r0, r1, c0, c1 = max(0, r - reach), min(grid["ny"], r + reach + 1), max(0, c - reach), min(grid["nx"], c + reach + 1)
        rr, cc = np.mgrid[r0:r1, c0:c1]
        near = np.hypot((rr - r) * res, (cc - c) * res) <= radius_m + 1e-9
        patch = grid["height"][r0:r1, c0:c1][near]
        patch = patch[np.isfinite(patch)]
        if patch.size == 0:
            entry["error"] = "not seen by the head camera here (occluded or out of view)"
        else:
            entry["lowest_z_2cm"] = round(float(patch.min()), 4)
            entry["highest_z_2cm"] = round(float(patch.max()), 4)
        out.append(entry)
    return out


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def _colormap(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0) * (len(_COLORMAP) - 1)
    i = np.minimum(np.floor(t).astype(np.int64), len(_COLORMAP) - 2)
    f = (t - i)[..., None]
    return (_COLORMAP[i] * (1 - f) + _COLORMAP[i + 1] * f).astype(np.uint8)


def _nice_step(span: float) -> float:
    for step in (0.005, 0.01, 0.02, 0.025, 0.05, 0.1, 0.2, 0.5):
        if span / step <= 8:
            return step
    return 1.0


def colour_z_range(grid: dict, z_range=None) -> tuple[float, float]:
    """Height colour scale: `z_range` when given, else 1st..97th percentile of the seen cells
    (at least 3 cm), so a few tall cells (the robot's own grippers) do not wash out the rest."""
    if z_range is not None:
        return _range(z_range, "z_range")
    h = grid["height"][np.isfinite(grid["height"])]
    lo, hi = (float(np.percentile(h, 1)), float(np.percentile(h, 97))) if h.size else (0.75, 0.8)
    if hi - lo < 0.03:
        hi = lo + 0.03
    return lo, hi


def render_top_down(grid: dict, path: Path, kind: str, title: str, points=None, z_range=None) -> dict:
    """Save the RGB ("rgb") or height ("height") top view with a 5 cm world grid."""
    nx, ny, res = grid["nx"], grid["ny"], grid["resolution_m"]
    xmin, xmax = grid["x_range"]
    ymin, ymax = grid["y_range"]
    seen = np.isfinite(grid["height"])
    legend = {}
    if kind == "rgb":
        cells = grid["color"].copy()
    else:
        zlo, zhi = colour_z_range(grid, z_range)
        legend = {"z_low": zlo, "z_high": zhi}
        cells = _colormap((np.nan_to_num(grid["height"], nan=zlo) - zlo) / (zhi - zlo))
    cells[~seen] = UNSEEN_RGB
    scale = min(8.0, MAP_LONG_SIDE_PX / max(nx, ny))
    mw, mh = max(1, round(nx * scale)), max(1, round(ny * scale))
    left, top, bottom = 64, 30, 44
    right = 130 if kind == "height" else 20
    canvas = Image.new("RGB", (left + mw + right, top + mh + bottom), (255, 255, 255))
    canvas.paste(Image.fromarray(cells).resize((mw, mh), Image.NEAREST), (left, top))
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    draw = ImageDraw.Draw(canvas)
    font, small = _font(14), _font(12)

    def px(x):
        return left + (x - xmin) / (xmax - xmin) * mw

    def py(y):
        return top + (ymax - y) / (ymax - ymin) * mh

    xs = np.arange(math.ceil(xmin / GRID_STEP_M - 1e-9), math.floor(xmax / GRID_STEP_M + 1e-9) + 1) * GRID_STEP_M
    ys = np.arange(math.ceil(ymin / GRID_STEP_M - 1e-9), math.floor(ymax / GRID_STEP_M + 1e-9) + 1) * GRID_STEP_M
    label_every_x = 1 if mw / max(1, len(xs)) >= 44 else 2
    label_every_y = 1 if mh / max(1, len(ys)) >= 18 else 2
    for i, x in enumerate(xs):
        strong = abs(x) < 1e-9
        od.line([(px(x), top), (px(x), top + mh)], fill=(255, 255, 255, 200 if strong else 110), width=2 if strong else 1)
        if round(x / GRID_STEP_M) % label_every_x == 0:
            draw.line([(px(x), top + mh), (px(x), top + mh + 4)], fill=(0, 0, 0))
            draw.text((px(x), top + mh + 6), f"{x:+.2f}".replace("+0.00", "0"), fill=(0, 0, 0), font=small, anchor="mt")
    for y in ys:
        strong = abs(y) < 1e-9
        od.line([(left, py(y)), (left + mw, py(y))], fill=(255, 255, 255, 200 if strong else 110), width=2 if strong else 1)
        if round(y / GRID_STEP_M) % label_every_y == 0:
            draw.line([(left - 4, py(y)), (left, py(y))], fill=(0, 0, 0))
            draw.text((left - 6, py(y)), f"{y:+.2f}".replace("+0.00", "0"), fill=(0, 0, 0), font=small, anchor="rm")
    canvas.paste(overlay, (0, 0), overlay)
    draw = ImageDraw.Draw(canvas)
    draw.text((left + mw / 2, top + mh + 24), "x (m)  ->  +x right", fill=(0, 0, 0), font=small, anchor="mt")
    draw.text((4, top - 4), "y (m)", fill=(0, 0, 0), font=small, anchor="lb")
    draw.text((left, 4), title, fill=(0, 0, 0), font=font)
    # Axis arrows in the lower-left corner of the map.
    ox, oy, length = left + 14, top + mh - 14, 46
    draw.rectangle([ox - 10, oy - length - 22, ox + length + 26, oy + 10], fill=(255, 255, 255))
    draw.line([(ox, oy), (ox + length, oy)], fill=(220, 30, 30), width=3)
    draw.polygon([(ox + length + 8, oy), (ox + length, oy - 5), (ox + length, oy + 5)], fill=(220, 30, 30))
    draw.text((ox + length + 10, oy), "+x", fill=(220, 30, 30), font=small, anchor="lm")
    draw.line([(ox, oy), (ox, oy - length)], fill=(30, 150, 30), width=3)
    draw.polygon([(ox, oy - length - 8), (ox - 5, oy - length), (ox + 5, oy - length)], fill=(30, 150, 30))
    draw.text((ox + 8, oy - length - 6), "+y (away)", fill=(30, 150, 30), font=small, anchor="lm")
    for i, item in enumerate(points or []):
        try:
            x, y = float(item[0]), float(item[1])
        except (TypeError, ValueError, IndexError):
            continue
        if xmin <= x <= xmax and ymin <= y <= ymax:
            cx, cy = px(x), py(y)
            rad = QUERY_RADIUS_M / (xmax - xmin) * mw
            draw.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], outline=(255, 0, 255), width=2)
            draw.line([(cx - 4, cy), (cx + 4, cy)], fill=(255, 0, 255), width=2)
            draw.line([(cx, cy - 4), (cx, cy + 4)], fill=(255, 0, 255), width=2)
            draw.text((cx + rad + 2, cy - rad - 2), str(i), fill=(255, 0, 255), font=font, anchor="lb")
    if legend:
        bx, bw, by0, by1 = left + mw + 16, 22, top + 10, top + min(mh, 420) - 10
        span = legend["z_high"] - legend["z_low"]
        ramp = _colormap(np.linspace(1.0, 0.0, max(2, int(by1 - by0)))[:, None].repeat(bw, axis=1))
        canvas.paste(Image.fromarray(ramp), (int(bx), int(by0)))
        draw.rectangle([bx, by0, bx + bw, by0 + ramp.shape[0]], outline=(0, 0, 0))
        step = _nice_step(span)
        for value in np.arange(math.ceil(legend["z_low"] / step) * step, legend["z_high"] + 1e-9, step):
            yy = by0 + (legend["z_high"] - value) / span * ramp.shape[0]
            draw.line([(bx + bw, yy), (bx + bw + 4, yy)], fill=(0, 0, 0))
            draw.text((bx + bw + 6, yy), f"z {value:.3f}", fill=(0, 0, 0), font=small, anchor="lm")
        draw.text((bx + bw + 6, by0 - 2), "and above", fill=(0, 0, 0), font=small, anchor="lb")
        draw.text((bx, by0 + ramp.shape[0] + 8), "top z (m)", fill=(0, 0, 0), font=small)
        draw.rectangle([bx, by0 + ramp.shape[0] + 28, bx + bw, by0 + ramp.shape[0] + 42], fill=UNSEEN_RGB)
        draw.text((bx + bw + 6, by0 + ramp.shape[0] + 35), "not seen", fill=(0, 0, 0), font=small, anchor="lm")
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)
    return {"path": str(path), "size_px": list(canvas.size), **{k: round(v, 4) for k, v in legend.items()}}


def top_down_map(ctx, session_id: str = "", image_id: str = "latest", x_range: list | None = None,
                 y_range: list | None = None, resolution_m: float = 0.003, points_world: list | None = None,
                 z_range: list | None = None):
    """Top-down (orthographic) view of a head capture on a world-metre grid. No motion, 0 steps.

    The oblique head camera hides the shapes of slots, wells and compartments; this view
    shows them from straight above. Every head depth pixel is placed at its world (x, y),
    keeping the highest surface per cell. Two images are attached: the top-surface colours
    and a colour-coded height map (legend in z metres; table top z ~0.765). In both, +y
    (away from the robot) is up, +x is right, grid lines every 5 cm are labelled in world
    metres (read x, y of a place target off them), dark grey = not seen by the camera.
    image_id: a head capture (default the latest). x_range / y_range: [min, max] world metres
    (default the table area in front, [-0.5, 0.5] x [-0.45, 0.45]). resolution_m: cell size
    (default 0.003). points_world [[x, y], ...]: per point `top_z`, `lowest_z_2cm` and
    `highest_z_2cm` (lowest / highest top surface within 2 cm): a slot or well has lowest
    well below its rim, a boss or object has top_z above its surroundings. Points are drawn
    on the images with their index. z_range [min, max]: height colour scale (default the
    1st..97th percentile; taller cells show as the top colour). Capture with the arms out of
    the area of interest.
    """
    image = str(image_id or "latest")
    try:
        snapshot = _head_snapshot(ctx, {"session_id": session_id, "image_id": image})
        depth, intrinsic, extrinsic = _snapshot_geometry(snapshot)
        x_range = [-0.5, 0.5] if x_range is None else x_range
        y_range = [-0.45, 0.45] if y_range is None else y_range
        grid = build_top_down(depth, snapshot.rgb, intrinsic, extrinsic, x_range, y_range, resolution_m)
        if z_range is not None:
            colour_z_range(grid, z_range)  # validate before any image is written
        queried = query_points(grid, points_world) if points_world else []
        tag = hashlib.sha1(json.dumps([grid["x_range"], grid["y_range"], grid["resolution_m"], points_world],
                                      default=str).encode()).hexdigest()[:8]
        out_dir = Path(snapshot.paths["rgb_array"]).parent / "topdown"
        name = snapshot.image_id
        title = f"{name}  top-down  grid 5 cm  res {grid['resolution_m'] * 1000:g} mm"
        rgb_view = render_top_down(grid, out_dir / f"{name}.topdown_{tag}.rgb.png", "rgb",
                                   title + "  (top-surface colour)", points_world)
        height_view = render_top_down(grid, out_dir / f"{name}.topdown_{tag}.height.png", "height",
                                      title + "  (height)", points_world, z_range)
        result = {"ok": True, "error": None, "image_id": snapshot.image_id,
                  "x_range": grid["x_range"], "y_range": grid["y_range"], "resolution_m": grid["resolution_m"],
                  "grid_size_cells": [grid["nx"], grid["ny"]],
                  "top_down_rgb_path": rgb_view["path"], "top_down_height_path": height_view["path"],
                  "height_colour_z_m": [height_view["z_low"], height_view["z_high"]],
                  "heights_m": height_stats(grid)}
        if queried:
            result["points"] = queried
    except (FileNotFoundError, KeyError, OSError, TypeError, ValueError, IndexError) as exc:
        result = {"ok": False, "error": str(exc), "image_id": image}
    _set_result(ctx, "top_down_map", result)
    yield ctx.world.hold_action()


if __name__ == "__main__":
    from tools.util.cli import run_cli

    run_cli("top_down_map", top_down_map)
