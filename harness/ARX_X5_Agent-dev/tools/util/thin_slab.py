"""Geometry of a thin upright slab (a bread slice, a plate, a book, a tile) from RGB-D.

A slab standing on edge shows its top edge as a long narrow ridge in a depth image.
`head_slab` finds that ridge around a click in a head capture: its direction (the
slab's plane), its center line, length, top height and the nearest neighbours on
either side. `wrist_refine` re-measures the ridge from a wrist capture taken right
above it (the head camera sees the ridge from far and at a slant; centimetre errors
put a finger on the slab instead of beside it).

World frame as everywhere: x right in the head image, y forward, z up (m).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import ndimage

from tools.util.geometry import OPTICAL_TO_USD_AXES

TABLE_Z = 0.765
GRID_M = 0.003


def world_points(depth: Any, intrinsic: Any, extrinsic: Any, *, min_optical_depth: float = 0.0,
                 stride: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """World xyz of every valid depth pixel; also its pixel rows and columns."""
    d = np.asarray(depth, dtype=np.float64)
    if d.ndim == 3:
        d = d[..., 0]
    d = d[::stride, ::stride]
    rows, cols = np.indices(d.shape) * stride
    valid = np.isfinite(d) & (d > max(min_optical_depth, 0.0))
    z = d[valid]
    k = np.asarray(intrinsic, dtype=np.float64).reshape(3, 3)
    t = np.asarray(extrinsic, dtype=np.float64).reshape(4, 4)
    optical = np.stack([(cols[valid] - k[0, 2]) * z / k[0, 0], (rows[valid] - k[1, 2]) * z / k[1, 1], z], axis=1)
    world = (optical * OPTICAL_TO_USD_AXES) @ t[:3, :3].T + t[:3, 3]
    return world, rows[valid], cols[valid]


def click_world(depth: Any, intrinsic: Any, extrinsic: Any, u: float, v: float,
                radius_px: int = 4) -> np.ndarray:
    """World point of the nearest surface within `radius_px` of a 0..1000 click.

    A slab's top edge is one or two pixels wide in a head capture; a click a pixel off
    lands on the table behind it. The nearest surface around the click is the edge."""
    d = np.asarray(depth, dtype=np.float64)
    if d.ndim == 3:
        d = d[..., 0]
    height, width = d.shape
    px = int(round(float(u) / 1000.0 * (width - 1)))
    py = int(round(float(v) / 1000.0 * (height - 1)))
    window = d[max(py - radius_px, 0):py + radius_px + 1, max(px - radius_px, 0):px + radius_px + 1]
    valid = np.isfinite(window) & (window > 0)
    if not np.any(valid):
        raise ValueError(f"no depth around the click ({u}, {v})")
    flat = np.where(valid, window, np.inf)
    row, col = np.unravel_index(np.argmin(flat), flat.shape)
    row += max(py - radius_px, 0)
    col += max(px - radius_px, 0)
    z = d[row, col]
    k = np.asarray(intrinsic, dtype=np.float64).reshape(3, 3)
    t = np.asarray(extrinsic, dtype=np.float64).reshape(4, 4)
    optical = np.array([(col - k[0, 2]) * z / k[0, 0], (row - k[1, 2]) * z / k[1, 1], z])
    return (optical * OPTICAL_TO_USD_AXES) @ t[:3, :3].T + t[:3, 3]


def click_on_height(depth: Any, intrinsic: Any, extrinsic: Any, u: float, v: float,
                    radius_px: int = 12) -> np.ndarray:
    """World point where a 0..1000 click's camera ray meets the height of the nearest
    raised surface around it (a click into an opening too deep for the depth camera)."""
    d = np.asarray(depth, dtype=np.float64)
    if d.ndim == 3:
        d = d[..., 0]
    height, width = d.shape
    near = click_world(depth, intrinsic, extrinsic, u, v, radius_px=radius_px)
    k = np.asarray(intrinsic, dtype=np.float64).reshape(3, 3)
    t = np.asarray(extrinsic, dtype=np.float64).reshape(4, 4)
    px = float(u) / 1000.0 * (width - 1)
    py = float(v) / 1000.0 * (height - 1)
    ray = (np.array([(px - k[0, 2]) / k[0, 0], (py - k[1, 2]) / k[1, 1], 1.0]) * OPTICAL_TO_USD_AXES) @ t[:3, :3].T
    origin = t[:3, 3]
    if abs(ray[2]) < 1e-6:
        return near
    scale = (near[2] - origin[2]) / ray[2]
    return origin + scale * ray


def _component_at(points_xy: np.ndarray, seed_xy: np.ndarray, radius_m: float = 0.015):
    """Points of the connected (3 mm grid, 8-neighbour) blob nearest to seed_xy."""
    origin = points_xy.min(axis=0) - GRID_M
    cells = np.floor((points_xy - origin) / GRID_M).astype(int)
    shape = cells.max(axis=0) + 2
    grid = np.zeros(shape, dtype=bool)
    grid[cells[:, 0], cells[:, 1]] = True
    labels, count = ndimage.label(grid, structure=np.ones((3, 3), dtype=int))
    if count == 0:
        return None
    point_labels = labels[cells[:, 0], cells[:, 1]]
    distance = np.hypot(*(points_xy - seed_xy).T)
    near = distance <= radius_m
    if not np.any(near):
        return None
    chosen = int(np.bincount(point_labels[near]).argmax())
    return point_labels == chosen


def _frame(direction_xy: np.ndarray):
    e = np.asarray(direction_xy, dtype=np.float64)
    e = e / (np.linalg.norm(e) or 1.0)
    if e[1] > 0 or (abs(e[1]) < 1e-9 and e[0] < 0):
        e = -e  # edge direction points toward the robot (-y) by convention
    n = np.array([-e[1], e[0]])
    return e, n


def _ridge_peaks(across: np.ndarray, z: np.ndarray, bin_m: float = 0.002,
                 min_separation_m: float = 0.008, min_dip_m: float = 0.001) -> list[dict[str, float]]:
    """Top edges across a ridge: maxima of the height profile along the slab normal.

    Two slabs standing in contact show one wide ridge whose height dips between their
    rounded tops; each top is one peak. Returns peaks with center `s`, height `z` and
    the span `lo..hi` where the profile stays within 4 mm of that peak."""
    if len(across) == 0:
        return []
    edges = np.arange(across.min() - bin_m, across.max() + 2 * bin_m, bin_m)
    index = np.clip(np.digitize(across, edges) - 1, 0, len(edges) - 2)
    profile = np.full(len(edges) - 1, np.nan)
    for i in np.unique(index):
        profile[i] = np.max(z[index == i])
    filled = np.where(np.isnan(profile), np.nanmin(profile) - 0.05, profile)
    smooth = np.convolve(filled, np.ones(3) / 3.0, mode="same")
    centers = 0.5 * (edges[:-1] + edges[1:])
    candidates = [i for i in range(len(smooth))
                  if not np.isnan(profile[i])
                  and smooth[i] >= smooth[max(i - 1, 0)] and smooth[i] >= smooth[min(i + 1, len(smooth) - 1)]]
    candidates.sort(key=lambda i: -smooth[i])
    peaks: list[dict[str, float]] = []
    for i in candidates:
        if any(abs(centers[i] - p["s"]) < min_separation_m for p in peaks):
            continue
        between_ok = True
        for p in peaks:  # a real second top has a dip between it and the higher one
            lo, hi = sorted((i, p["i"]))
            if filled[lo:hi + 1].min() > min(profile[i], p["z"]) - min_dip_m:
                between_ok = False
        if not between_ok:
            continue
        span = np.where(filled >= profile[i] - 0.004)[0]
        left = i
        while left - 1 in span and left - 1 >= 0:
            left -= 1
        right = i
        while right + 1 in span and right + 1 < len(filled):
            right += 1
        peaks.append({"i": i, "s": float(centers[i]), "z": float(profile[i]), "zs": float(smooth[i]),
                      "lo": float(edges[left]), "hi": float(edges[right + 1])})
    return peaks


def head_slab(world: np.ndarray, click_world: np.ndarray, *, hands_xy: list | None = None,
              region_m: float = 0.12) -> dict[str, Any]:
    """Find the top ridge of the slab under `click_world` (a point on or near its top edge)."""
    p0 = np.asarray(click_world, dtype=np.float64)
    keep = (world[:, 2] > TABLE_Z + 0.02) & (world[:, 2] < TABLE_Z + 0.35)
    keep &= np.hypot(world[:, 0] - p0[0], world[:, 1] - p0[1]) <= region_m
    for hand in hands_xy or []:  # the robot's own hand and fingers are not the slab
        hand = np.asarray(hand, dtype=np.float64)
        if len(hand) >= 3:
            keep &= np.linalg.norm(world[:, :3] - hand[:3], axis=1) > 0.17
        else:
            keep &= np.hypot(world[:, 0] - hand[0], world[:, 1] - hand[1]) > 0.16
    region = world[keep]
    if len(region) < 50:
        raise ValueError("too few depth points around the click (hidden by an arm, or off the table)")
    near_click = region[np.hypot(region[:, 0] - p0[0], region[:, 1] - p0[1]) <= 0.015]
    if len(near_click) < 5:
        raise ValueError("no raised surface within 1.5 cm of the click: click on the slab's top edge")
    top0 = float(np.percentile(near_click[:, 2], 97))
    ridge = region[(region[:, 2] >= top0 - 0.012) & (region[:, 2] <= top0 + 0.015)]
    member = _component_at(ridge[:, :2], p0[:2])
    if member is None or np.count_nonzero(member) < 20:
        raise ValueError("no top edge found at the click: click on the slab's top edge, not its face")
    strip = ridge[member]
    centered = strip[:, :2] - strip[:, :2].mean(axis=0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    e, n = _frame(vt[0])
    along = strip[:, :2] @ e
    across = strip[:, :2] @ n
    width = float(np.percentile(across, 95) - np.percentile(across, 5))
    if width > 0.013:  # two slabs in contact share one ridge: keep the top nearest the click
        peaks = _ridge_peaks(across, strip[:, 2])
        if len(peaks) > 1:
            click_s = float(p0[:2] @ n)
            peak = min(peaks, key=lambda p: abs(p["s"] - click_s))
            own = np.abs(across - peak["s"]) <= 0.0065
            strip, along, across = strip[own], along[own], across[own]
            width = float(np.percentile(across, 95) - np.percentile(across, 5))
    a_lo, a_hi = np.percentile(along, [2, 98])
    length = float(a_hi - a_lo)
    if length < 0.04 or width > 0.035 or length < 2.5 * width:
        raise ValueError(
            f"the raised surface at the click is {length * 100:.1f} cm long and {width * 100:.1f} cm wide: "
            "not the top edge of a thin upright slab (a slab shows a long narrow ridge)")
    a_mid = 0.5 * (a_lo + a_hi)
    s_mid = float(np.median(across))
    center = a_mid * e + s_mid * n
    top_z = float(np.percentile(strip[:, 2], 95))
    # Neighbours: anything tall beside the slab along its length, on either side of its plane.
    others = region[region[:, 2] >= top_z - 0.05]
    rel_a = others[:, :2] @ e - a_mid
    rel_s = others[:, :2] @ n - s_mid
    beside = (np.abs(rel_a) <= length / 2) & (np.abs(rel_s) >= 0.009) & (np.abs(rel_s) <= 0.06)
    positive = rel_s[beside & (rel_s > 0)]
    negative = -rel_s[beside & (rel_s < 0)]

    def nearest(values):
        return round(float(np.percentile(values, 3)), 4) if len(values) >= 15 else None

    return {
        "top_z": round(top_z, 4),
        "edge_center_xy": [round(float(v), 4) for v in center],
        "edge_direction_xy": [round(float(v), 4) for v in e],
        "normal_xy": [round(float(v), 4) for v in n],
        "edge_length_m": round(length, 4),
        "ridge_width_m": round(width, 4),
        "neighbour_plus_normal_m": nearest(positive),
        "neighbour_minus_normal_m": nearest(negative),
    }


def wrist_refine(world: np.ndarray, slab: dict[str, Any], center_xy: Any) -> dict[str, Any] | None:
    """Re-locate the slab's top edge across its plane (and its height) from a wrist capture
    taken above it, and measure how far its neighbours' surfaces are on either side.

    `world` must already exclude the fingers (optical depth > ~0.11 m). Returns the
    corrected center and top, or None when no top edge is seen near the expected place."""
    e = np.asarray(slab["edge_direction_xy"], dtype=np.float64)
    n = np.asarray(slab["normal_xy"], dtype=np.float64)
    c = np.asarray(center_xy, dtype=np.float64)
    top = float(slab["top_z"])
    rel_a = world[:, :2] @ e - c @ e
    rel_s = world[:, :2] @ n - c @ n
    near = (np.abs(rel_a) <= slab["edge_length_m"] / 2) & (np.abs(rel_s) <= 0.04)
    near &= (world[:, 2] >= top - 0.04) & (world[:, 2] <= top + 0.03)
    if np.count_nonzero(near) < 40:
        return None
    peaks = [p for p in _ridge_peaks(rel_s[near], world[near, 2]) if p["z"] >= top - 0.02]
    peaks = [p for p in peaks if abs(p["s"]) <= 0.02]
    if not peaks:
        return None
    peak = min(peaks, key=lambda p: abs(p["s"]))
    shift = peak["s"]
    own = near & (np.abs(rel_s - shift) <= 0.0065)
    ridge_top = float(np.percentile(world[own, 2], 95)) if np.count_nonzero(own) >= 10 else peak["z"]
    # Neighbour surfaces: anything nearly as tall beside this top edge, either side.
    tall = near & (world[:, 2] >= ridge_top - 0.025)
    side = rel_s[tall] - shift
    plus = side[side > 0.0075]
    minus = -side[side < -0.0075]
    nearest = {k: (round(float(np.percentile(v, 2)), 4) if len(v) >= 15 else None)
               for k, v in (("plus", plus), ("minus", minus))}
    corrected = c + shift * n
    return {"shift_across_m": round(float(shift), 4), "ridge_width_m": round(peak["hi"] - peak["lo"], 4),
            "top_z": round(ridge_top, 4), "center_xy": [round(float(v), 4) for v in corrected],
            "neighbour_plus_normal_m": nearest["plus"], "neighbour_minus_normal_m": nearest["minus"]}


def jaw_yaws_deg(normal_xy: Any) -> tuple[float, float]:
    """Fingers-down yaws (hand_pose_over) whose jaw-closing axis lies along the slab normal."""
    n = np.asarray(normal_xy, dtype=np.float64)
    yaw = math.degrees(math.atan2(-n[0], n[1]))
    other = yaw + 180.0 if yaw <= 0 else yaw - 180.0
    return round(yaw, 2), round(other, 2)
