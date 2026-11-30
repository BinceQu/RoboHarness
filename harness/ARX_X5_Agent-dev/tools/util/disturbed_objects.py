"""Report objects a motion moved that the robot was not holding.

A motion tool reports whether the hand reached its target, not what the arm
hit on the way: a dragged or toppled object went unreported (Qwen 11-02/03:
an open gripper straddling a toy dragged it on the first plan execution, a
sideways adjust sent a brick 35 cm, a fingers-forward move toppled a bottle).

The check compares the head depth just before and just after the motion
(both from the evaluator's public observation, no extra steps):

* changed pixel: both depths valid, |depth change| > CHANGE_M, and the surface
  above the table in either frame;
* not the robot: both arms' collision hulls (observed joints, both frames,
  dilated) are removed;
* not the held object: for an arm holding something, pixels near its pinch
  point (before frame at the start, after frame at the end), and pixels that
  moved rigidly with the hand;
* caused by the robot: the change lies within REACH_M of the arm surface
  swept along the motion (so a conveyor or a demonstrator is not reported).

Changed pixels are clustered; each cluster above MIN_AREA_M2 is reported with
where the surface disappeared (``was_at_xy``) and where it appeared
(``now_at_xy``). The report never changes ok/error.
"""

from __future__ import annotations

from functools import lru_cache
import math
import time
from typing import Any, Iterable, Mapping

import numpy as np

from tools.util.geometry import OPTICAL_TO_USD_AXES
from tools.util import x5_self_collision as robot_model
from tools.util.x5_grasp_geometry import x5_gripper_joint_position_m
from tools.util.x5_kinematics import (
    invert_transform,
    pose_to_transform,
    x5_forward_kinematics,
)

TABLE_Z = 0.765               # = v2_macros.TABLE_Z (not imported: v2_macros imports motion_common)
ABOVE_TABLE_M = 0.01          # a changed surface must be this far above the table in one frame
CHANGE_M = 0.02               # depth change that counts
DEPTH_MIN_M, DEPTH_MAX_M = 0.1, 3.0
ROBOT_DILATE_PX = 5           # hull silhouette padding (depth edges, finger pads)
HELD_RADIUS_M = 0.12          # around the pinch point of a holding arm
HELD_RIGID_RANGE_M = 0.45     # rigid-with-the-hand test reaches this far from the pinch point
HELD_MATCH_M = 0.025
PINCH_FROM_HAND_M = 0.12      # = motion_common.PINCH_FROM_HAND_M
REACH_M = 0.06                # a change this close to the swept arm surface was caused by it
MIN_AREA_M2 = 6e-4            # 6 cm^2 of changed surface (a 2.5 cm cube face is 6.25 cm^2)
MIN_PIXELS = 25
PAIR_RANGE_M = 0.6            # a lone "disappeared" and a lone "appeared" cluster are one object
MOVED_JOINT_RAD = 0.003
MAX_REPORTED = 4
GRIPPER_HOLDING_MIN = 0.01    # = motion_constants.GRIPPER_HOLDING_MIN


def _finger_axis(quat_wxyz) -> np.ndarray:
    """Unit world direction of the finger axis, the hand's local x (as motion_common._finger_axis)."""
    w, x, y, z = (float(v) for v in quat_wxyz)
    return np.array([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)])


def pinch_point(pose: Mapping[str, Any]) -> np.ndarray:
    pos = np.asarray(pose["pos"], dtype=np.float64)[:3]
    return pos + _finger_axis(pose["quat"]) * PINCH_FROM_HAND_M


def make_frame(camera: Mapping[str, Any], robot: Mapping[str, Any], holding: Mapping[str, bool]) -> dict:
    """One head capture: depth, camera matrices, the arm state and which arms hold something."""
    return {
        "depth": np.asarray(camera["depth"], dtype=np.float32),
        "intrinsic": np.asarray(camera["intrinsic_matrix"], dtype=np.float64).reshape(3, 3),
        "extrinsic": np.asarray(camera["extrinsic_matrix"], dtype=np.float64).reshape(4, 4),
        "robot": {
            key: robot[key]
            for arm in ("left", "right")
            for key in (f"arm_{arm}_qpos", f"eef_{arm}", f"gripper_{arm}_qpos")
        },
        "holding": {arm: bool(holding.get(arm)) for arm in ("left", "right")},
    }


def world_frame(world) -> dict:
    """The current head frame from the evaluator's latest observation (no action)."""
    camera = world._official_adapter.camera("head", require_depth=True)
    robot, holding = {}, {}
    for arm in ("left", "right"):
        robot[f"arm_{arm}_qpos"] = world.arm_qpos_list(arm)
        robot[f"eef_{arm}"] = world.eef_pose(arm)
        robot[f"gripper_{arm}_qpos"] = world.gripper_qpos_list(arm)
        latch = world.gripper_command_latch(arm)
        holding[arm] = bool(latch is not None and float(latch) < 0.5
                            and float(robot[f"gripper_{arm}_qpos"][0]) > GRIPPER_HOLDING_MIN)
    return make_frame(camera, robot, holding)


def world_arm_q(world) -> dict[str, np.ndarray]:
    return {arm: np.asarray(world.arm_qpos_list(arm), dtype=np.float64) for arm in ("left", "right")}


# ---------------------------------------------------------------- geometry
def _unproject(depth, k, e):
    h, w = depth.shape
    v, u = np.mgrid[0:h, 0:w]
    z = depth.astype(np.float64)
    optical = np.stack(((u - k[0, 2]) * z / k[0, 0], (v - k[1, 2]) * z / k[1, 1], z), axis=-1)
    return (optical * OPTICAL_TO_USD_AXES) @ e[:3, :3].T + e[:3, 3]


def _project(points, k, e):
    """World points -> (u, v, optical depth)."""
    cam = (np.asarray(points, dtype=np.float64) - e[:3, 3]) @ e[:3, :3]
    z = -cam[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = k[0, 0] * cam[:, 0] / z + k[0, 2]
        v = -k[1, 1] * cam[:, 1] / z + k[1, 2]
    return u, v, z


def _arm_base(robot, arm):
    q = np.asarray(robot[f"arm_{arm}_qpos"], dtype=np.float64)
    pose = robot[f"eef_{arm}"]
    return pose_to_transform(np.r_[pose["pos"], pose["quat"]]) @ invert_transform(x5_forward_kinematics(q))


def _fingers(robot, arm):
    return x5_gripper_joint_position_m(np.asarray(robot[f"gripper_{arm}_qpos"]).reshape(-1))


@lru_cache(maxsize=1)
def _hulls():
    metadata, vertices, _pairs = robot_model.robot_asset()
    return [(c["body"], np.asarray(vertices[c["key"]])) for c in metadata["colliders"]]


@lru_cache(maxsize=1)
def _surface_samples():
    """Collider hull vertices plus face-interior samples (<= ~2 cm apart) per body."""
    out = {}
    for body, v in _hulls():
        pts = [v]
        try:
            from scipy.spatial import ConvexHull

            hull = ConvexHull(v)
            for simplex in hull.simplices:
                a, b, c = v[simplex]
                n = int(min(8, max(1, math.ceil(max(np.linalg.norm(b - a), np.linalg.norm(c - a)) / 0.02))))
                s, t = np.meshgrid(np.linspace(0, 1, n + 1), np.linspace(0, 1, n + 1))
                keep = (s + t) <= 1.0
                pts.append(a + np.outer(s[keep], b - a) + np.outer(t[keep], c - a))
        except Exception:  # pragma: no cover - degenerate hull: vertices only
            pass
        p = np.concatenate(pts)
        cells = np.unique(np.floor(p / 0.015).astype(np.int64), axis=0, return_index=True)[1]
        out.setdefault(body, []).append(p[np.sort(cells)])
    return {body: np.concatenate(parts) for body, parts in out.items()}


def robot_pixel_mask(frame) -> np.ndarray:
    """Pixels covered by either arm's collision hulls (observed joints and fingers)."""
    import cv2

    depth = frame["depth"]
    h, w = depth.shape
    mask = np.zeros((h, w), dtype=np.uint8)
    k, e = frame["intrinsic"], frame["extrinsic"]
    for arm in ("left", "right"):
        robot = frame["robot"]
        base = _arm_base(robot, arm)
        transforms = robot_model.link_transforms(robot[f"arm_{arm}_qpos"], _fingers(robot, arm))
        for body, v in _hulls():
            t = base @ transforms[body]
            u, vv, z = _project(v @ t[:3, :3].T + t[:3, 3], k, e)
            if not np.all(z > 0.02):
                continue
            pts = np.stack((u, vv), axis=1)
            if not np.all(np.isfinite(pts)) or np.abs(pts).max() > 1e5:
                continue
            hull = cv2.convexHull(np.rint(pts).astype(np.int32))
            cv2.fillConvexPoly(mask, hull, 1)
    if ROBOT_DILATE_PX > 0:
        mask = cv2.dilate(mask, np.ones((2 * ROBOT_DILATE_PX + 1,) * 2, np.uint8))
    return mask.astype(bool)


def _densify(qs: list[np.ndarray], step=0.05, cap=48) -> list[np.ndarray]:
    out = [qs[0]]
    for a, b in zip(qs[:-1], qs[1:]):
        n = int(math.ceil(float(np.max(np.abs(b - a))) / step))
        out.extend(a + (b - a) * (i / n) for i in range(1, n + 1))
    if len(out) > cap:
        out = [out[i] for i in np.linspace(0, len(out) - 1, cap).round().astype(int)]
    return out


def swept_points(before, after, path: Iterable[Mapping[str, Any]] | None = None) -> np.ndarray:
    """Arm surface samples along the motion (recorded joint states, densified; else start->end)."""
    samples = _surface_samples()
    pts = []
    for arm in ("left", "right"):
        q0 = np.asarray(before["robot"][f"arm_{arm}_qpos"], dtype=np.float64)
        q1 = np.asarray(after["robot"][f"arm_{arm}_qpos"], dtype=np.float64)
        f0, f1 = _fingers(before["robot"], arm), _fingers(after["robot"], arm)
        qs = [q0, *[np.asarray(p[arm], dtype=np.float64) for p in (path or []) if arm in p], q1]
        moved = max(float(np.max(np.abs(q - q0))) for q in qs) > MOVED_JOINT_RAD or abs(f1 - f0) > 1e-3
        if not moved:
            continue
        base = _arm_base(before["robot"], arm)
        dense = _densify(qs)
        for i, q in enumerate(dense):
            fingers = f0 + (f1 - f0) * (i / max(1, len(dense) - 1))
            transforms = robot_model.link_transforms(q, fingers)
            for body, p in samples.items():
                if body == "base_link":
                    continue
                t = base @ transforms[body]
                pts.append(p @ t[:3, :3].T + t[:3, 3])
    return np.concatenate(pts) if pts else np.zeros((0, 3))


def _near(points: np.ndarray, cloud: np.ndarray, radius: float) -> np.ndarray:
    """Per point: is any cloud point within radius."""
    if not len(points) or not len(cloud):
        return np.zeros(len(points), dtype=bool)
    lo, hi = points.min(axis=0) - radius, points.max(axis=0) + radius
    cloud = cloud[np.all((cloud >= lo) & (cloud <= hi), axis=1)]
    if not len(cloud):
        return np.zeros(len(points), dtype=bool)
    from scipy.spatial import cKDTree

    d, _ = cKDTree(cloud).query(points, k=1, distance_upper_bound=radius)
    return np.isfinite(d)


# ---------------------------------------------------------------- report
def _held_mask(before, after, p0, p1, valid0, valid1, changed):
    """Changed pixels explained by an object moving with a holding hand."""
    held = np.zeros_like(changed)
    k0, e0 = before["intrinsic"], before["extrinsic"]
    k1, e1 = after["intrinsic"], after["extrinsic"]
    d0, d1 = before["depth"], after["depth"]
    h, w = d0.shape
    for arm in ("left", "right"):
        if not (before["holding"][arm] or after["holding"][arm]):
            continue
        s, t = pinch_point(before["robot"][f"eef_{arm}"]), pinch_point(after["robot"][f"eef_{arm}"])
        r0 = np.linalg.norm(p0 - s, axis=-1)
        r1 = np.linalg.norm(p1 - t, axis=-1)
        held |= changed & ((valid0 & (r0 < HELD_RADIUS_M)) | (valid1 & (r1 < HELD_RADIUS_M)))
        # Rigid with the hand: a before point carried by the hand motion lands on the after surface
        # (or vice versa). Covers a long held object reaching past the pinch radius.
        t0 = pose_to_transform(np.r_[before["robot"][f"eef_{arm}"]["pos"], before["robot"][f"eef_{arm}"]["quat"]])
        t1 = pose_to_transform(np.r_[after["robot"][f"eef_{arm}"]["pos"], after["robot"][f"eef_{arm}"]["quat"]])
        motion = t1 @ invert_transform(t0)
        for points, radius, m, (k, e, depth) in (
            (p0, r0, motion, (k1, e1, d1)),
            (p1, r1, invert_transform(motion), (k0, e0, d0)),
        ):
            sel = changed & ~held & (radius < HELD_RIGID_RANGE_M)
            if not sel.any():
                continue
            idx = np.flatnonzero(sel)
            moved = points.reshape(-1, 3)[idx] @ m[:3, :3].T + m[:3, 3]
            u, v, z = _project(moved, k, e)
            ok = np.isfinite(u) & np.isfinite(v) & (z > 0)
            ui = np.clip(np.rint(np.nan_to_num(u)).astype(int), 0, w - 1)
            vi = np.clip(np.rint(np.nan_to_num(v)).astype(int), 0, h - 1)
            inside = ok & (u >= 0) & (u <= w - 1) & (v >= 0) & (v <= h - 1)
            match = inside & (np.abs(depth[vi, ui] - z) < HELD_MATCH_M)
            held.reshape(-1)[idx[match]] = True
    return held


def disturbed_object_report(
    before: Mapping[str, Any],
    after: Mapping[str, Any],
    path: Iterable[Mapping[str, Any]] | None = None,
    debug: dict | None = None,
) -> dict[str, Any]:
    """Compare two head frames; return {"disturbed_objects": [...], "warning": str|None, "audit": {...}}."""
    import cv2

    started = time.monotonic()
    d0, d1 = before["depth"], after["depth"]
    if d0.shape != d1.shape:
        raise ValueError("head depth shape changed")
    if not (np.allclose(before["extrinsic"], after["extrinsic"], atol=1e-4)
            and np.allclose(before["intrinsic"], after["intrinsic"], atol=1e-3)):
        return {"disturbed_objects": [], "warning": None, "audit": {"skipped": "head camera moved"}}
    valid0 = np.isfinite(d0) & (d0 > DEPTH_MIN_M) & (d0 < DEPTH_MAX_M)
    valid1 = np.isfinite(d1) & (d1 > DEPTH_MIN_M) & (d1 < DEPTH_MAX_M)
    both = valid0 & valid1
    delta = np.where(both, d1.astype(np.float64) - d0, 0.0)
    rough = both & (np.abs(delta) > CHANGE_M)
    audit: dict[str, Any] = {"changed_pixels": int(rough.sum())}
    if not rough.any():
        audit["elapsed_s"] = round(time.monotonic() - started, 3)
        return {"disturbed_objects": [], "warning": None, "audit": audit}
    p0 = _unproject(np.where(valid0, d0, 0), before["intrinsic"], before["extrinsic"])
    p1 = _unproject(np.where(valid1, d1, 0), after["intrinsic"], after["extrinsic"])
    above = (p0[..., 2] > TABLE_Z + ABOVE_TABLE_M) | (p1[..., 2] > TABLE_Z + ABOVE_TABLE_M)
    changed = rough & above
    robot = robot_pixel_mask(before) | robot_pixel_mask(after)
    changed &= ~robot
    held = _held_mask(before, after, p0, p1, valid0, valid1, changed)
    changed &= ~held
    # Speckle and one-pixel depth-edge lines are not objects.
    changed = cv2.morphologyEx(changed.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
    audit.update(robot_pixels=int(robot.sum()), held_pixels=int(held.sum()), object_pixels=int(changed.sum()))
    if debug is not None:
        debug.update(changed=changed, robot=robot, held=held)
    clusters = []
    if changed.any():
        count, labels = cv2.connectedComponents(
            cv2.dilate(changed.astype(np.uint8), np.ones((5, 5), np.uint8)), connectivity=8)
        labels = np.where(changed, labels, 0)
        fx, fy = before["intrinsic"][0, 0], before["intrinsic"][1, 1]
        area_px = np.maximum(d0, d1).astype(np.float64) ** 2 / (fx * fy)
        flat = labels.reshape(-1)
        order = np.argsort(flat, kind="stable")
        bounds = np.searchsorted(flat[order], np.arange(1, count + 1))
        for label in range(1, count):
            idx = order[bounds[label - 1]:bounds[label]]
            if len(idx) < MIN_PIXELS:
                continue
            area = float(area_px.reshape(-1)[idx].sum())
            if area < MIN_AREA_M2:
                continue
            dd = delta.reshape(-1)[idx]
            gone, came = idx[dd > 0], idx[dd < 0]   # surface moved away / came closer to the camera
            g = p0.reshape(-1, 3)[gone]
            c = p1.reshape(-1, 3)[came]
            g = g[g[:, 2] > TABLE_Z + ABOVE_TABLE_M] if len(g) else g
            c = c[c[:, 2] > TABLE_Z + ABOVE_TABLE_M] if len(c) else c
            clusters.append({
                "pixels": int(len(idx)), "area_m2": area,
                "gone": g if len(g) >= max(8, 0.15 * len(idx)) else np.zeros((0, 3)),
                "came": c if len(c) >= max(8, 0.15 * len(idx)) else np.zeros((0, 3)),
            })
    audit["clusters"] = len(clusters)
    if clusters:
        swept = swept_points(before, after, path)
        audit["swept_points"] = int(len(swept))
        for cl in clusters:
            pts = np.concatenate([cl["gone"], cl["came"]])
            sub = pts[:: max(1, len(pts) // 400)]
            cl["touched"] = bool(_near(sub, swept, REACH_M).any())
    # Pair a lone "disappeared" cluster with the nearest lone "appeared" one (an object that slid away).
    lone_gone = [c for c in clusters if len(c["gone"]) and not len(c["came"])]
    lone_came = [c for c in clusters if len(c["came"]) and not len(c["gone"])]
    for g in sorted(lone_gone, key=lambda c: -c["pixels"]):
        gxy = np.median(g["gone"][:, :2], axis=0)
        best, best_d = None, PAIR_RANGE_M
        for c in lone_came:
            if c.get("paired"):
                continue
            d = float(np.linalg.norm(np.median(c["came"][:, :2], axis=0) - gxy))
            if d < best_d:
                best, best_d = c, d
        if best is not None:
            best["paired"] = True
            g["came"], g["pixels"], g["area_m2"] = best["came"], g["pixels"] + best["pixels"], g["area_m2"] + best["area_m2"]
            g["touched"] = g.get("touched") or best.get("touched")
    reports = []
    for cl in clusters:
        if cl.get("paired") or not cl.get("touched"):
            continue
        g, c = cl["gone"], cl["came"]
        if not len(g) and not len(c):
            continue
        was = None if not len(g) else [round(float(x), 3) for x in np.median(g[:, :2], axis=0)]
        now = None if not len(c) else [round(float(x), 3) for x in np.median(c[:, :2], axis=0)]
        height = None
        if len(g) and len(c):
            height = round(float(np.percentile(c[:, 2], 95) - np.percentile(g[:, 2], 95)), 3)
        reports.append({"was_at_xy": was, "now_at_xy": now, "height_change_m": height,
                        "pixels": int(cl["pixels"]), "_area": cl["area_m2"]})
    audit["untouched_clusters"] = sum(1 for c in clusters if not c.get("paired") and not c.get("touched"))
    reports.sort(key=lambda r: -r["_area"])
    reports = reports[:MAX_REPORTED]
    for r in reports:
        r["area_cm2"] = round(r.pop("_area") * 1e4, 1)
    warning = None
    if reports:
        where = "; ".join(
            f"({r['was_at_xy'][0]:.2f}, {r['was_at_xy'][1]:.2f})" if r["was_at_xy"] else
            f"now at ({r['now_at_xy'][0]:.2f}, {r['now_at_xy'][1]:.2f})" for r in reports)
        warning = (f"something not held moved/fell during this motion at {where}: "
                   "check a head image before relying on the old positions")
    audit["elapsed_s"] = round(time.monotonic() - started, 3)
    return {"disturbed_objects": reports, "warning": warning, "audit": audit}
