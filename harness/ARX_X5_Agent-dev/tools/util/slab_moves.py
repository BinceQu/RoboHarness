"""Shared moves of the thin-slab tools (pick_thin_slab, hand_over_slab, insert_slab).

A thin slab pinched between the X5 fingertips resists turning about an axis in its own
plane (the pads press on both faces) but pivots easily about the jaw-closing axis and
slips when it is swung hard sideways while hanging. The tools therefore keep the slab
flat (jaw vertical) for every long or fast move, and let it hang (jaw horizontal) only
for short, slow moves along its own plane.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from tools.util.motion_common import _robot_state, hand_axes_world
from tools.util.thin_slab import TABLE_Z, world_points
from tools.util.v2_macros import HAND_ABOVE_GRASP_M

# Fingers horizontal and pointing forward (+y), jaw vertical: hand-local X (fingers) -> +y,
# local Y (jaw) -> +z, local Z -> +x. wxyz quaternion of that rotation matrix.
_FORWARD_JAW_UP = np.array([0.5, 0.5, 0.5, 0.5])


def adjust(ctx, arm: str, **motion):
    """Run the adjust_<arm>_eef_pose_in_head_frame tool inside another tool; returns its result."""
    if arm == "left":
        from tools.adjust_left_eef_pose_in_head_frame import adjust_left_eef_pose_in_head_frame as move
    else:
        from tools.adjust_right_eef_pose_in_head_frame import adjust_right_eef_pose_in_head_frame as move
    yield from move(ctx, **motion)
    return dict(ctx.result or {})


def move_hand(ctx, arm: str, delta, *, speed: str = "hold", max_steps: int = 160):
    """Translate the hand by a world delta keeping its orientation, at a SPEEDS profile, stopping
    if the held object drops. A flat slab (jaw vertical) swings about that vertical jaw axis when
    the hand is jerked sideways: carry it at "hold" speed."""
    from tools.util.v2_macros import servo_to, stage_report

    start = np.asarray(ctx.world.eef_pose_list(arm), dtype=np.float64)
    target = start.copy()
    target[:3] += np.asarray(delta, dtype=np.float64)
    tracking = yield from servo_to(ctx, arm, target, max_steps=max_steps, pos_tol=0.004, ori_tol_deg=4.0,
                                   speed=speed, abort_if_dropped=True)
    report = stage_report("move", tracking, start, ctx, arm)
    report["action_steps"] = report["steps"]
    if not (tracking["converged"] or tracking["position_error_m"] <= 0.01):
        report["error"] = f"stopped {tracking['position_error_m'] * 100:.1f} cm short ({report['stop_reason']})"
    return report


def preshape(ctx, arm: str, aperture: float, max_steps: int = 15):
    """Command a partial gripper opening while holding the arm still."""
    hold = {f"{arm}_arm": list(ctx.world.arm_qpos_list(arm))}
    steps = 0
    for steps in range(1, max_steps + 1):
        yield ctx.world.make_joint_action(**hold, **{f"{arm}_gripper": aperture})
        if abs(float(ctx.world.gripper_qpos_list(arm)[0]) - aperture) < 0.05 and steps >= 3:
            break
    return {"stage": f"{arm}_open_{aperture}", "steps": steps,
            "aperture": round(float(ctx.world.gripper_qpos_list(arm)[0]), 3)}


def axes(ctx, arm: str) -> dict[str, np.ndarray]:
    pose = np.asarray(ctx.world.eef_pose_list(arm), dtype=np.float64)
    a = hand_axes_world(pose)
    return {"hand": pose, "fingers": np.asarray(a["fingers"], dtype=np.float64),
            "jaw": np.asarray(a["jaw"], dtype=np.float64)}


def pads(ctx, arm: str) -> np.ndarray:
    a = axes(ctx, arm)
    return a["hand"][:3] + HAND_ABOVE_GRASP_M * a["fingers"]


def head_world(ctx, session_id: str):
    """A fresh head capture (0 steps) as world points; also its image id."""
    camera = ctx.world._official_adapter.camera("head")
    snapshot = ctx.snapshots.save(session_id=str(session_id), role="head", camera=camera, robot=_robot_state(ctx))
    world, _, _ = world_points(snapshot.depth, snapshot.intrinsic_matrix, snapshot.extrinsic_matrix, stride=1)
    return world, snapshot.image_id


def flat_slab_far_edge(world: np.ndarray, pad: np.ndarray, sign: float) -> dict[str, Any] | None:
    """The far edge of a flat slab held at `pad` and reaching toward x*sign: a line fitted to
    the farthest slab point of every 5 mm strip across, its direction, middle and height.

    The slab may sit turned in the giver's fingers; the receiver must take the middle of the
    REAL edge along its REAL direction, or the slab hangs from a corner later."""
    rel_x = (world[:, 0] - pad[0]) * sign
    # Beyond the giver's fingertips (3.8 cm past the pads) only the slab remains.
    sel = (rel_x > 0.045) & (rel_x < 0.18) & (np.abs(world[:, 1] - pad[1]) < 0.10)
    sel &= np.abs(world[:, 2] - pad[2]) < 0.025
    if np.count_nonzero(sel) < 80:
        return None
    pts = world[sel]
    reach_all = (pts[:, 0] - pad[0]) * sign
    edges = np.arange(pts[:, 1].min(), pts[:, 1].max() + 0.005, 0.005)
    ys, xs = [], []
    for lo in edges:
        strip = (pts[:, 1] >= lo) & (pts[:, 1] < lo + 0.005)
        if np.count_nonzero(strip) >= 4:
            ys.append(lo + 0.0025)
            xs.append(float(np.percentile(reach_all[strip], 97)))
    if len(ys) < 6:
        return None
    ys, xs = np.asarray(ys), np.asarray(xs)
    # The rounded corners fall short of the edge line: fit the middle 70 % of the strips.
    keep = xs >= np.percentile(xs, 30)
    slope, intercept = np.polyfit(ys[keep], xs[keep], 1)
    y_lo, y_hi = float(ys[keep].min()), float(ys[keep].max())
    y_mid = 0.5 * (y_lo + y_hi)
    reach = float(slope * y_mid + intercept)
    direction = np.array([sign * slope, 1.0]) / math.hypot(slope, 1.0)  # along the edge, toward +y
    band = pts[np.abs(reach_all - (slope * pts[:, 1] + intercept)) < 0.015]
    return {"edge_x": round(float(pad[0] + sign * reach), 4), "reach_m": round(reach, 4),
            "y_center": round(y_mid, 4), "y_span_m": round(y_hi - y_lo, 4),
            "edge_direction_xy": [round(float(v), 4) for v in direction],
            "edge_turn_deg": round(math.degrees(math.atan2(-direction[0], direction[1])), 2),
            "top_z": round(float(np.percentile(band[:, 2], 80)) if len(band) else float(np.percentile(pts[:, 2], 80)), 4)}


def forward_jaw_up_pose(pad_xyz: Any, turn_deg: float = 0.0) -> np.ndarray:
    """Hand pose whose pad center is pad_xyz with fingers forward (+y, turned turn_deg CCW
    about vertical) and the jaw vertical."""
    from tools.util.geometry import quaternion_multiply

    p = np.asarray(pad_xyz, dtype=np.float64)
    half = math.radians(turn_deg) / 2.0
    quat = quaternion_multiply(np.array([math.cos(half), 0.0, 0.0, math.sin(half)]), _FORWARD_JAW_UP)
    fingers = np.array([-math.sin(math.radians(turn_deg)), math.cos(math.radians(turn_deg)), 0.0])
    return np.concatenate([p - HAND_ABOVE_GRASP_M * fingers, quat])


def slot_from_depth(world: np.ndarray, click_xyz: Any) -> dict[str, Any]:
    """A long narrow opening in a raised top surface (a toaster slot, a rack slot) at a click.

    The rim is the highest surface around the click; the opening is the connected region
    around the click lying well below the rim or unseen (too deep for the camera)."""
    from scipy import ndimage

    c = np.asarray(click_xyz, dtype=np.float64)
    near = world[(np.hypot(world[:, 0] - c[0], world[:, 1] - c[1]) <= 0.18)
                 & (world[:, 2] > TABLE_Z + 0.03) & (world[:, 2] < TABLE_Z + 0.45)]
    if len(near) < 200:
        raise ValueError("too few depth points around the click: click inside the slot opening")
    rim = float(np.percentile(near[:, 2], 90))
    grid = 0.003
    origin = c[:2] - 0.18
    size = int(round(0.36 / grid))
    cells = np.floor((near[:, :2] - origin) / grid).astype(int)
    keep = np.all((cells >= 0) & (cells < size), axis=1)
    top = np.full((size, size), np.nan)
    np.fmax.at(top, (cells[keep, 0], cells[keep, 1]), near[keep, 2])
    surface = np.nan_to_num(top, nan=-1.0) >= rim - 0.025  # dividers between slots sit ~2 cm lower
    surface = ndimage.binary_closing(surface, iterations=2)  # far surfaces are sampled sparsely
    opening = ~surface
    labels, _ = ndimage.label(opening)
    ci = np.floor((c[:2] - origin) / grid).astype(int)
    label = labels[ci[0], ci[1]]
    snapped_m = 0.0
    if label == 0:
        # A slot is only 2-4 cm wide: a click a few pixels off lands on the rim. Take the
        # opening nearest to the click within 3 cm.
        edge = set(np.unique(np.r_[labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]]).tolist())
        cells = np.argwhere((labels > 0) & ~np.isin(labels, list(edge)))  # enclosed openings only
        if len(cells):
            dist = np.hypot(*(cells - ci).T) * grid
            k = int(np.argmin(dist))
            if dist[k] <= 0.03:
                label = labels[tuple(cells[k])]
                snapped_m = float(dist[k])
    if label == 0:
        raise ValueError("the click is on the rim, not inside an opening, and no opening is within 3 cm: "
                         "click inside the slot")
    mask = labels == label
    if mask[0, :].any() or mask[-1, :].any() or mask[:, 0].any() or mask[:, -1].any():
        raise ValueError("the clicked opening is not enclosed by a rim within 18 cm: click inside the slot")
    ij = np.argwhere(mask)
    xy = origin + (ij + 0.5) * grid
    center = xy.mean(axis=0)
    _, _, vt = np.linalg.svd(xy - center, full_matrices=False)
    axis = vt[0] / np.linalg.norm(vt[0])
    if axis[1] < 0:
        axis = -axis
    along = (xy - center) @ axis
    across = (xy - center) @ np.array([-axis[1], axis[0]])
    length = float(np.percentile(along, 99) - np.percentile(along, 1))
    width = float(np.percentile(across, 99) - np.percentile(across, 1))
    if not (0.012 <= width <= 0.07 and 0.05 <= length <= 0.25 and length >= 1.8 * width):
        raise ValueError(f"the opening at the click is {length * 100:.1f} x {width * 100:.1f} cm: "
                         "not a long narrow slot")
    return {"center_xy": [round(float(v), 4) for v in center], "axis_xy": [round(float(v), 4) for v in axis],
            "length_m": round(length, 4), "width_m": round(width, 4), "rim_z": round(rim, 4),
            "click_snapped_m": round(snapped_m, 4)}


def yaw_to_align(direction_xy: Any, target_xy: Any) -> float:
    """Smallest world yaw (deg, CCW) turning a line along direction_xy onto the line target_xy."""
    a = math.degrees(math.atan2(direction_xy[1], direction_xy[0]))
    b = math.degrees(math.atan2(target_xy[1], target_xy[0]))
    d = (b - a + 90.0) % 180.0 - 90.0
    return round(d, 2)
