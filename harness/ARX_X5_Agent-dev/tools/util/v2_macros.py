"""Shared pieces of the ARX_X5_V2 macro tools (measure, reach, carry, push).

These replace the helpers agents wrote themselves in the 10-14/15 runs:
pixel -> world back-projection, "can this arm reach there", and lift -> move ->
lower sequences built from single adjust calls. Motion uses the same bounded
Cartesian servo as adjust_*_eef_pose_in_head_frame, at the SPEEDS profiles below.

Frames: world = robodojo_env (x right in the head image, y forward, z up), the
frame of every pose in observations. The "hand" pose is the reported EEF pose;
with the fingers pointing down it sits HAND_ABOVE_GRASP_M above the point
between the finger pads (measured from planner output: 0.1191-0.1197 m).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from tools.util.geometry import OPTICAL_TO_USD_AXES, quaternion_multiply
from tools.util.motion_common import _drive_eef_target
from tools.util.motion_constants import (
    EEF_ADJUST_MAX_CARTESIAN_STEP_M,
    EEF_ADJUST_MAX_JOINT_DELTA_PER_ACTION,
    EEF_ADJUST_MAX_ORIENTATION_STEP_DEG,
    X5_SHOULDERS,
)
from tools.util.x5_kinematics import solve_calibrated_x5_ik

HAND_ABOVE_GRASP_M = 0.12
# The fingertips reach this far below the grasp center (fingers down): a lowering
# hand stopped by the table at grasp-center z = 0.8026 with the table at 0.765.
FINGERTIP_BELOW_GRASP_M = 0.038
TABLE_Z = 0.765

# Motion speeds per step: "free" moves an empty hand above the table, "hold" carries
# an object (slow enough that bowls do not slip), "precise" approaches contact.
SPEEDS = {
    # The X5 joints follow ~0.2 rad/step (joint_command); 0.07 made empty-hand approaches cost
    # 40-50 steps (make_kong self-test 11-01: a 37 cm approach took 51 steps).
    "free": {"cart_m": 0.05, "ori_deg": 10.0, "joint_rad": 0.15},
    "hold": {"cart_m": 0.025, "ori_deg": 5.0, "joint_rad": 0.07},  # 0.04 rad: a 0.66 m carry took 89 steps
    "precise": {"cart_m": EEF_ADJUST_MAX_CARTESIAN_STEP_M, "ori_deg": EEF_ADJUST_MAX_ORIENTATION_STEP_DEG,
                "joint_rad": EEF_ADJUST_MAX_JOINT_DELTA_PER_ACTION},
}
# Fingers straight down, yaw 0: rotation of +90 deg about world y (wxyz).
_FINGERS_DOWN = np.array([math.sqrt(0.5), 0.0, math.sqrt(0.5), 0.0])
# Fingers-down grasp postures from planner output (10-15 runs), used as IK seeds.
_GRASP_SEEDS = (
    np.array([-0.18, 1.88, 1.27, -0.96, 0.0, 1.39]),
    np.array([0.02, 2.18, 1.71, -1.10, 0.0, -1.55]),
)


def fingers_down_quat(yaw_deg: float) -> np.ndarray:
    """Fingers pointing down, rotated by yaw about world z (wxyz)."""
    half = math.radians(yaw_deg) / 2.0
    return quaternion_multiply(np.array([math.cos(half), 0.0, 0.0, math.sin(half)]), _FINGERS_DOWN)


def hand_pose_over(point: Any, yaw_deg: float, height_above_point_m: float = 0.0) -> np.ndarray:
    """Hand pose that puts the grasp center (fingers down) at point + height."""
    p = np.asarray(point, dtype=np.float64)
    pos = p + np.array([0.0, 0.0, HAND_ABOVE_GRASP_M + float(height_above_point_m)])
    return np.concatenate([pos, fingers_down_quat(yaw_deg)])


def ik_reach(ctx, arm: str, pose: Any) -> dict[str, Any]:
    """Can `arm` put its hand at `pose`? Policy-local IK from the current joints."""
    q = np.asarray(ctx.world.arm_qpos_list(arm), dtype=np.float64)
    current = np.asarray(ctx.world.eef_pose_list(arm), dtype=np.float64)
    target = np.asarray(pose, dtype=np.float64)
    # Local IK from one seed misses far targets; also seed from typical grasp postures.
    solutions = [solve_calibrated_x5_ik(q, current, target, initial_joints=seed, max_iterations=200)
                 for seed in (None, *_GRASP_SEEDS)]
    solution = min(solutions, key=lambda s: (not s.converged, s.position_error_m,
                                             float(np.max(np.abs(s.joint_target - q)))))
    jump = float(np.max(np.abs(solution.joint_target - q)))
    return {
        "reachable": bool(solution.converged or (solution.position_error_m <= 0.01
                                                   and solution.orientation_error_deg <= 5.0)),
        "position_error_m": round(float(solution.position_error_m), 4),
        "orientation_error_deg": round(float(solution.orientation_error_deg), 2),
        "max_joint_change_rad": round(jump, 3),
    }


TILTS_DEG = (20.0, 35.0)


def tilted_hand_pose(arm: str, point: Any, yaw_deg: float, height_above_point_m: float,
                     tilt_deg: float) -> np.ndarray:
    """Hand pose with the grasp center at point + height and the fingers tilted tilt_deg
    from vertical, pointing away from the arm's shoulder (how far rims are grasped)."""
    p = np.asarray(point, dtype=np.float64)
    d = p[:2] - np.asarray(X5_SHOULDERS[arm], dtype=np.float64)[:2]
    d = np.r_[d / (np.linalg.norm(d) or 1.0), 0.0]
    t = math.radians(tilt_deg)
    axis = np.array([d[1], -d[0], 0.0])  # rotates the finger direction -z toward d
    q_tilt = np.r_[math.cos(t / 2), axis * math.sin(t / 2)]
    quat = quaternion_multiply(q_tilt, fingers_down_quat(yaw_deg))
    hand = p + HAND_ABOVE_GRASP_M * (math.cos(t) * np.array([0.0, 0.0, 1.0]) - math.sin(t) * d)
    return np.concatenate([hand + [0.0, 0.0, float(height_above_point_m)], quat])


def best_reach(ctx, arm: str, point: Any, height_above_point_m: float = 0.0,
               yaws: tuple[float, ...] = (0.0, 90.0, -90.0, 180.0, 45.0, -45.0)) -> dict[str, Any]:
    """First fingers-down yaw whose hand pose `arm` can reach (fewest joint change); if no
    vertical grasp reaches, a grasp tilted 20 or 35 deg outward (rims far from the shoulder:
    10-31 a vertical-only check called a bowl unreachable that the demo grasped tilted)."""
    trials = []
    for yaw in yaws:
        check = ik_reach(ctx, arm, hand_pose_over(point, yaw, height_above_point_m))
        trials.append({"yaw_deg": yaw, "tilt_deg": 0.0, **check})
    if not any(t["reachable"] for t in trials):
        for tilt in TILTS_DEG:
            for yaw in yaws:
                check = ik_reach(ctx, arm, tilted_hand_pose(arm, point, yaw, height_above_point_m, tilt))
                trials.append({"yaw_deg": yaw, "tilt_deg": tilt, **check})
            if any(t["reachable"] for t in trials):
                break
    ok = [t for t in trials if t["reachable"]]
    best = min(ok, key=lambda t: t["max_joint_change_rad"]) if ok else min(
        trials, key=lambda t: t["position_error_m"])
    return {"reachable": bool(ok), **best}


def shoulder_distance(arm: str, point: Any) -> float:
    return float(np.linalg.norm(np.asarray(point, dtype=np.float64) - X5_SHOULDERS[arm]))


def servo_to(ctx, arm: str, pose: Any, *, max_steps: int = 120, pos_tol: float = 0.012,
             ori_tol_deg: float = 4.0, timeout_s: float = 60.0, speed: str = "precise",
             abort_if_dropped: bool = False):
    """Bounded Cartesian servo of the hand to `pose` at a SPEEDS profile; returns tracking."""
    limits = SPEEDS[speed]
    tracking = yield from _drive_eef_target(
        ctx,
        arm=arm,
        target=np.asarray(pose, dtype=np.float64),
        pos_tolerance=pos_tol,
        ori_tolerance_deg=ori_tol_deg,
        max_steps=max_steps,
        timeout_s=timeout_s,
        action_step_limit=max_steps,
        max_cartesian_step_m=limits["cart_m"],
        max_orientation_step_deg=limits["ori_deg"],
        max_joint_delta_per_action=limits["joint_rad"],
        require_stable_capture=False,
        abort_if_dropped=abort_if_dropped,
    )
    return tracking


def stage_report(name: str, tracking: dict[str, Any], start_pose: Any, ctx, arm: str) -> dict[str, Any]:
    end = np.asarray(ctx.world.eef_pose_list(arm), dtype=np.float64)
    reason = str(tracking["stop_reason"])
    # A late IK stop does not undo translation, but near position alone cannot
    # certify the requested orientation. Keep the controller reason below.
    if reason.startswith("ik_failed") and float(tracking["position_error_m"]) <= 0.012:
        reason = "target_reached" if tracking.get("converged") else "position_reached_only"
    report = {
        "stage": name,
        "steps": int(tracking["action_steps"]),
        "stop_reason": reason,
        "controller_stop_reason": str(tracking["stop_reason"]),
        "position_error_m": round(float(tracking["position_error_m"]), 4),
        "hand_world_m": [round(float(v), 4) for v in end[:3]],
        "moved_m": round(float(np.linalg.norm(end[:3] - np.asarray(start_pose)[:3])), 4),
    }
    # Position-only stage acceptance does not establish orientation convergence.
    for key in ("converged", "orientation_error_deg"):
        if key in tracking:
            report[key] = tracking[key]
    return report


CONTACT_STOPS = ("joint_tracking_blocked", "tracking_stalled")


def descend_until_contact(ctx, arm: str, floor_pose: Any, *, segment_m: float = 0.015,
                          lag_m: float = 0.006, max_steps: int = 160, contact_zone_z: float | None = None,
                          retries: int = 2):
    """Lower the hand toward `floor_pose` in short segments; stop at the first light contact.

    Contact = a segment ends more than `lag_m` short of its commanded drop, unless the
    controller reports an IK failure (reach limit), which ends with stop_reason ik_failed. Pressing on
    until the joints are blocked tips stacked objects (10-31 bowl test: 7-10 cm of push).
    Returns a servo-style tracking dict plus `descents_m` per segment.
    """
    floor = np.asarray(floor_pose, dtype=np.float64)
    steps, descents, reason = 0, [], "max_action_steps"
    while steps < max_steps:
        here = np.asarray(ctx.world.eef_pose_list(arm), dtype=np.float64)
        if here[2] - floor[2] <= 0.012:
            reason = "target_reached"
            break
        target = floor.copy()
        target[2] = max(floor[2], here[2] - segment_m)
        tracking = yield from servo_to(ctx, arm, target, max_steps=4, pos_tol=0.003, speed="precise")
        steps += int(tracking["action_steps"])
        after = np.asarray(ctx.world.eef_pose_list(arm), dtype=np.float64)
        dropped = float(here[2] - after[2])
        descents.append(round(dropped, 4))
        if str(tracking["stop_reason"]).startswith("ik_failed"):
            # The arm is at its reach limit here: lagging is not contact (hint pilot 10-31:
            # read as contact at z 1.10, the bowl was dropped from 7 cm and broke the stack).
            reason = "ik_failed"
            break
        if tracking["stop_reason"] in CONTACT_STOPS or dropped < (here[2] - target[2]) - lag_m:
            # A lag where the segment target is out of IK reach is the reach limit, not contact.
            if not ik_reach(ctx, arm, target)["reachable"]:
                reason = "ik_failed"
                break
            # With a geometric release height, a lag well above it is the controller falling
            # behind near its reach limit, not contact (rdhint-sk-s1-23-a 11-01: a 0.8 cm lag
            # 5 cm above the table released a block mid-air). Retry, then end as "stalled".
            if contact_zone_z is not None and after[2] > contact_zone_z:
                if retries > 0:
                    retries -= 1
                    continue
                reason = "stalled"
                break
            reason = "contact"
            break
    end = np.asarray(ctx.world.eef_pose_list(arm), dtype=np.float64)
    error = float(np.linalg.norm(end[:3] - floor[:3]))
    return {"action_steps": steps, "stop_reason": reason, "position_error_m": error,
            "converged": reason == "target_reached", "descents_m": descents}


def top_z_near(snapshot, x: float, y: float, radius_m: float, min_points: int = 75,
               exclude_xy: list | None = None) -> float | None:
    """Highest observed world z (98th percentile) within `radius_m` of world (x, y).

    None when fewer than `min_points` pixels see that region (e.g. hidden by an arm).
    Points over 20 cm above the table are ignored (an arm passing over the goal). Every
    second pixel is used.
    """
    depth = np.asarray(snapshot.depth, dtype=np.float64)
    if depth.ndim == 3:
        depth = depth[..., 0]
    depth = depth[::2, ::2]
    k = np.asarray(snapshot.intrinsic_matrix, dtype=np.float64).reshape(3, 3)
    transform = np.asarray(snapshot.extrinsic_matrix, dtype=np.float64).reshape(4, 4)
    rows, cols = np.indices(depth.shape) * 2
    valid = np.isfinite(depth) & (depth > 0)
    d = depth[valid]
    optical = np.stack([(cols[valid] - k[0, 2]) * d / k[0, 0], (rows[valid] - k[1, 2]) * d / k[1, 1], d], axis=1)
    world = (optical * OPTICAL_TO_USD_AXES) @ transform[:3, :3].T + transform[:3, 3]
    near = (np.hypot(world[:, 0] - x, world[:, 1] - y) <= radius_m) & (world[:, 2] < TABLE_Z + 0.20)
    for hx, hy in exclude_xy or []:  # the robot's own hands/fingers are not the goal's top
        near &= np.hypot(world[:, 0] - hx, world[:, 1] - hy) > 0.16  # fingers reach ~15 cm
    if np.count_nonzero(near) < min_points:
        return None
    return float(np.percentile(world[near, 2], 98))


def goal_top_z(ctx, session_id: str | None, x: float, y: float, radius_m: float, newest: int = 12,
               min_sequence: int | None = None):
    """top_z_near on the newest head capture of this episode that sees (x, y) with no hand
    over it, taken at observation sequence >= min_sequence; returns (z, image_id) or (None, None)."""
    store = ctx.snapshots
    directory = store._directory(str(session_id)) if session_id else None
    paths = sorted(directory.glob("img_*.json") if directory else store.root.glob("*/images/img_*.json"),
                   key=lambda path: path.stat().st_mtime, reverse=True)
    episode, seen = ctx.world.episode_id(), 0
    for path in paths:
        try:
            snapshot = store.load(path.parent.parent.name, path.stem)
        except (FileNotFoundError, KeyError, ValueError):
            continue
        if snapshot.role != "head" or str(snapshot.episode_id) != episode:
            continue
        if min_sequence is not None and int(snapshot.sequence) < min_sequence:
            continue
        hands = [(snapshot.robot.get(f"eef_{side}") or {}).get("pos") for side in ("left", "right")]
        if any(h and math.hypot(h[0] - x, h[1] - y) < radius_m + 0.08 for h in hands):
            continue  # a hand over the goal hides it or would be measured as its top
        top = top_z_near(snapshot, x, y, radius_m, exclude_xy=[h[:2] for h in hands if h])
        if top is not None:
            return top, snapshot.image_id
        seen += 1
        if seen >= newest:
            break
    return None, None
