from __future__ import annotations

import math
from typing import Any

import numpy as np

from tools.util.geometry import finite_vector, quaternion_multiply
from tools.util.motion_common import _finger_axis, _set_result
from tools.util.motion_constants import GRIPPER_EMPTY_CLOSE, GRIPPER_HOLDING_MIN
from tools.util.pour_geometry import lip_fixed_schedule
from tools.util.v2_macros import HAND_ABOVE_GRASP_M, servo_to, stage_report
from tools.util.x5_kinematics import X5_JOINT_LOWER, X5_JOINT_UPPER, solve_calibrated_x5_ik

EDGE_MARGIN_M = 0.008   # the lip sits this far inside the near edge of the target opening
TRAVEL_ABOVE_M = 0.03   # extra height while moving across to the target
RETURN_ABOVE_M = 0.03   # roll back upright this far above the highest pour pose
RETURN_LIFT_STEPS = 6


def _number(value: Any, name: str, low: float, high: float) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    out = float(value)
    if not (math.isfinite(out) and low <= out <= high):
        raise ValueError(f"{name} must be in {low}..{high}")
    return out


def _turned(upright: np.ndarray, axis: np.ndarray, angle_deg: float) -> np.ndarray:
    half = math.radians(angle_deg) / 2.0
    return quaternion_multiply(np.r_[math.cos(half), math.sin(half) * axis], upright)


def pour_held_container(ctx, arm: str, target_xy: list, target_rim_z: float, target_radius_m: float,
                        mouth_world: list, session_id: str, bottom_world: list | None = None,
                        mouth_radius_m: float = 0.032, tilt_deg: float = 125.0, direction: int = 0,
                        clearance_m: float = 0.005, lead_m: float | None = None, deg_per_step: float = 2.5,
                        slow_from_deg: float = 75.0, slow_deg_per_step: float = 1.0, wait_steps: int = 30,
                        return_upright: bool = True, mode: str = "plan", max_steps: int = 300,
                        body_radius_m: float | None = None, body_height_m: float | None = None):
    """Pour from a container held with HORIZONTAL fingers across its body (side_grasp_container) into an opening.

    Measure on a fresh head image, with the container held upright: `mouth_world` = centre of its mouth,
    optional `bottom_world` = centre of its bottom (default: as far below the pinch as the mouth is above),
    `mouth_radius_m` = its outer mouth radius (a bottle: also `body_radius_m` and `body_height_m`, the wide
    body's radius and height above the bottom, so the body is kept above the rim too); `target_xy` = centre of the target opening, `target_rim_z` =
    the top of its rim, `target_radius_m` = the opening's inner radius.

    The container tips sideways by turning the wrist (roll about the fingers, joint 6) while the arm moves
    the hand so that the pouring lip (the mouth-rim point on the tipping side) stays fixed over the
    opening, `lead_m` (default: target_radius_m - 8 mm) back from its centre against the tipping
    direction, i.e. just inside the near edge: contents leave the lip moving forward and cross the
    opening. The container's lowest point is kept `clearance_m` above the rim at every angle, so the lip
    comes down to just above the rim once the mouth faces down. It turns at `deg_per_step` up to
    `slow_from_deg` and `slow_deg_per_step` after it, to `tilt_deg` (90-150), holds `wait_steps`, and turns
    back upright over the target (first lifting a few cm, so the base clears the rim) unless `return_upright`
    is false. `direction` +1/-1 picks the tipping
    side (0: the reachable one; the tool reports `tip_direction_world`).

    mode "plan" (default) moves nothing: it checks IK for every step and reports the lip goal and path.
    Needs a closed gripper holding the container and fingers within 25 deg of horizontal. Only the
    container's cylinder is modelled (no collision check of hand or other objects) and the pour is not
    verified: look at fresh head and wrist images afterwards.
    """
    stages: list[dict[str, Any]] = []
    used = 0
    try:
        if arm not in ("left", "right"):
            raise ValueError("arm must be left or right")
        if mode not in ("plan", "execute"):
            raise ValueError("mode must be plan or execute")
        target = finite_vector(target_xy, 2, "target_xy")
        rim_z = _number(target_rim_z, "target_rim_z", 0.70, 1.40)
        opening = _number(target_radius_m, "target_radius_m", 0.01, 0.20)
        mouth = finite_vector(mouth_world, 3, "mouth_world")
        radius = _number(mouth_radius_m, "mouth_radius_m", 0.005, 0.10)
        tilt = _number(tilt_deg, "tilt_deg", 90.0, 150.0)
        clearance = _number(clearance_m, "clearance_m", 0.0, 0.15)
        lead = (max(0.0, opening - EDGE_MARGIN_M) if lead_m is None
                else _number(lead_m, "lead_m", -0.10, 0.20))
        fast = _number(deg_per_step, "deg_per_step", 0.5, 8.0)
        slow_from = _number(slow_from_deg, "slow_from_deg", 0.0, 150.0)
        slow = _number(slow_deg_per_step, "slow_deg_per_step", 0.5, 8.0)
        wait = int(_number(wait_steps, "wait_steps", 0, 200))
        budget = int(_number(max_steps, "max_steps", 30, 600))
        if direction not in (0, 1, -1):
            raise ValueError("direction must be 0, 1 or -1")
        hand = np.asarray(ctx.world.eef_pose_list(arm), dtype=np.float64)
        q_now = np.asarray(ctx.world.arm_qpos_list(arm), dtype=np.float64)
        fingers = _finger_axis(hand)
        if abs(float(fingers[2])) > math.sin(math.radians(25.0)):
            raise ValueError(f"fingers point {math.degrees(math.asin(min(1.0, abs(fingers[2])))):.0f} deg from "
                             "horizontal; this pour needs a side grasp (side_grasp_container)")
        aperture = float(ctx.world.gripper_qpos_list(arm)[0])
        latch = ctx.world.gripper_command_latch(arm)
        if latch is None or float(latch) >= 0.5 or aperture <= GRIPPER_HOLDING_MIN:
            raise ValueError("gripper is not closed on an object; grasp and lift the container first")
        pinch = hand[:3] + fingers * HAND_ABOVE_GRASP_M
        if np.linalg.norm(mouth - pinch) > 0.30:
            raise ValueError("mouth_world is over 30 cm from the pinch point; measure the held container's mouth")
        if mouth[2] <= pinch[2]:
            raise ValueError("mouth_world is not above the pinch point; hold the container upright and remeasure")
        bottom = (finite_vector(bottom_world, 3, "bottom_world") if bottom_world is not None
                  else np.array([mouth[0], mouth[1], 2 * pinch[2] - mouth[2]]))
        if not 0.02 <= float(np.linalg.norm(mouth - bottom)) <= 0.40:
            raise ValueError("mouth-to-bottom length must be 0.02..0.40 m")

        def return_schedule(plan):
            """Back to upright ABOVE the pour heights: first straight up at the final tilt, then roll back
            (11-08 pour_by_language: rolling back down the pour path brought the container's base to 5 mm over
            the rim at 3x speed; it clipped the filled bowl, which jumped and spilled)."""
            high = max(float(pk[2]) for _, pk in plan["schedule"]) + RETURN_ABOVE_M
            final_angle, final_pinch = plan["schedule"][-1]
            out = [(final_angle, np.r_[final_pinch[:2], final_pinch[2] + (high - final_pinch[2]) * i / RETURN_LIFT_STEPS])
                   for i in range(1, RETURN_LIFT_STEPS + 1)]
            for angle, pinch_k in plan["schedule"][::-1][3::3] + [plan["schedule"][0]]:
                out.append((angle, np.r_[pinch_k[:2], high]))
            return out

        def joint_path(plan):
            """IK for every schedule step, chained from the upright pose at the first step, then the return."""
            path, seed, worst = [], None, 0.0
            first = np.r_[plan["schedule"][0][1] - fingers * HAND_ABOVE_GRASP_M, hand[3:]]
            for angle, pinch_k in plan["schedule"] + return_schedule(plan):
                pose = np.r_[pinch_k - fingers * HAND_ABOVE_GRASP_M, _turned(hand[3:], fingers, angle)]
                sol = solve_calibrated_x5_ik(q_now, hand, pose, initial_joints=seed, max_iterations=200)
                worst = max(worst, float(sol.position_error_m))
                if not (sol.converged or sol.position_error_m <= 0.004):
                    return None, angle, worst, first
                seed = np.asarray(sol.joint_target, dtype=np.float64)
                if not np.all((X5_JOINT_LOWER - 1e-6 <= seed) & (seed <= X5_JOINT_UPPER + 1e-6)):
                    return None, angle, worst, first
                path.append(seed)
            return path, None, worst, first

        candidates = []
        for sign in ((direction,) if direction else (1, -1)):
            plan = lip_fixed_schedule(pinch, fingers, mouth, bottom, target, rim_z, radius_m=radius, tilt_deg=tilt,
                                      direction=sign, clearance_m=clearance, lead_m=lead, step_deg=fast,
                                      slow_from_deg=slow_from, slow_step_deg=slow,
                                      body_radius_m=None if body_radius_m is None else
                                      _number(body_radius_m, "body_radius_m", 0.005, 0.10),
                                      body_height_m=None if body_height_m is None else
                                      _number(body_height_m, "body_height_m", 0.01, 0.40))
            path, failed_at, worst, first = joint_path(plan)
            candidates.append({"sign": sign, "plan": plan, "path": path, "failed_at": failed_at, "first": first,
                               "worst": worst, "ok": path is not None})
        chosen = next((c for c in candidates if c["ok"]), candidates[0])
        plan = chosen["plan"]
        n_roll = len(plan["schedule"]) - 1
        if chosen["ok"]:
            chosen["back"] = chosen["path"][n_roll + 1:]
            chosen["path"] = chosen["path"][:n_roll + 1]
        public = {
            "roll_deg": round(math.copysign(tilt, chosen["sign"]), 1),
            "tip_direction_world": np.round(plan["tip_direction_world"], 3).tolist(),
            "lip_goal_xy": np.round(plan["lip_goal_xy"], 4).tolist(),
            "lead_m": round(lead, 4),
            "pinch_now": np.round(pinch, 4).tolist(),
            "pinch_at_start_of_roll": np.round(plan["schedule"][0][1], 4).tolist(),
            "lip_height_above_rim_m": {"start": round(plan["lip_heights_above_rim_m"][0], 3),
                                       "end": round(plan["lip_heights_above_rim_m"][-1], 3)},
            "roll_steps": n_roll,
            "alternatives": [{"roll_sign": c["sign"], "reachable": c["ok"],
                              **({"ik_failed_at_deg": round(c["failed_at"], 1)} if not c["ok"] else {})}
                             for c in candidates],
        }
        if not chosen["ok"]:
            raise ValueError("no tipping direction is reachable at every step: " + str(public["alternatives"])
                             + "; move the target closer to this arm or use the other arm")
        if mode == "plan":
            _set_result(ctx, "pour_held_container", {"ok": True, "error": None, "mode": "plan", "plan": public,
                        "action_steps": 0, "note": "nothing moved; run again with mode execute"})
            yield ctx.world.hold_action()
            return
    except (TypeError, ValueError, KeyError) as exc:
        _set_result(ctx, "pour_held_container", {"ok": False, "error": str(exc), "action_steps": 0})
        yield ctx.world.hold_action()
        return

    def finish(error: str | None, **extra):
        _set_result(ctx, "pour_held_container", {
            "ok": error is None, "error": error, "arm": arm, "plan": public, "stages": stages,
            "action_steps": used, "aperture_before": round(aperture, 3),
            "aperture_after": round(float(ctx.world.gripper_qpos_list(arm)[0]), 3),
            "hand_after": np.round(ctx.world.eef_pose_list(arm), 4).tolist(), **extra,
            "note": "the pour itself is not verified: capture the head and wrist cameras"})

    def dropped() -> str | None:
        now = float(ctx.world.gripper_qpos_list(arm)[0])
        if now <= GRIPPER_EMPTY_CLOSE:
            return f"gripper closed to {now:.3f}: the container was lost"
        return None

    # 1) Upright travel: up (start height + margin), across, down to the first schedule pose.
    first = chosen["first"]
    travel_z = max(float(hand[2]), float(first[2]) + TRAVEL_ABOVE_M)
    waypoints = []
    if travel_z - float(hand[2]) > 0.005:
        waypoints.append(("lift", np.r_[hand[:2], travel_z, hand[3:]]))
    waypoints.append(("move_over_target", np.r_[first[:2], travel_z, hand[3:]]))
    waypoints.append(("lower_to_pour_start", first))
    for name, pose in waypoints:
        before = np.asarray(ctx.world.eef_pose_list(arm), dtype=np.float64)
        tracking = yield from servo_to(ctx, arm, pose, max_steps=max(10, min(80, budget - used)),
                                       pos_tol=0.004, ori_tol_deg=2.0, speed="hold", abort_if_dropped=True)
        used += int(tracking["action_steps"])
        stages.append(stage_report(name, tracking, before, ctx, arm))
        error = float(np.linalg.norm(np.asarray(ctx.world.eef_pose_list(arm))[:3] - pose[:3]))
        if dropped() or error > 0.01:
            finish(dropped() or f"{name} stopped {error * 100:.1f} cm from its goal ({tracking['stop_reason']}); "
                   "nothing was tilted")
            yield ctx.world.hold_action()
            return

    # 2) Roll along the joint path (each step is one action), hold, and roll back the same way.
    path = chosen["path"]
    if used + n_roll + wait + (len(chosen["back"]) if return_upright else 0) > budget:
        finish(f"max_steps {budget} is too small for this pour ({n_roll} roll steps + {wait} wait); nothing tilted")
        yield ctx.world.hold_action()
        return
    for q in path[1:]:
        yield ctx.world.make_joint_action(**{f"{arm}_arm": q.tolist()})
        used += 1
    stages.append({"stage": "roll_with_lip_fixed", "action_steps": n_roll, "roll_deg": public["roll_deg"]})
    for _ in range(wait):
        yield ctx.world.make_joint_action(**{f"{arm}_arm": path[-1].tolist()})
        used += 1
    if wait:
        stages.append({"stage": "hold_tilted", "action_steps": wait})
    lost = dropped()
    if return_upright:
        back = chosen["back"]
        for q in back:
            yield ctx.world.make_joint_action(**{f"{arm}_arm": q.tolist()})
            used += 1
        stages.append({"stage": "roll_back_upright", "action_steps": len(back)})
    finish(lost, tilted_now=not return_upright)
    yield ctx.world.hold_action()


if __name__ == "__main__":
    from tools.util.cli import run_cli
    run_cli("pour_held_container", pour_held_container)
