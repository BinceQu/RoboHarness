from __future__ import annotations

import numpy as np

from tools.util.geometry import finite_vector
from tools.util.motion_common import (
    _bounded_eef_servo_target,
    _eef_joint_command,
    _observation_sequence,
    _point,
    _set_result,
    hand_axes_world,
)
from tools.util.motion_constants import GRIPPER_HOLDING_MIN
from tools.util.moving_grasp import grasp_from_cloud, world_cloud
from tools.util.v2_macros import SPEEDS, hand_pose_over, ik_reach, servo_to, stage_report


MAX_SPEED_M_PER_STEP = 0.02     # a surface faster than this cannot be followed by the arm
PURSUE_MAX_STEPS = 60
PURSUE_TOL_M = 0.012
DESCEND_M_PER_STEP = 0.015      # descent added on top of the surface motion
DESCEND_MAX_STEPS = 30
ARRIVE_TOL_M = 0.008
CLOSE_MIN_STEPS = 6
CLOSE_MAX_STEPS = 14
CLOSE_STABLE_STEPS = 3
CLOSE_STABLE_DELTA = 0.005
FOLLOW_AFTER_CLOSE_STEPS = 2    # keep moving with the surface while the lift starts
INTERCEPT_SEARCH_STEP = 3       # steps between reachability checks along the predicted path
INTERCEPT_SEARCH_BUDGET_S = 20.0


def grasp_moving_object(ctx, velocity_m_per_step: list | None = None, plan_id: str | None = None,
                        image_id: str | None = None, u: float | None = None, v: float | None = None,
                        arm: str | None = None, yaw_deg: float | None = None,
                        depth_below_click_m: float | None = None, velocity_from: dict | None = None,
                        hover_m: float = 0.08, lift_m: float = 0.10, max_wait_steps: int = 150,
                        session_id: str = "", **kwargs):
    """Grasp an object that moves at a constant velocity (a conveyor belt), then lift it.

    A plan from plan_grasp_point_filter_rgbd_lite (or a click) describes where the object
    was in its source image; a static exec_plan_pose arrives 20-40 steps later, when a belt
    object has already moved 8-16 cm. This tool predicts the object's position at every
    step as source_position + velocity * (steps since that image) and:
      1. pursues the moving hover pose `hover_m` above the predicted grasp (fast),
      2. descends onto the predicted grasp while moving with the object,
      3. closes the gripper while still moving with it,
      4. lifts `lift_m` straight up.
    velocity_m_per_step: [vx, vy, vz] world metres per evaluator step of the moving surface.
       Objects resting on the surface move with it; something held or pushed does not.
    velocity_from (instead): {"image_id", "u", "v"} = the same feature of the same object
       clicked on an EARLIER head capture; with a click (below) the tool divides the
       displacement by the steps between the two captures. Use captures 10+ steps apart
       (wait_steps) and a sharp feature (a corner, an edge): 1 cm of click error over 10
       steps is 1 mm/step of velocity error.
    plan_id: a fresh grasp plan (executed instead of exec_plan_pose). Its grasp pose,
       arm and source image are used.
    image_id + u, v (instead of plan_id): click on the object's top (a container: on its
       rim) in a head capture; `arm` required. From the depth around the click the tool
       sets, unless given: the jaw direction across the narrow side of the top (a rim: across
       the wall; `yaw_deg` 0 = jaws along world y), the grasp centre on the middle of that
       top/ridge, and the depth (3.5 cm below the top, less for low objects so the
       fingertips stay above the surface around them). `grasp` in the result reports them.
       If that yaw is not reachable it tries the same jaw axis turned 180 and +-45 deg.
    If the object is not yet within the arm's reach, the hand goes to the hover pose above
    the first reachable point of its path and waits there (at most `max_wait_steps`, 150);
    `intercept_after_steps` and `waited_at_intercept_steps` report it. Use the arm the
    object is moving toward. Its gripper must be open.
    Result: `aperture`/`holding` after the close (aperture-based, like close_gripper),
    `predicted_object_world_m` at the close, per-stage steps. ~25-60 steps.
    No collision checking: other objects on the belt can hit the open fingers.
    """
    tool = "grasp_moving_object"
    try:
        allowed = {"timeout_s"}
        unexpected = sorted(set(kwargs) - allowed)
        if unexpected:
            raise ValueError(f"unsupported arguments: {', '.join(unexpected)}")
        if velocity_m_per_step is None and not velocity_from:
            raise ValueError("velocity_m_per_step [vx, vy, vz] (m per step) or velocity_from is required; measure "
                             "the motion on two captures separated by wait_steps")
        if velocity_m_per_step is not None:
            velocity = finite_vector(velocity_m_per_step, 3, "velocity_m_per_step")
            if float(np.linalg.norm(velocity)) > MAX_SPEED_M_PER_STEP:
                raise ValueError(f"velocity {np.linalg.norm(velocity):.4f} m/step is faster than the arm can follow "
                                 f"({MAX_SPEED_M_PER_STEP} m/step); check the units (metres per evaluator step)")
        if not 0.03 <= float(hover_m) <= 0.20:
            raise ValueError("hover_m must be in 0.03..0.20")
        if not 0.0 <= float(lift_m) <= 0.25:
            raise ValueError("lift_m must be in 0..0.25")
        if not 1 <= int(max_wait_steps) <= 400:
            raise ValueError("max_wait_steps must be in 1..400")
        if plan_id:
            plan = ctx.plans.load_any(str(plan_id), session_id or None)
            if str(plan.get("episode_id")) != ctx.world.episode_id():
                raise ValueError("plan belongs to a different evaluator episode")
            if str(plan.get("source_tool") or "") == "move_tracked_point" or not plan.get("waypoints"):
                raise ValueError("plan_id must be a grasp plan (plan_grasp_point_filter_rgbd_lite)")
            if arm and str(arm) != str(plan["active_arm"]):
                raise ValueError(f"the plan is for the {plan['active_arm']} arm")
            arm = str(plan["active_arm"])
            candidates = [(None, finite_vector(plan["waypoints"][-1]["pose"], 7, "planned grasp pose"))]
            grasp_info = {"from_plan": str(plan_id)}
            source_sequence = int(plan["source_observation_sequence"])
            source = f"plan {plan_id}"
        else:
            if image_id is None or u is None or v is None:
                raise ValueError("give plan_id, or image_id with u and v")
            if arm not in ("left", "right"):
                raise ValueError("arm ('left' or 'right') is required with a click")
            snapshot = ctx.snapshots.load(str(session_id), str(image_id))
            if snapshot.role != "head":
                raise ValueError(f"{image_id} is not a head capture")
            world_point, _ = _point(snapshot, float(u), float(v))
            top = np.asarray(world_point, dtype=np.float64)
            geometry = grasp_from_cloud(world_cloud(snapshot), top, yaw_deg=yaw_deg, depth_m=depth_below_click_m)
            centre = geometry.pop("centre")
            grasp_info = {**geometry, "centre_m": [round(float(c), 4) for c in centre]}
            base_yaw = float(geometry["yaw_deg"])
            yaws = [base_yaw] if yaw_deg is not None else [base_yaw, base_yaw + 180.0, base_yaw + 45.0,
                                                            base_yaw - 45.0]
            candidates = [(yaw, hand_pose_over(centre, yaw)) for yaw in yaws]
            source_sequence = int(snapshot.sequence)
            source = f"click ({u}, {v}) on {image_id}"
            if velocity_from:
                earlier = ctx.snapshots.load(str(session_id), str(velocity_from["image_id"]))
                then_point, _ = _point(earlier, float(velocity_from["u"]), float(velocity_from["v"]))
                gap = source_sequence - int(earlier.sequence)
                if gap < 3:
                    raise ValueError("velocity_from must be a capture at least 3 steps before image_id")
                velocity = (top - np.asarray(then_point, dtype=np.float64)) / gap
                velocity[2] = 0.0
        if velocity_from and plan_id:
            raise ValueError("velocity_from needs a click (image_id, u, v), not a plan_id")
        if float(np.linalg.norm(velocity)) > MAX_SPEED_M_PER_STEP:
            raise ValueError(f"velocity {np.linalg.norm(velocity):.4f} m/step is faster than the arm can follow "
                             f"({MAX_SPEED_M_PER_STEP} m/step); check the units (metres per evaluator step) "
                             "or that both clicks are the same feature")
        if arm not in ("left", "right"):
            raise ValueError("arm must be left or right")
        if float(ctx.world.gripper_qpos_list(arm)[0]) < 0.8:
            raise ValueError(f"the {arm} gripper is not open; open it before grasping")
        if _observation_sequence(ctx) < source_sequence:
            raise ValueError("the source image is newer than the evaluator state")
    except (KeyError, TypeError, ValueError, FileNotFoundError, np.linalg.LinAlgError) as exc:
        _set_result(ctx, tool, {"ok": False, "error": str(exc)})
        yield ctx.world.hold_action()
        return

    hover_offset = np.array([0.0, 0.0, float(hover_m)])
    grasp = candidates[0][1]
    lagging = _observation_sequence(ctx) - source_sequence

    def predicted(lead_steps: int = 1) -> np.ndarray:
        """Grasp pose where the object will be after the next `lead_steps` actions."""
        elapsed = _observation_sequence(ctx) + lead_steps - source_sequence
        pose = grasp.copy()
        pose[:3] = grasp[:3] + velocity * elapsed
        return pose

    def hand() -> np.ndarray:
        return np.asarray(ctx.world.eef_pose_list(arm), dtype=np.float64)

    def step_toward(target: np.ndarray, speed: str, gripper: float | None = None):
        limits = SPEEDS[speed]
        servo, _ = _bounded_eef_servo_target(hand(), target, max_cartesian_step_m=limits["cart_m"],
                                             max_orientation_step_deg=limits["ori_deg"])
        _, info = _eef_joint_command(ctx, arm=arm, target_pose=servo,
                                     max_joint_delta_per_action=limits["joint_rad"])
        command = {f"{arm}_arm": info["commanded_joint_position"]}
        if gripper is not None:
            command[f"{arm}_gripper"] = gripper
        return ctx.world.make_joint_action(**command)

    stages: list[dict] = []

    def fail(message: str):
        end = hand()
        _set_result(ctx, tool, {
            "ok": False, "error": message, "arm": arm, "source": source, "stages": stages,
            "hand_world_m": [round(float(x), 4) for x in end[:3]],
            "predicted_object_world_m": [round(float(x), 4) for x in predicted(0)[:3] - [0, 0, 0.12]],
            "aperture": round(float(ctx.world.gripper_qpos_list(arm)[0]), 4),
            "action_steps": sum(int(s["steps"]) for s in stages),
        })

    # 0. Where along its path can this arm first take the object? Until then, wait above that point.
    def reachable_after(lead: int) -> bool:
        pose = predicted(lead)
        above = pose.copy()
        above[:3] += hover_offset
        return ik_reach(ctx, arm, above)["reachable"] and ik_reach(ctx, arm, pose)["reachable"]

    # Bounded search: evaluator requests time out (an IK sweep before the first action took > 100 s).
    import time
    search_started = time.monotonic()
    intercept_lead, chosen_yaw = None, None
    for yaw, pose in candidates:
        grasp = pose
        limit = int(max_wait_steps) if intercept_lead is None else intercept_lead - 1
        lead = next((lead for lead in range(1, limit + 1, INTERCEPT_SEARCH_STEP)
                     if time.monotonic() - search_started < INTERCEPT_SEARCH_BUDGET_S
                     and reachable_after(lead)), None)
        if lead is not None:
            intercept_lead, chosen_yaw, chosen_pose = lead, yaw, pose
            if lead == 1:
                break
    if intercept_lead is not None:
        grasp = chosen_pose
        grasp_info["yaw_used_deg"] = None if chosen_yaw is None else round(float(chosen_yaw), 1)
    if intercept_lead is None:
        _set_result(ctx, tool, {
            "ok": False, "arm": arm, "source": source, "action_steps": 0, "grasp": grasp_info,
            "error": (f"the {arm} arm cannot reach the object anywhere along its predicted path in the next "
                      f"{int(max_wait_steps)} steps (fingers down, {source}); nothing moved. Try the other arm, or "
                      "another part of the object nearer the robot."),
            "predicted_object_world_m": [round(float(x), 4) for x in predicted(0)[:3] - [0, 0, 0.12]],
        })
        yield ctx.world.hold_action()
        return
    intercept_sequence = _observation_sequence(ctx) + intercept_lead
    wait_pose = predicted(intercept_lead)
    wait_pose[:3] += hover_offset

    # 1. Pursue the moving hover pose (the arm moves several times faster than a belt); while
    # the object is still out of reach, go to the intercept point's hover pose and hold there.
    start, steps, reason, waited = hand(), 0, "max_action_steps", 0
    held_q = None
    try:
        while steps < PURSUE_MAX_STEPS + int(max_wait_steps):
            ctx.raise_if_cancelled(f"{tool} pursue")
            if _observation_sequence(ctx) + 1 < intercept_sequence:
                if float(np.linalg.norm(hand()[:3] - wait_pose[:3])) <= PURSUE_TOL_M:
                    held_q = held_q or list(ctx.world.arm_qpos_list(arm))
                    yield ctx.world.make_joint_action(**{f"{arm}_arm": held_q})
                    waited += 1
                else:
                    yield step_toward(wait_pose, "free")
                steps += 1
                continue
            target = predicted(1)
            target[:3] += hover_offset
            if float(np.linalg.norm(hand()[:3] - target[:3])) <= PURSUE_TOL_M and steps > 0:
                reason = "target_reached"
                break
            yield step_toward(target, "free")
            steps += 1
    except ValueError as exc:
        reason = f"ik_failed: {exc}"
    error = float(np.linalg.norm(hand()[:3] - (predicted(0)[:3] + hover_offset)))
    stages.append({"stage": "pursue_hover", "steps": steps, "stop_reason": reason,
                   "waited_at_intercept_steps": waited, "intercept_after_steps": intercept_lead,
                   "position_error_m": round(error, 4), "hand_world_m": [round(float(x), 4) for x in hand()[:3]],
                   "moved_m": round(float(np.linalg.norm(hand()[:3] - start[:3])), 4)})
    if reason != "target_reached" and error > 2 * PURSUE_TOL_M:
        fail(f"could not keep up with the object above its path ({reason}, {error * 100:.1f} cm behind); "
             "nothing was closed. The object may be leaving this arm's reach: check_reach its predicted "
             "position, or use the other arm further along the path.")
        yield ctx.world.hold_action()
        return

    # 2. Descend onto the grasp while moving with the object.
    start, steps, reason, lowered = hand(), 0, "max_action_steps", 0.0
    try:
        while steps < DESCEND_MAX_STEPS:
            lowered = min(float(hover_m), lowered + DESCEND_M_PER_STEP)
            target = predicted(1)
            target[:3] += hover_offset - np.array([0.0, 0.0, lowered])
            ctx.raise_if_cancelled(f"{tool} descend")
            yield step_toward(target, "free")
            steps += 1
            if lowered >= float(hover_m) and float(np.linalg.norm(hand()[:3] - predicted(0)[:3])) <= ARRIVE_TOL_M:
                reason = "target_reached"
                break
    except ValueError as exc:
        reason = f"ik_failed: {exc}"
    error = float(np.linalg.norm(hand()[:3] - predicted(0)[:3]))
    stages.append({"stage": "descend", "steps": steps, "stop_reason": reason, "position_error_m": round(error, 4),
                   "hand_world_m": [round(float(x), 4) for x in hand()[:3]],
                   "moved_m": round(float(np.linalg.norm(hand()[:3] - start[:3])), 4)})
    if error > 0.03:
        fail(f"the descent stopped {error * 100:.1f} cm from the moving grasp pose ({reason}): the fingers may be "
             "on the object or the belt. Nothing was closed; lift and look before retrying.")
        yield ctx.world.hold_action()
        return

    # 3. Close while moving with the object, so it stays between the fingers.
    ctx.world.latch_gripper_command(arm, 0.0)
    steps, reason, history = 0, "max_action_steps", []
    try:
        while steps < CLOSE_MAX_STEPS:
            ctx.raise_if_cancelled(f"{tool} close")
            yield step_toward(predicted(1), "free", gripper=0.0)
            steps += 1
            history.append(float(ctx.world.gripper_qpos_list(arm)[0]))
            recent = history[-CLOSE_STABLE_STEPS:]
            if (steps >= CLOSE_MIN_STEPS and len(recent) == CLOSE_STABLE_STEPS
                    and max(recent) - min(recent) <= CLOSE_STABLE_DELTA):
                reason = "gripper_settled"
                break
        for _ in range(FOLLOW_AFTER_CLOSE_STEPS):
            target = predicted(1)
            target[2] = hand()[2] + 0.01
            yield step_toward(target, "hold")
            steps += 1
    except ValueError as exc:
        reason = f"ik_failed: {exc}"
    aperture = float(ctx.world.gripper_qpos_list(arm)[0])
    close_pose = predicted(0)
    stages.append({"stage": "close_following", "steps": steps, "stop_reason": reason,
                   "aperture": round(aperture, 4), "hand_world_m": [round(float(x), 4) for x in hand()[:3]]})

    # 4. Lift straight up.
    here = hand()
    lift = np.concatenate([here[:2], [here[2] + float(lift_m)], here[3:]])
    tracking = yield from servo_to(ctx, arm, lift, max_steps=30, pos_tol=0.012, speed="hold")
    stages.append(stage_report("lift", tracking, here, ctx, arm))
    aperture_after = float(ctx.world.gripper_qpos_list(arm)[0])
    holding = aperture_after > GRIPPER_HOLDING_MIN
    end = hand()
    _set_result(ctx, tool, {
        "ok": holding,
        "error": None if holding else (
            f"the fingers closed fully (aperture {aperture_after:.3f}) after following the object: probably empty. "
            "Check a wrist image; re-measure the object and its velocity before retrying."),
        "arm": arm, "source": source, "velocity_m_per_step": [round(float(x), 5) for x in velocity],
        "steps_since_source_at_start": lagging, "grasp": grasp_info,
        "predicted_object_world_m": [round(float(x), 4) for x in close_pose[:3] - [0, 0, 0.12]],
        "aperture": round(aperture_after, 4), "aperture_at_close": round(aperture, 4),
        "holding": holding,
        "holding_status": "obstruction_detected" if holding else "unconfirmed",
        "hand_world_m": [round(float(x), 4) for x in end[:3]],
        "hand_axes_world": hand_axes_world(end),
        "stages": stages,
        "action_steps": sum(int(s["steps"]) for s in stages),
    })
    yield ctx.world.hold_action()


if __name__ == "__main__":
    from tools.util.cli import run_cli

    run_cli("grasp_moving_object", grasp_moving_object)
