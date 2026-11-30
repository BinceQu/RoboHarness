from __future__ import annotations

import math

import numpy as np

from tools.util.motion_common import _gripper, _set_result
from tools.util.v2_macros import (
    FINGERTIP_BELOW_GRASP_M,
    TABLE_Z,
    goal_top_z,
    hand_pose_over,
    ik_reach,
    servo_to,
    stage_report,
)


def push_straight(ctx, arm: str, start: list, end: list, yaw_deg: float | None = None,
                  approach_m: float = 0.08, **kwargs):
    """Push along a straight world line with the fingertips: approach, lower, push, lift.

    start, end: world points [x, y, z] where z is the FINGERTIP height (the table top is
    0.765; about half the object's height, at least 5 mm above the table). The closed
    fingertips form a wedge: an object thinner than ~2 cm (a T block, a plank) slides under
    them and is lifted; grasp such objects and slide them at table height instead. Put `start` a few cm behind the object, on the side
    opposite the push direction; `end` is where the fingertips stop.
    yaw_deg: fingers-down hand yaw about world z; default = the push direction angle.
    approach_m: the hand comes down onto `start` from this height and lifts by it after.
    The gripper is closed first (a stiffer pusher; an empty close here is expected). The approach from the start pose moves
    fast (up to 5 cm per step); the push itself moves 1.2 cm per step (15 cm ~ 15 steps). Returns per-stage reports and the end pose;
    `error` names the stage that stopped (e.g. the object is stuck or out of reach).
    """
    stages = []
    try:
        # Unknown arguments were silently ignored (Qwen stack_blocks-0 11-02: invented carry arguments,
        # the object was neither lowered nor released).
        unknown = sorted(set(kwargs) - {"session_id"})
        if unknown:
            raise ValueError(f"push_straight has no argument(s) {unknown}; nothing was done. Arguments: arm, start, end, yaw_deg, approach_m")
        if arm not in ("left", "right"):
            raise ValueError("arm must be left or right")
        a = np.asarray(start, dtype=np.float64)[:3].copy()
        b = np.asarray(end, dtype=np.float64)[:3].copy()
        # Fingertip height -> grasp-center height, never letting the tips touch the table.
        for p in (a, b):
            p[2] = max(float(p[2]), TABLE_Z + 0.005) + FINGERTIP_BELOW_GRASP_M
        direction = b[:2] - a[:2]
        if float(np.linalg.norm(direction)) < 0.005:
            raise ValueError("start and end are the same point in x/y: push_straight pushes sideways; to press something down move the hand down with adjust_*")
        if yaw_deg is None:
            yaw_deg = math.degrees(math.atan2(direction[1], direction[0]))
        poses = {
            "approach": hand_pose_over(a, yaw_deg, approach_m),
            "lower": hand_pose_over(a, yaw_deg),
            "push": hand_pose_over(b, yaw_deg),
            "lift": hand_pose_over(b, yaw_deg, approach_m),
        }
        # The fingertips come straight down onto `start`: if something stands there higher than
        # the fingertip height, the hand lands on it (push_T_random 11-01: the T was pressed and
        # lifted > 1 cm, which fails the episode). Read the newest head capture that sees it.
        tip_z = float(start[2]) if len(start) > 2 else TABLE_Z + 0.005
        top, seen_in = goal_top_z(ctx, kwargs.get("session_id"), float(a[0]), float(a[1]), 0.012)
        if top is not None and top > max(tip_z, TABLE_Z + 0.005) + 0.005:
            raise ValueError(
                f"start {np.round(a[:2], 3).tolist()} is on top of something {top - TABLE_Z:.3f} m tall "
                f"(measured in {seen_in}); the fingertips would land on it. Put start a few cm behind the "
                "object, on the table, on the side opposite the push direction")
        # Far from the shoulder the arm cannot come down from high above: approach from the
        # highest height it can reach, down to 2 cm (self-test 11-01: approach z 1.178 refused).
        for height in np.arange(float(approach_m), 0.02 - 1e-9, -0.01):
            if ik_reach(ctx, arm, hand_pose_over(a, yaw_deg, height))["reachable"]:
                poses["approach"] = hand_pose_over(a, yaw_deg, height)
                poses["lift"] = hand_pose_over(b, yaw_deg, height)
                approach_m = round(float(height), 3)
                break
        other = "right" if arm == "left" else "left"
        for name in ("approach", "lower", "push"):
            reach = ik_reach(ctx, arm, poses[name])
            if not reach["reachable"]:
                hint = ("try the other arm" if ik_reach(ctx, other, poses[name])["reachable"]
                        else f"the {other} arm cannot reach it either; push from a nearer start, or tilt the hand "
                             "with adjust_* (pitch) and push with it")
                raise ValueError(f"{arm} hand cannot reach the {name} pose with fingers down at "
                                 f"{np.round(poses[name][:3], 3).tolist()}; {hint}")
    except (TypeError, ValueError) as exc:
        _set_result(ctx, "push_straight", {"ok": False, "error": str(exc), "arm": arm})
        yield ctx.world.hold_action()
        return
    if float(ctx.world.gripper_qpos_list(arm)[0]) > 0.05:
        yield from _gripper(ctx, "close_gripper", arm, 0.0, 1.6, confirm_close_preload=True)
        stages.append({"stage": "close_gripper", "steps": int((ctx.result or {}).get("action_steps") or 0)})
    speeds = {"approach": "free", "lower": "precise", "push": "precise", "lift": "free"}
    for name in ("approach", "lower", "push", "lift"):
        before = np.asarray(ctx.world.eef_pose_list(arm), dtype=np.float64)
        tracking = yield from servo_to(ctx, arm, poses[name], max_steps=160, ori_tol_deg=6.0,
                                       speed=speeds[name])
        report = stage_report(name, tracking, before, ctx, arm)
        stages.append(report)
        if not (tracking["converged"] or tracking["position_error_m"] <= 0.015):
            _set_result(ctx, "push_straight", {
                "ok": False, "arm": arm, "stages": stages,
                "error": (f"{name} stopped {tracking['position_error_m'] * 100:.1f} cm short "
                          f"({tracking['stop_reason']}); hand at {report['hand_world_m']}"),
                "action_steps": sum(s["steps"] for s in stages)})
            yield ctx.world.hold_action()
            return
    _set_result(ctx, "push_straight", {
        "ok": True, "error": None, "arm": arm, "yaw_deg": round(float(yaw_deg), 1), "approach_m": approach_m,
        "stages": stages,
        "action_steps": sum(s["steps"] for s in stages)})
    yield ctx.world.hold_action()


if __name__ == "__main__":
    from tools.util.cli import run_cli

    run_cli("push_straight", push_straight)
