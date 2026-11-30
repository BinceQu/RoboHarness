from __future__ import annotations

import math

import numpy as np

from tools.util.geometry import quaternion_multiply
from tools.util.motion_common import _gripper, _head_snapshot, _set_result
from tools.util.slab_moves import adjust, axes, move_hand
from tools.util.thin_slab import click_world
from tools.util.v2_macros import (
    FINGERTIP_BELOW_GRASP_M,
    HAND_ABOVE_GRASP_M,
    fingers_down_quat,
    ik_reach,
    servo_to,
    stage_report,
)

ARGUMENTS = ("image_id", "u", "v", "arm", "depth_m", "tilt_deg")
TIP_FROM_HAND_M = HAND_ABOVE_GRASP_M + FINGERTIP_BELOW_GRASP_M


def press_down(ctx, image_id: str, u: float, v: float, arm: str = "any", depth_m: float = 0.06,
               tilt_deg: float = 22.0, **kwargs):
    """Press a lever, tab or button straight DOWN with the closed fingertips.

    image_id/u/v: a head capture and a 0..1000 click on the TOP of the part to press (a
    toaster lever tab on the front face, a button). The fingers point down, tilted
    tilt_deg (22) toward the far side (+y) so the thick finger roots lean back, away from a
    face the part sticks out of (a vertical finger hits the edge above the tab). The tips
    come over the part 1.5 cm above it, then go down in 1 cm steps by depth_m (0.06) or until
    fingertip movement stalls. Returns `pressed_m` (estimated fingertip depth below the
    clicked top), not observed part travel. A stalled hand or requested depth does not prove
    contact or that the part moved: inspect the part before and after pressing. The hand stays
    down: lift it with adjust_* afterwards. About 30-60 steps.
    """
    stages: list[dict] = []
    session_id = kwargs.get("session_id")
    try:
        unknown = sorted(set(kwargs) - {"session_id"})
        if unknown:
            raise ValueError(f"press_down has no argument(s) {unknown}; nothing was done. "
                             f"Arguments: {', '.join(ARGUMENTS)}")
        if arm not in ("left", "right", "any"):
            raise ValueError("arm must be left, right or any")
        depth_m, tilt = float(depth_m), float(tilt_deg)
        if not 0.005 <= depth_m <= 0.12 or not 0.0 <= tilt <= 35.0:
            raise ValueError("depth_m must be 0.005..0.12 and tilt_deg 0..35")
        snapshot = _head_snapshot(ctx, {"session_id": session_id, "image_id": image_id})
        top = click_world(snapshot.depth, snapshot.intrinsic_matrix, snapshot.extrinsic_matrix,
                          float(u), float(v), radius_px=2)
        t = math.radians(tilt)
        fingers = np.array([0.0, math.sin(t), -math.cos(t)])
        quat = quaternion_multiply(np.array([math.cos(t / 2), math.sin(t / 2), 0.0, 0.0]), fingers_down_quat(90.0))

        def pose(tip):
            return np.concatenate([np.asarray(tip, dtype=np.float64) - TIP_FROM_HAND_M * fingers, quat])

        hover = top + np.array([0.0, -0.005, 0.015])
        floor = top + np.array([0.0, -0.005, -depth_m])
        # The arm on the part's side first: the other one reaches it only at a joint limit.
        sides = (("right", "left") if top[0] > 0 else ("left", "right")) if arm == "any" else (arm,)
        options = [s for s in sides
                   if ik_reach(ctx, s, pose(hover))["reachable"] and ik_reach(ctx, s, pose(floor))["reachable"]]
        if not options:
            raise ValueError(f"no {'arm' if arm == 'any' else arm + ' hand'} reaches {np.round(top, 3).tolist()} "
                             "with tilted fingers down; try tilt_deg 10 or 30")
        arm = options[0]
    except (TypeError, ValueError, KeyError) as exc:
        _set_result(ctx, "press_down", {"ok": False, "error": str(exc)})
        yield ctx.world.hold_action()
        return

    def tip_now():
        return np.asarray(ctx.world.eef_pose_list(arm), dtype=np.float64)[:3] + TIP_FROM_HAND_M * fingers

    if float(ctx.world.gripper_qpos_list(arm)[0]) > 0.05:
        yield from _gripper(ctx, "close_gripper", arm, 0.0, 1.6, confirm_close_preload=True)
        stages.append({"stage": "close", "steps": int((ctx.result or {}).get("action_steps") or 0)})
    # Turn the fingers down where the hand is (a direct servo from a fingers-forward pose swings
    # the wrist through a joint limit), then rise, and only then travel over the part.
    a = axes(ctx, arm)
    if a["fingers"][2] > -0.7:
        h = a["fingers"][:2] / (np.linalg.norm(a["fingers"][:2]) or 1.0)
        r = yield from adjust(ctx, arm, tilt_deg=-90.0, tilt_toward=[float(h[0]), float(h[1])])
        stages.append({"stage": "fingers_down", "steps": int(r.get("action_steps") or 0), "error": r.get("error")})
    above = hover + np.array([0.0, -0.03, 0.05])
    hand_z = float(pose(above)[2])
    here = np.asarray(ctx.world.eef_pose_list(arm), dtype=np.float64)
    if here[2] < hand_z - 0.01:
        r = yield from move_hand(ctx, arm, [0.0, 0.0, hand_z - here[2]], speed="free")
        stages.append({"stage": "rise", "steps": r.get("steps", 0), "error": r.get("error")})
    for name, target, speed in (("above", above, "free"),
                                ("hover", hover, "precise")):
        before = np.asarray(ctx.world.eef_pose_list(arm), dtype=np.float64)
        tracking = yield from servo_to(ctx, arm, pose(target), max_steps=120, pos_tol=0.004, ori_tol_deg=4.0,
                                       speed=speed)
        stages.append(stage_report(name, tracking, before, ctx, arm))
        if not (tracking["converged"] or tracking["position_error_m"] <= 0.008):
            _set_result(ctx, "press_down", {"ok": False, "arm": arm, "stages": stages, "error": (
                f"{name} stopped {tracking['position_error_m'] * 100:.1f} cm short ({stages[-1]['stop_reason']})")})
            yield ctx.world.hold_action()
            return
    stop = "pressed the requested depth"
    while tip_now()[2] > floor[2] + 0.002:
        z0 = tip_now()[2]
        target = tip_now().copy()
        target[:2] = floor[:2]
        target[2] = max(floor[2], z0 - 0.01)
        before = np.asarray(ctx.world.eef_pose_list(arm), dtype=np.float64)
        tracking = yield from servo_to(ctx, arm, pose(target), max_steps=12, pos_tol=0.002, ori_tol_deg=5.0,
                                       speed="precise")
        stages.append(stage_report("press", tracking, before, ctx, arm))
        if z0 - tip_now()[2] < 0.003:
            stop = ("fingertip movement stalled; the part may be at its travel limit, "
                    "or the fingers or arm may be blocked; part movement is unverified")
            break
    pressed = float(top[2] - tip_now()[2])
    _set_result(ctx, "press_down", {
        "ok": True, "error": None, "arm": arm, "clicked_top_world_m": [round(float(v), 4) for v in top],
        "pressed_m": round(pressed, 4), "stop": stop, "stages": stages,
        "press_verified": False,
        "warning": "pressed_m is estimated fingertip depth relative to the clicked top; it does not verify "
                   "contact or part travel. Inspect the part before and after pressing.",
        "action_steps": sum(int(s.get("steps", 0) or 0) for s in stages),
        "next": "lift the hand with adjust_* (z +0.05) before returning the arm"})
    yield ctx.world.hold_action()


if __name__ == "__main__":
    from tools.util.cli import run_cli

    run_cli("press_down", press_down)
