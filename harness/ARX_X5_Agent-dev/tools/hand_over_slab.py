from __future__ import annotations

import math

import numpy as np

from tools.util.motion_common import _gripper, _set_result
from tools.util.slab_moves import adjust, axes, flat_slab_far_edge, forward_jaw_up_pose, head_world, move_hand, pads, preshape
from tools.util.v2_macros import servo_to, stage_report

ARGUMENTS = ("arm", "pad_x", "pad_z")


def hand_over_slab(ctx, arm: str, pad_x: float | None = None, pad_z: float = 0.97, **kwargs):
    """Pass a thin slab hanging from one hand's fingertips (as pick_thin_slab leaves it) to
    the other hand, which ends up holding it FLAT by its far edge.

    arm: the hand holding the slab now. Steps (about 90-130 steps in all):
    1. turn the slab about the vertical so the jaw lies along x (strong axis, safe while hanging);
    2. tilt the hand 90 deg toward the other arm: the slab now lies flat (jaw vertical) and
       reaches toward the other arm - a flat slab can be moved fast without slipping;
    3. bring its pads to x = pad_x (default -0.19 for the left hand, +0.19 for the right),
       z = pad_z, so the far edge is near the middle of the table;
    4. measure the far edge in a fresh head capture;
    5. the other hand turns its fingers forward (+y) with the jaw vertical, pre-opens to
       0.40, comes in from beside the slab and pinches a 1.5 cm band along the far edge,
       its fingers lying ALONG the edge (a sheet held between thumb and finger);
    6. the first hand opens to 0.40, backs out along its fingers and lifts.
    Afterwards the other hand holds the slab flat, fingers forward, the slab reaching toward
    the first hand's side: carry it flat; insert_slab turns it upright over a slot.
    """
    stages: list[dict] = []
    session_id = kwargs.get("session_id")
    unknown = sorted(set(kwargs) - {"session_id"})
    if unknown or arm not in ("left", "right"):
        message = (f"hand_over_slab has no argument(s) {unknown}; nothing was done. Arguments: {', '.join(ARGUMENTS)}"
                   if unknown else "arm must be left or right (the hand holding the slab now)")
        _set_result(ctx, "hand_over_slab", {"ok": False, "error": message})
        yield ctx.world.hold_action()
        return
    other = "right" if arm == "left" else "left"
    sign = 1.0 if arm == "left" else -1.0  # the flat slab reaches toward the other arm
    pad_x = (-0.19 if arm == "left" else 0.19) if pad_x is None else float(pad_x)
    result = {"from_arm": arm, "to_arm": other, "stages": stages}

    def finish(error=None, **extra):
        result.update(extra)
        result.update({"ok": error is None, "error": error,
                       "action_steps": sum(int(s.get("steps", 0) or 0) for s in stages)})
        _set_result(ctx, "hand_over_slab", result)

    def note(name, r):
        stages.append({"stage": name, "steps": int(r.get("action_steps") or r.get("steps") or 0),
                       "error": r.get("error"), "warning": r.get("warning")})
        return r.get("error")

    held = float(ctx.world.gripper_qpos_list(arm)[0])
    a = axes(ctx, arm)
    if not (0.005 < held < 0.6) or a["fingers"][2] > -0.8:
        finish(f"the {arm} hand must hold a slab hanging below fingers that point down "
               f"(aperture {held:.3f}, fingers {np.round(a['fingers'], 2).tolist()}); use pick_thin_slab first")
        yield ctx.world.hold_action()
        return

    # 1. Jaw along x (turn about the vertical: an axis in the slab's plane).
    jaw = a["jaw"]
    angle = math.degrees(math.atan2(jaw[1], jaw[0]))
    turn = ((0.0 - angle + 90.0) % 180.0) - 90.0
    if abs(turn) > 1.0:
        r = yield from adjust(ctx, arm, yaw_world=turn)
        if note("align_jaw_x", r):
            finish(f"turning the slab failed: {r.get('error')}")
            yield ctx.world.hold_action()
            return
    # 2. Lay it flat toward the other arm.
    # In 15 deg steps: adjust_* turns larger angles fast, and the swing threw the slab out.
    for _ in range(6):
        r = yield from adjust(ctx, arm, tilt_deg=15.0, tilt_toward="right" if arm == "left" else "left")
        note("lay_flat", r)
        if float(ctx.world.gripper_qpos_list(arm)[0]) <= 0.005:
            finish(f"the slab dropped while turning it flat: {r.get('error')}")
            yield ctx.world.hold_action()
            return
    # 3. Bring it to the middle.
    p = pads(ctx, arm)
    target_y = float(np.clip(p[1], -0.20, -0.10))
    r = yield from move_hand(ctx, arm, [pad_x - p[0], target_y - p[1], float(pad_z) - p[2]])
    note("to_middle", r)
    if float(ctx.world.gripper_qpos_list(arm)[0]) <= 0.005:
        finish(f"the slab dropped on the way to the middle: {r.get('error')}")
        yield ctx.world.hold_action()
        return
    # 4. Measure the far edge.
    p = pads(ctx, arm)
    world, image_id = head_world(ctx, session_id)
    edge = flat_slab_far_edge(world, p, sign)
    result["head_image_id"] = image_id
    result["far_edge"] = edge
    if edge is None or edge["reach_m"] < 0.05:
        finish("could not see the flat slab's far edge in the head capture (hidden, or the slab is not "
               "flat); capture the head camera and check")
        yield ctx.world.hold_action()
        return
    mid_z = edge["top_z"] - 0.006
    along = np.asarray(edge["edge_direction_xy"], dtype=np.float64)  # the real edge, toward +y
    inward = np.array([-sign * along[1], sign * along[0]]) if sign > 0 else np.array([along[1], -along[0]])
    inward = inward if inward[0] * sign < 0 else -inward  # from the edge into the slab
    middle = np.array([edge["edge_x"], edge["y_center"]])
    grip_xy = middle + 0.007 * inward - 0.01 * along
    grip = np.array([grip_xy[0], grip_xy[1], mid_z])
    turn = float(edge["edge_turn_deg"])
    # 5. The other hand: fingers forward, jaw vertical, open 0.40, beside the edge, then in.
    stages.append((yield from preshape(ctx, other, 0.40)))
    outside = grip - 0.035 * np.r_[inward, 0.0]
    for name, target, speed in (("receiver_above", outside + [0.0, 0.0, 0.05], "free"),
                                ("receiver_beside", outside, "precise"),
                                ("receiver_in", grip, "precise")):
        before = np.asarray(ctx.world.eef_pose_list(other), dtype=np.float64)
        tracking = yield from servo_to(ctx, other, forward_jaw_up_pose(target, turn), max_steps=120, pos_tol=0.004,
                                       ori_tol_deg=4.0, speed=speed)
        stages.append(stage_report(name, tracking, before, ctx, other))
        if not (tracking["converged"] or tracking["position_error_m"] <= 0.008):
            finish(f"the {other} hand stopped {tracking['position_error_m'] * 100:.1f} cm short of the edge "
                   f"({stages[-1]['stop_reason']}) at stage {name}")
            yield ctx.world.hold_action()
            return
    yield from _gripper(ctx, "close_gripper", other, 0.0, 1.6, confirm_close_preload=True)
    caught = float(ctx.world.gripper_qpos_list(other)[0])
    stages.append({"stage": "receiver_close", "steps": int((ctx.result or {}).get("action_steps") or 0),
                   "aperture": round(caught, 4)})
    if caught <= 0.005:
        stages.append((yield from preshape(ctx, other, 0.40)))
        finish(f"the {other} fingers closed on nothing at the far edge (measured at x {edge['edge_x']}); "
               "the slab is still in the first hand")
        yield ctx.world.hold_action()
        return
    # 6. Release with the first hand and back it out along its fingers.
    stages.append((yield from preshape(ctx, arm, 0.40)))
    r = yield from adjust(ctx, arm, x=-sign * 0.08)
    note("giver_back_out", r)
    r = yield from adjust(ctx, arm, z=0.05)
    note("giver_lift", r)
    holding = float(ctx.world.gripper_qpos_list(other)[0]) > 0.005
    finish(None if holding else f"the slab dropped from the {other} hand after the release",
           holder=other, held=holding, holder_pads_world_m=[round(float(v), 4) for v in pads(ctx, other)],
           slab_reaches_toward="-x (left)" if sign > 0 else "+x (right)")
    yield ctx.world.hold_action()


if __name__ == "__main__":
    from tools.util.cli import run_cli

    run_cli("hand_over_slab", hand_over_slab)
