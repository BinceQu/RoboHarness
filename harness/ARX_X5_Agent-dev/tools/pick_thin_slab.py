from __future__ import annotations

import math

import numpy as np

from tools.util.motion_common import _gripper, _head_snapshot, _robot_state, _set_result
from tools.util.thin_slab import click_world, head_slab, jaw_yaws_deg, world_points, wrist_refine
from tools.util.v2_macros import (
    FINGERTIP_BELOW_GRASP_M,
    HAND_ABOVE_GRASP_M,
    hand_pose_over,
    ik_reach,
    servo_to,
    stage_report,
)

# Opening 0.40 leaves about 2.2 cm between the fingertips; the last centimetre of each
# finger is about 6 mm thick. A slab is about 1.2 cm thick at most (bread).
JAW_HALF_GAP_M = 0.011
FINGERTIP_THICKNESS_M = 0.006
MAX_JAW_OFFSET_M = 0.004

ARGUMENTS = ("image_id", "u", "v", "arm", "tip_depth_m", "opening", "lift_m", "exit_m", "exit_toward")


def pick_thin_slab(ctx, image_id: str, u: float, v: float, arm: str = "any", tip_depth_m: float = 0.045,
                   opening: float = 0.40, lift_m: float = 0.06, exit_m: float | None = None,
                   exit_toward: str = "robot", **kwargs):
    """Pick one thin slab standing on edge among neighbours (a bread slice in a rack, a plate,
    a book, a tile) by its top edge, and slide it out of the row.

    image_id/u/v: newest head capture and a 0..1000 click ON THE SLAB'S TOP EDGE.
    The tool measures the edge (direction, center, length, top height) from depth, turns
    the jaw across the slab, comes over the edge CENTER with the fingers pre-opened to
    `opening` (0.40 ~ 2 cm: room for the slab, not for its neighbours), re-measures the
    edge with the wrist camera, lowers until the fingertips are `tip_depth_m` below the
    top edge (deep: a fingertip pinch of a rounded edge slips), closes, test-lifts 2 cm,
    lifts by `lift_m` (the slab's bottom must clear its holder) and slides it out along
    its own plane by `exit_m` (default: edge length + 2 cm) toward the robot
    (`exit_toward`: "robot", "away" or "none"). Sliding along its plane passes between
    the neighbours; moving it sideways while it is still in the row knocks them over.
    arm: "left"/"right"/"any". About 60-110 steps.
    After it returns the slab HANGS from its top edge: a thin slab held this way pivots
    between the pads when swung; keep moves short and slow, or turn the hand so the slab
    lies flat (adjust_* tilt_deg 90) before carrying or handing it over.
    Returns `slab` (the measured edge), `refined` (wrist correction), `held`, `stages`;
    on failure `error` names the stage and the hand is left open above the slab.
    """
    stages: list[dict] = []
    session_id = kwargs.get("session_id")
    try:
        unknown = sorted(set(kwargs) - {"session_id"})
        if unknown:
            raise ValueError(f"pick_thin_slab has no argument(s) {unknown}; nothing was done. "
                             f"Arguments: {', '.join(ARGUMENTS)}")
        if arm not in ("left", "right", "any"):
            raise ValueError("arm must be left, right or any")
        if exit_toward not in ("robot", "away", "none"):
            raise ValueError("exit_toward must be robot, away or none")
        tip_depth_m = float(tip_depth_m)
        opening = float(opening)
        lift_m = float(lift_m)
        if not 0.015 <= tip_depth_m <= 0.07:
            raise ValueError("tip_depth_m must be 0.015..0.07 (fingertip depth below the top edge)")
        if not 0.25 <= opening <= 0.9:
            raise ValueError("opening must be 0.25..0.9")
        if not 0.0 <= lift_m <= 0.15:
            raise ValueError("lift_m must be 0..0.15")
        snapshot = _head_snapshot(ctx, {"session_id": session_id, "image_id": image_id})
        click = click_world(snapshot.depth, snapshot.intrinsic_matrix, snapshot.extrinsic_matrix, float(u), float(v))
        hands = [(snapshot.robot.get(f"eef_{side}") or {}).get("pos") for side in ("left", "right")]
        world, _, _ = world_points(snapshot.depth, snapshot.intrinsic_matrix, snapshot.extrinsic_matrix, stride=1)
        slab = head_slab(world, np.asarray(click, dtype=np.float64)[:3],
                         hands_xy=[h[:3] for h in hands if h])
        top = float(slab["top_z"])
        center = np.asarray(slab["edge_center_xy"], dtype=np.float64)
        e = np.asarray(slab["edge_direction_xy"], dtype=np.float64)
        length = float(slab["edge_length_m"])
        # Everything the fingertips pass over near the slab (neighbours, the holder).
        near = world[(np.hypot(world[:, 0] - center[0], world[:, 1] - center[1]) <= 0.10)
                     & (world[:, 2] < top + 0.10)]
        clear_z = max(top, float(np.percentile(near[:, 2], 99.5)) if len(near) else top) + 0.025
        approach_center_z = clear_z + FINGERTIP_BELOW_GRASP_M
        grasp_center_z = top - tip_depth_m + FINGERTIP_BELOW_GRASP_M

        def pose(xy, center_z, yaw):
            return hand_pose_over(np.array([xy[0], xy[1], center_z]), yaw)

        candidates = []
        for side in (("left", "right") if arm == "any" else (arm,)):
            for yaw in jaw_yaws_deg(slab["normal_xy"]):
                low = ik_reach(ctx, side, pose(center, grasp_center_z, yaw))
                high = ik_reach(ctx, side, pose(center, approach_center_z, yaw))
                if low["reachable"] and high["reachable"]:
                    candidates.append((low["max_joint_change_rad"], side, yaw))
        if not candidates:
            raise ValueError(
                f"no {'arm' if arm == 'any' else arm + ' hand'} reaches the slab's top edge at "
                f"{np.round(center, 3).tolist()} with the fingers down and the jaw across the slab")
        _, arm, yaw = min(candidates)
        if exit_m is None:
            exit_m = length + 0.02
        exit_m = float(exit_m)
        if not 0.0 <= exit_m <= 0.25:
            raise ValueError("exit_m must be 0..0.25")
    except (TypeError, ValueError, KeyError) as exc:
        _set_result(ctx, "pick_thin_slab", {"ok": False, "error": str(exc)})
        yield ctx.world.hold_action()
        return

    result = {"arm": arm, "slab": slab, "jaw_yaw_deg": yaw, "stages": stages}

    def fail(message, open_hand=True):
        result.update({"ok": False, "error": message, "held": False,
                       "action_steps": sum(s.get("steps", 0) for s in stages)})
        return result

    def move(name, target, speed, max_steps=120, abort_if_dropped=False, pos_tol=0.008):
        before = np.asarray(ctx.world.eef_pose_list(arm), dtype=np.float64)
        tracking = yield from servo_to(ctx, arm, target, max_steps=max_steps, pos_tol=pos_tol, ori_tol_deg=4.0,
                                       speed=speed, abort_if_dropped=abort_if_dropped)
        report = stage_report(name, tracking, before, ctx, arm)
        stages.append(report)
        return tracking, report

    def preshape(target):
        hold = {f"{arm}_arm": list(ctx.world.arm_qpos_list(arm))}
        steps = 0
        for steps in range(1, 16):
            yield ctx.world.make_joint_action(**hold, **{f"{arm}_gripper": target})
            if abs(float(ctx.world.gripper_qpos_list(arm)[0]) - target) < 0.05 and steps >= 3:
                break
        stages.append({"stage": "preshape", "steps": steps,
                       "aperture": round(float(ctx.world.gripper_qpos_list(arm)[0]), 3)})

    def retreat():
        here = np.asarray(ctx.world.eef_pose_list(arm), dtype=np.float64)
        if float(ctx.world.gripper_qpos_list(arm)[0]) < opening - 0.05:
            yield from preshape(opening)
        up = here.copy()
        up[2] = max(here[2], approach_center_z + HAND_ABOVE_GRASP_M)
        yield from move("retreat", up, "precise", max_steps=40)

    # 1. Over the edge center, high enough that the fingertips clear everything near it.
    hand = np.asarray(ctx.world.eef_pose_list(arm), dtype=np.float64)
    high_z = approach_center_z + HAND_ABOVE_GRASP_M
    if hand[2] < high_z - 0.01:
        rise = hand.copy()
        rise[2] = high_z
        yield from move("rise", rise, "free", max_steps=40)
    tracking, report = yield from move("approach", pose(center, approach_center_z, yaw), "free")
    if not (tracking["converged"] or tracking["position_error_m"] <= 0.012):
        _set_result(ctx, "pick_thin_slab", fail(f"approach stopped {tracking['position_error_m'] * 100:.1f} cm "
                                                f"short ({report['stop_reason']})"))
        yield ctx.world.hold_action()
        return
    yield from preshape(opening)

    # 2. Re-measure the edge from right above it with the wrist camera.
    role = f"{arm}_wrist"
    refined = None
    try:
        camera = ctx.world._official_adapter.camera(role)
        wrist = ctx.snapshots.save(session_id=str(session_id), role=role, camera=camera, robot=_robot_state(ctx))
        near_world, _, _ = world_points(wrist.depth, wrist.intrinsic_matrix, wrist.extrinsic_matrix,
                                        min_optical_depth=0.11, stride=1)
        refined = wrist_refine(near_world, slab, center)
        result["wrist_image_id"] = wrist.image_id
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        result["refine_error"] = str(exc)
    result["refined"] = refined
    start_center = center.copy()
    if refined is not None:
        center = np.asarray(refined["center_xy"], dtype=np.float64)
        if abs(refined["top_z"] - top) <= 0.02:
            top = float(refined["top_z"])
            grasp_center_z = top - tip_depth_m + FINGERTIP_BELOW_GRASP_M
    # A neighbour close on one side: move the jaw toward the free side so the finger on the
    # tight side slides down the slab's own face instead of landing on the neighbour's top.
    source = refined if refined is not None else slab
    plus, minus = source.get("neighbour_plus_normal_m"), source.get("neighbour_minus_normal_m")
    need = JAW_HALF_GAP_M + FINGERTIP_THICKNESS_M
    room = {"plus": 0.02 if plus is None else plus - need, "minus": 0.02 if minus is None else minus - need}
    offset = 0.0
    if room["minus"] < 0 < room["plus"] or (room["minus"] < 0 and room["plus"] < 0 and room["plus"] > room["minus"]):
        offset = min(-room["minus"], MAX_JAW_OFFSET_M, max(room["plus"], 0.0) or MAX_JAW_OFFSET_M)
    elif room["plus"] < 0 < room["minus"] or (room["minus"] < 0 and room["plus"] < 0 and room["minus"] > room["plus"]):
        offset = -min(-room["plus"], MAX_JAW_OFFSET_M, max(room["minus"], 0.0) or MAX_JAW_OFFSET_M)
    center = center + offset * np.asarray(slab["normal_xy"], dtype=np.float64)
    result["jaw_offset_toward_normal_m"] = round(float(offset), 4)
    if float(np.linalg.norm(center - start_center)) > 0.002:
        yield from move("align", pose(center, approach_center_z, yaw), "precise", max_steps=30, pos_tol=0.003)

    # 3. Straight down beside the slab.
    target = pose(center, grasp_center_z, yaw)
    tracking, report = yield from move("lower", target, "precise", max_steps=50, pos_tol=0.005)
    hand = np.asarray(ctx.world.eef_pose_list(arm), dtype=np.float64)
    reached_depth = top - (hand[2] - HAND_ABOVE_GRASP_M - FINGERTIP_BELOW_GRASP_M)
    result["fingertip_depth_m"] = round(float(reached_depth), 4)
    if reached_depth < 0.02:
        yield from retreat()
        _set_result(ctx, "pick_thin_slab", fail(
            f"the fingers stopped with their tips only {reached_depth * 100:.1f} cm below the top edge "
            f"({report['stop_reason']}): a finger landed on a neighbour or the holder. Re-capture and check "
            "the slab is the one clicked; a smaller opening (0.32-0.36) fits a narrower gap"))
        yield ctx.world.hold_action()
        return

    # 4. Close and prove the hold with a short lift.
    yield from _gripper(ctx, "close_gripper", arm, 0.0, 1.6, confirm_close_preload=True)
    closed = float(ctx.world.gripper_qpos_list(arm)[0])
    stages.append({"stage": "close", "steps": int((ctx.result or {}).get("action_steps") or 0),
                   "aperture": round(closed, 4)})
    if closed <= 0.005:
        yield from retreat()
        _set_result(ctx, "pick_thin_slab", fail("the fingers closed on nothing (aperture 0): the slab is not "
                                                "between them. Re-capture: it may have moved"))
        yield ctx.world.hold_action()
        return
    hand = np.asarray(ctx.world.eef_pose_list(arm), dtype=np.float64)
    test = hand.copy()
    test[2] += 0.02
    yield from move("test_lift", test, "precise", max_steps=20)
    after = float(ctx.world.gripper_qpos_list(arm)[0])
    if after <= 0.005:
        hand = np.asarray(ctx.world.eef_pose_list(arm), dtype=np.float64)
        back = hand.copy()
        back[2] -= 0.02
        yield from move("lower_back", back, "precise", max_steps=20)
        yield from retreat()
        _set_result(ctx, "pick_thin_slab", fail(
            f"the slab slipped out on the 2 cm test lift (aperture {closed:.3f} -> {after:.3f}); it was put back. "
            "Try a deeper tip_depth_m or re-capture"))
        yield ctx.world.hold_action()
        return

    # 5. Lift its bottom out of the holder, then slide it out along its own plane.
    if lift_m > 0.02:
        up = np.asarray(ctx.world.eef_pose_list(arm), dtype=np.float64).copy()
        up[2] += lift_m - 0.02
        tracking, report = yield from move("lift", up, "hold", max_steps=40, abort_if_dropped=True)
    if exit_toward != "none" and exit_m > 0:
        direction = e if exit_toward == "robot" else -e
        out = np.asarray(ctx.world.eef_pose_list(arm), dtype=np.float64).copy()
        out[:2] += exit_m * direction
        tracking, report = yield from move("slide_out", out, "hold", max_steps=60, abort_if_dropped=True)
    final = float(ctx.world.gripper_qpos_list(arm)[0])
    held = final > 0.005
    hand = np.asarray(ctx.world.eef_pose_list(arm), dtype=np.float64)
    pads = hand[:3] - np.array([0.0, 0.0, HAND_ABOVE_GRASP_M])
    result.update({
        "ok": held, "held": held, "aperture": round(final, 4),
        "pads_world_m": [round(float(x), 4) for x in pads],
        "slab_top_now_z": round(float(pads[2] + tip_depth_m - FINGERTIP_BELOW_GRASP_M), 4),
        "action_steps": sum(s.get("steps", 0) for s in stages),
        "error": None if held else ("the slab dropped while lifting or sliding out (aperture -> 0); "
                                    "check a head image before the next move"),
    })
    _set_result(ctx, "pick_thin_slab", result)
    yield ctx.world.hold_action()


if __name__ == "__main__":
    from tools.util.cli import run_cli

    run_cli("pick_thin_slab", pick_thin_slab)
