from __future__ import annotations

import numpy as np

from tools.util.geometry import quaternion_multiply

from tools.util.motion_common import _gripper, _set_result, _robot_state
from tools.util.motion_constants import GRIPPER_EMPTY_CLOSE, GRIPPER_HOLDING_MIN
from tools.util.v2_macros import (
    CONTACT_STOPS,
    descend_until_contact,
    goal_top_z,
    HAND_ABOVE_GRASP_M,
    TABLE_Z,
    ik_reach,
    servo_to,
    stage_report,
)


MAX_GRASP_OFFSET_M = 0.15
MIN_CLEARANCE_M = 0.02
YAW_TRIES_DEG = (0.0, 30.0, -30.0, 60.0, -60.0, 90.0, -90.0, 180.0)
RELEASE_GAP_M = 0.01
MAX_FOOTPRINT_M = 0.08
RELEASE_DROP_M = 0.04
TURN_MIN_CLEARANCE_M = 0.04
FALSE_CONTACT_M = 0.04
MAX_TURN_DEG = 90.0
CONTAINER_CENTER_M = 0.02   # radius of the goal-center height sample
CONTAINER_DEPTH_M = 0.03    # center this much below the surrounding top = a container
CONTAINER_BELOW_RIM_M = 0.03
PATH_STEP_M = 0.05
RELEASE_OPEN_S = 1.5  # per open attempt at release
PATH_SHORTFALL_REFUSE_M = 0.02  # refuse when the reachable travel height is this far below what clears the path          # samples of the straight path between the object and the goal


def carry_held_object(ctx, arm: str, x: float, y: float, z: float | None = None,
                      clearance_m: float = 0.10, release: bool = False,
                      held_x: float | None = None, held_y: float | None = None, **kwargs):
    """Carry what the gripper holds to world (x, y): lift, move at height, lower, optionally release.

    held_x, held_y: CURRENT world position of a reference point of the held object,
       usually its center (a bowl grasped at the rim is ~6 cm off its center). Remeasure
       after any horizontal move, rotation or slip. A pre-pick measurement is reusable
       only if that point's world XY has not changed, e.g. a verified purely vertical
       lift without slip. The offset is computed from the current hand position, not
       the hand pose when the old image was captured. Then x, y is where that reference
       point should end up: the tool adds the current hand-to-object offset itself.
    x, y without held_x/held_y: world target of the hand itself.
    z: final world height of the hand; omit to estimate a placement height, not verified contact.
       This is not a precision insertion or peg-threading tool. After a
       close_gripper grasp the tool captures the current head RGB-D observation and uses
       only that observation to estimate the goal. If the goal is hidden or its depth is
       unavailable, it asks for a clear current view or an explicit measured hand z and moves nothing.
       It stops
       with the held object's bottom 1 cm above the highest point under it (the rim of a
       bowl below, the top of a block), assuming the object was picked from the table;
       `placement` reports it. Into a container (goal center well below its walls) it travels
       above the rim and releases inside, 3 cm below the rim or just above the floor
       (`placement.container`). Otherwise it descends 1.5 cm at a time and stops at the
       first light contact. It never presses down: light objects tip instead of resisting.
       For fitting parts, use release: false, inspect fresh images and measure the feature
       centers and orientation before any further descent or release. Reaching the hand
       target does not verify that the object is seated or that a peg entered its hole.
    clearance_m: the hand travels this much above both the start and the final height; where
       the arm cannot lift that high it uses the highest reachable clearance (>= 2 cm) and
       reports it as `clearance_used_m`.
    release: open the gripper at the end and lift the hand 6 cm clear.
    Motion commands preserve the hand's current orientation, but the object can pivot or slip.
    If the goal is
    reachable only with the wrist turned about vertical (up to 90 deg, turned while lifting, >= 4 cm
    clearance); then `wrist_yaw_change_deg` reports the turn and the offset turns with it.
    `wrist_yaw_change_deg` is an output field, not an accepted input argument.
    Carrying moves up to 2.5 cm / 0.07 rad per step (a lost object is reported),
    the final descent 1.2 cm per step: a 30 cm carry costs about 30-50 steps.
    Each stage is reported; the call stops at the first stage that fails.
    A blocked move does not confirm that the object remains held. `released` reports
    the requested gripper opening, not a verified object placement; inspect fresh images.
    """
    stages = []
    try:
        # Unknown arguments were silently ignored (Qwen stack_blocks-0 11-02: invented carry arguments,
        # the object was neither lowered nor released).
        unknown = sorted(set(kwargs) - {"session_id"})
        if unknown:
            raise ValueError(f"carry_held_object has no argument(s) {unknown}; nothing was done. Arguments: arm, x, y, z, clearance_m, release, held_x, held_y")
        if arm not in ("left", "right"):
            raise ValueError("arm must be left or right")
        start = np.asarray(ctx.world.eef_pose_list(arm), dtype=np.float64)
        offset = np.zeros(2)
        if (held_x is None) != (held_y is None):
            raise ValueError("give both held_x and held_y, or neither")
        if held_x is not None:
            offset = start[:2] - np.array([float(held_x), float(held_y)])
            if np.linalg.norm(offset) > MAX_GRASP_OFFSET_M:
                raise ValueError(
                    f"held point ({held_x}, {held_y}) is {np.linalg.norm(offset) * 100:.0f} cm from the hand "
                    f"{np.round(start[:2], 3).tolist()}; pass the held object's center measured in its current pose")
        goal_x, goal_y = float(x), float(y)
        x, y = goal_x + offset[0], goal_y + offset[1]
        floor_z = TABLE_Z + HAND_ABOVE_GRASP_M - 0.03
        final_z = float(z) if z is not None else floor_z
        placement = None
        rim_clear_z = None
        grasp_z = (getattr(ctx.world, "grasp_hand_z", None) or {}).get(arm)
        geometry_session = kwargs.get("session_id") or "carry_geometry"
        geometry_sequence = None
        if z is not None and grasp_z is not None and float(z) < float(grasp_z) - 0.03:
            # z is the HAND height (Qwen arrange_largest_number-1 11-02 passed the pad top 0.771: the
            # held digit hit the table, the stop was reported as a reach failure and it fell short).
            raise ValueError(
                f"z {float(z):.3f} is the final HAND height; the hand held this object from the table at "
                f"z {float(grasp_z):.3f}, so more than 3 cm lower pushes it into the table (unless it was picked from a raised surface). Omit z to "
                f"estimate a placement height above the surface below (not verified contact), or pass a hand height >= {float(grasp_z):.3f}")
        if grasp_z is not None:
            # A stack or a container can change after any placement. Never infer
            # its present height from a historical image that happened to be clear.
            camera = ctx.world._official_adapter.camera("head", require_depth=True)
            current_geometry = ctx.snapshots.save(
                session_id=str(geometry_session), role="head", camera=camera,
                robot=_robot_state(ctx))
            geometry_sequence = int(current_geometry.sequence)
        if z is None and grasp_z is not None:
            # Release with the held object's bottom RELEASE_GAP_M above the highest point
            # under its footprint at the goal (e.g. the rim of the bowl below), instead
            # of pressing down until contact: light objects tip rather than resist.
            # Held object's footprint radius ~ grasp offset (a rim grasp sits at the radius),
            # capped: rdhint-sbr-s1-15-c passed a far held point and the wide search found 0.935 m.
            footprint = min(MAX_FOOTPRINT_M, max(0.025, float(np.linalg.norm(offset)) + 0.005))
            top, seen_in = goal_top_z(ctx, geometry_session, float(x) - offset[0],
                                      float(y) - offset[1], footprint, min_sequence=geometry_sequence)
            if top is None:
                raise ValueError(
                    "The current head RGB-D observation cannot measure the goal surface; "
                    "historical images may predate a placement and are not used. Nothing was moved. "
                    "Clear the view of the target and retry, or provide an explicit hand z measured "
                    "from the current scene (not the object's surface height).")
            if top is not None:
                hang = grasp_z - TABLE_Z
                final_z = max(floor_z, top + RELEASE_GAP_M + hang)
                placement = {"goal_top_z": round(top, 4), "held_bottom_below_hand_m": round(hang, 4),
                             "footprint_radius_m": round(footprint, 3), "measured_in": seen_in}
                # Into a container: the goal center lies well below the highest point around it
                # (the walls). Release inside, the bottom CONTAINER_BELOW_RIM_M below the rim (or
                # just above the floor), and travel above the rim (self-test 11-01: the box wall
                # was taken as the support and a shoe was released on top of it).
                center, _ = goal_top_z(ctx, geometry_session, float(x) - offset[0],
                                       float(y) - offset[1], CONTAINER_CENTER_M, min_sequence=geometry_sequence)
                if center is not None and center < top - CONTAINER_DEPTH_M:
                    rim_clear_z = top + RELEASE_GAP_M + hang
                    # Lower toward the floor and stop at the first contact below the rim: a bowl of the
                    # same size nests ~2 cm above the one below, far under its rim (stack_bowls self-test
                    # 11-01: released 1 cm over the rim, it dropped 4-6 cm and landed tilted).
                    final_z = max(floor_z, center + RELEASE_GAP_M + hang)
                    placement.update({"container": True, "floor_z": round(center, 4), "rim_z": round(top, 4)})
        # Objects between the start and the goal: the held object hangs below the hand, and a travel
        # height that only clears start/release/rim dragged a doll hanging 27 cm below the hand into
        # the next doll (Qwen sort_nesting_dolls-1 11-02, "lost during the move").
        path_clear_z, path_top = None, None
        if grasp_z is not None:
            hang_m = float(grasp_z) - TABLE_Z
            a_xy, b_xy = start[:2] - offset, np.array([goal_x, goal_y])
            length = float(np.linalg.norm(b_xy - a_xy))
            radius = min(MAX_FOOTPRINT_M, max(0.025, float(np.linalg.norm(offset)) + 0.005))
            tops = []
            for d in np.arange(radius + 0.04, length - radius - 0.02, PATH_STEP_M):
                p_xy = a_xy + (b_xy - a_xy) * d / length
                top_here, seen_here = goal_top_z(ctx, geometry_session, float(p_xy[0]), float(p_xy[1]), radius,
                                               min_sequence=geometry_sequence)
                if top_here is not None:
                    tops.append((top_here, seen_here, p_xy))
            if tops:
                top_here, seen_here, p_xy = max(tops, key=lambda item: item[0])
                if top_here > TABLE_Z + 0.01:
                    path_clear_z = top_here + RELEASE_GAP_M + hang_m
                    path_top = {"top_z": round(float(top_here), 4), "at_xy": np.round(p_xy, 3).tolist(),
                                "measured_in": seen_here, "held_bottom_below_hand_m": round(hang_m, 4)}
        path_note = {}

        def plan_for(quat, yaw=0.0):
            """Release, travel and lift poses with the hand at `quat`; ValueError if unreachable.
            A wrist turn by `yaw` about vertical turns the hand-to-object offset with it."""
            nonlocal x, y
            c, s_ = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
            x = goal_x + c * offset[0] - s_ * offset[1]
            y = goal_y + s_ * offset[0] + c * offset[1]
            release_z = final_z
            lowered = None
            low = np.concatenate([[float(x), float(y), release_z], quat])
            reach = ik_reach(ctx, arm, low)
            if not reach["reachable"] and placement is not None:
                # Far from the shoulder the release height (high on a stack) can be out of reach.
                # Release up to RELEASE_DROP_M lower: a nesting object sinks below the rim anyway
                # and the contact-stopping descent ends earlier on a solid top.
                for lower_z in np.arange(release_z - 0.01, release_z - RELEASE_DROP_M - 1e-9, -0.01):
                    candidate = np.concatenate([[float(x), float(y), lower_z], quat])
                    if ik_reach(ctx, arm, candidate)["reachable"]:
                        lowered = round(float(release_z - lower_z), 3)
                        release_z, low = float(lower_z), candidate
                        reach = {"reachable": True}
                        break
            if not reach["reachable"]:
                why = (f" (release height = highest point under the object at the goal {placement['goal_top_z']} "
                       f"+ object hanging {placement['held_bottom_below_hand_m']} m below the hand + "
                       f"{RELEASE_GAP_M} m)" if placement else "")
                raise ValueError(
                    f"{arm} hand cannot reach the release pose {np.round(low[:3], 3).tolist()}{why} "
                    f"(IK error {reach['position_error_m']} m, {reach.get('orientation_error_deg', 0)} deg; the held "
                    f"orientation must be kept within 5 deg); use the other arm or a goal nearer this arm's shoulder (check_reach with "
                    f"keep_hand_orientation=true tests hand positions with the held orientation)")
            # Travel as high as asked if the arm can, else at the highest reachable height
            # (down to MIN_CLEARANCE_M): far from the shoulder the arm cannot lift as high.
            # The floor of the travel height is where the hand was when the object still stood on its
            # support (the grasp height), not wherever the hand is now: a hand already lifted high made
            # start + clearance unreachable, the carry was refused, and a manual move hit the open lid
            # (Qwen fill_egg_holder-2, 11-02). A hand above the needed height comes down first.
            start_floor = float(grasp_z) if grasp_z is not None else float(start[2])
            base_z = max(start_floor, release_z, rim_clear_z or 0.0)
            bases = ([max(base_z, path_clear_z)] if path_clear_z and path_clear_z > base_z else []) + [base_z]
            high = None
            for level in bases:
                for clearance in np.arange(float(clearance_m), MIN_CLEARANCE_M - 1e-9, -0.01):
                    pose = np.concatenate([[float(x), float(y), level + clearance], quat])
                    lift_pose = np.concatenate([start[:2], [level + clearance], quat])
                    if ik_reach(ctx, arm, pose)["reachable"] and ik_reach(ctx, arm, lift_pose)["reachable"]:
                        high, travel_z, used_clearance = pose, level + clearance, round(float(clearance), 3)
                        break
                if high is not None:
                    path_note.clear()
                    if path_top and path_clear_z - travel_z > PATH_SHORTFALL_REFUSE_M:
                        # Travelling low dragged the held object into the obstacle and the stop read like a
                        # reach limit (Qwen classify_objects_by_language-5 11-02: a watch hung 0.16 m under the
                        # hand, the basket wall needed z 1.03, the arm travelled at 0.95; ~190 steps lost).
                        raise ValueError(
                            f"the held object hangs {path_top['held_bottom_below_hand_m']:.2f} m below the hand and "
                            f"something reaching z {path_top['top_z']:.3f} (measured in {path_top['measured_in']}) "
                            f"stands on the path at {path_top['at_xy']}: the hand must travel at z >= "
                            f"{path_clear_z:.3f} to clear it, and this arm reaches only z {travel_z:.3f} there with "
                            "this hand orientation; nothing was moved. Re-grasp the object closer to its bottom (shorter hang), "
                            "carry around the obstacle in steps, tilt the hand, or use the other arm")
                    if path_top and level < max(bases):
                        path_note["path_warning"] = (
                            f"the held object hangs {path_top['held_bottom_below_hand_m']:.2f} m below the hand and "
                            f"something {path_top['top_z'] - TABLE_Z:.2f} m tall stands on the path at "
                            f"{path_top['at_xy']}; the arm cannot travel high enough to clear it, so the object may "
                            "hit it: carry around it in steps, re-grasp lower on the object, or use the other arm")
                    break
            if high is None:
                # Say which pose fails: check_reach tests only the goal itself (self-test 11-01).
                top_z = base_z + MIN_CLEARANCE_M
                goal_ok = ik_reach(ctx, arm, np.concatenate([[float(x), float(y), top_z], quat]))["reachable"]
                where = (f"above the start {np.round(start[:2], 3).tolist()}" if goal_ok
                         else f"above the goal {np.round([x, y], 3).tolist()}")
                raise ValueError(
                    f"{arm} hand can reach the release pose {np.round(low[:3], 3).tolist()} but not the travel "
                    f"height z {top_z:.3f} {where} (it must pass {MIN_CLEARANCE_M * 100:.0f} cm above "
                    f"z {base_z:.3f}, the highest of the grasp height, release and any container rim). Move there with "
                    "adjust_* in steps, pass a lower z, or use the other arm.")
            return low, release_z, high, travel_z, used_clearance, lowered

        # The held object (block, bowl, ...) stays level under a rotation about world z, so if
        # the grasp orientation cannot reach, try turning the wrist about z (rdhint-skr-s0-22-a:
        # a 17 deg grasp yaw kept the right hand from the stack; the agent fixed it by hand).
        first_error, turn_error, yaw_used = None, None, 0.0
        for yaw in YAW_TRIES_DEG:
            half = np.radians(yaw) / 2.0
            quat = quaternion_multiply(np.array([np.cos(half), 0.0, 0.0, np.sin(half)]), start[3:])
            try:
                low, final_z, high, travel_z, used_clearance, lowered = plan_for(quat, yaw)
                # A wrist turn swings the forearm and the held object: it happens above the start,
                # after lifting straight up, so judge it by how far the hand rises there (self-test
                # 11-01: a 180 deg turn 2 cm above the table knocked over a placed doll; Qwen
                # classify_objects 11-02: refusing turns 18 cm up because the clearance over the
                # baskets was 2 cm blocked 6 of 11 carries).
                lifted = float(travel_z) - (float(grasp_z) if grasp_z is not None else float(start[2]))
                if yaw and (lifted < TURN_MIN_CLEARANCE_M or abs(yaw) > MAX_TURN_DEG):
                    turn_error = turn_error or ValueError(
                        f"the goal is reachable only with the wrist turned {yaw:.0f} deg, and the hand can rise only "
                        f"{lifted * 100:.0f} cm above the start to turn, which would swing the held object across "
                        "the table; use the other arm, a nearer goal, or turn the wrist yourself first "
                        "(adjust_* yaw_world) where there is room")
                    continue
                yaw_used = yaw
                break
            except ValueError as exc:
                first_error = first_error or exc
        else:
            raise turn_error or first_error
        if placement is not None and lowered:
            placement["release_lowered_m"] = lowered
    except (TypeError, ValueError) as exc:
        _set_result(ctx, "carry_held_object", {"ok": False, "error": str(exc), "arm": arm})
        yield ctx.world.hold_action()
        return

    def fail(message):
        # Keep the plan context in failed results too: a blocked stop with the travel height and the
        # obstacle tells contact from a reach limit (Qwen classify_objects_by_language-5 11-02).
        _set_result(ctx, "carry_held_object", {
            "ok": False, "error": message, "arm": arm, "stages": stages,
            "travel_z": round(float(travel_z), 4), "clearance_used_m": used_clearance,
            **({"path_obstacle": path_top} if path_top else {}), **path_note,
            "placement": placement,
            "gripper_qpos_before": [grip_start],
            "gripper_qpos_after": [float(ctx.world.gripper_qpos_list(arm)[0])],
            "action_steps": sum(s["steps"] for s in stages)})

    # A wrist turn happens above the start after lifting straight up, not while crossing the table.
    lift = np.concatenate([start[:2], [travel_z], high[3:]])
    plan = (("lift", lift, False), ("move", high, False), ("lower", low, z is None))
    straight_up = np.concatenate([start[:2], [travel_z], start[3:]])
    if yaw_used and ik_reach(ctx, arm, straight_up)["reachable"]:
        plan = (("lift", straight_up, False), ("turn", lift, False)) + plan[1:]
    grip_start = float(ctx.world.gripper_qpos_list(arm)[0])
    for name, pose, contact_ok in plan:
        before = np.asarray(ctx.world.eef_pose_list(arm), dtype=np.float64)
        if contact_ok:
            # Contact counts only near the geometric release height (self-test 11-01: a lag 2 cm
            # above it released a tall doll 3 cm over the table).
            zone = float(pose[2]) + 0.012 if placement is not None else None
            if placement is not None and placement.get("container"):
                zone = float(rim_clear_z) + 0.002  # any contact below the rim is the container
            tracking = yield from descend_until_contact(ctx, arm, pose, contact_zone_z=zone)
        else:
            tracking = yield from servo_to(ctx, arm, pose, max_steps=160,
                                           speed="precise" if name == "lower" else "hold", abort_if_dropped=True)
        report = stage_report(name, tracking, before, ctx, arm)
        stages.append(report)
        # Aperture collapse can lag physical loss; this is a detection boundary, not a timestamp.
        grip_now = float(ctx.world.gripper_qpos_list(arm)[0])
        report["gripper_qpos_after"] = [grip_now]
        if grip_start > GRIPPER_HOLDING_MIN and grip_now <= GRIPPER_EMPTY_CLOSE:
            fail(f"the gripper is fully closed after the {name} stage (aperture {grip_start:.2f} -> "
                 f"{grip_now:.2f}): possible object loss, or a thin part turned edge-on and is still "
                 "pinched. Any loss may have happened earlier; aperture alone does not establish "
                 "when it happened. No release was commanded. Check a wrist and a head image "
                 "before the next move.")
            yield ctx.world.hold_action()
            return
        arrived = bool(tracking["converged"]) or tracking["position_error_m"] <= 0.015
        if contact_ok and tracking["stop_reason"] in ("contact", *CONTACT_STOPS):
            report["stopped_on_contact"] = True
            report["descents_m"] = tracking["descents_m"]
            arrived = True
            # Without a geometric release height, a "contact" far above anything ever seen at the
            # goal is the other arm or controller lag, not a support (self-test 11-01: a T-block was
            # released 13 cm above the table).
            if placement is None and grasp_z is not None:
                bottom = float(ctx.world.eef_pose_list(arm)[2]) - (grasp_z - TABLE_Z)
                seen, _ = goal_top_z(ctx, geometry_session, goal_x, goal_y, 0.03,
                                     min_sequence=geometry_sequence)
                support = seen if seen is not None else TABLE_Z
                if bottom > support + FALSE_CONTACT_M:
                    fail(f"the lowering stopped with the held object's bottom at z {bottom:.3f}, {bottom - support:.2f} m "
                         f"above the highest surface seen at the goal ({support:.3f}): something else (the other arm?) "
                         "is in the way; nothing was released. Capture an image, clear the path and retry.")
                    yield ctx.world.hold_action()
                    return
        if not arrived:
            hint = (" The arm reached its kinematic limit here. Use the "
                    "other arm or a goal nearer this arm's shoulder."
                    if str(tracking["stop_reason"]).startswith("ik_failed") else "")
            if str(tracking["stop_reason"]).startswith("stalled") or tracking["stop_reason"] in CONTACT_STOPS:
                # The planned poses passed IK, so a stall is the hand or the held object pressing on something
                # (Qwen fill_egg_holder-3 11-03: a finger on the open lid 6 cm above the release was reported as
                # a kinematic limit; the agent then believed the arm could not reach low over the holder).
                hint = (" The planned poses are reachable, so the hand or the held object is probably pressing on "
                        "something (an obstacle, a lid or container wall, the other arm; anything seen on the path is in "
                        "path_obstacle/placement), not a reach limit.")
            fail(f"{name} stage stopped {tracking['position_error_m'] * 100:.1f} cm short "
                 f"({tracking['stop_reason']}); the hand is at {report['hand_world_m']}.{hint} "
                 "No release was commanded; this does not confirm the object is still held. "
                 "Check a wrist and a head image before retrying the same move.")
            yield ctx.world.hold_action()
            return
    released = None
    if release:
        yield from _gripper(ctx, "open_gripper", arm, 1.0, RELEASE_OPEN_S)
        open_steps = int((ctx.result or {}).get("action_steps") or 0)
        # Tasks check grippers >= 0.8 open; a short open stopped at 0.773 (self-test 11-01).
        if float(ctx.world.gripper_qpos_list(arm)[0]) < 0.9:
            # Fingers at table height cannot open: a 3 s wait cost 75 steps (Qwen build_tower-4 11-03).
            # Lift 1 cm first, then open again.
            here = np.asarray(ctx.world.eef_pose_list(arm), dtype=np.float64)
            up = yield from servo_to(ctx, arm, np.concatenate([here[:2], [here[2] + 0.01], here[3:]]),
                                     max_steps=6, speed="free")
            open_steps += int(up.get("action_steps") or 0)
            yield from _gripper(ctx, "open_gripper", arm, 1.0, RELEASE_OPEN_S)
            open_steps += int((ctx.result or {}).get("action_steps") or 0)
        released = dict(ctx.result or {})
        stages.append({"stage": "release", "steps": open_steps,
                       "gripper_qpos_after": released.get("gripper_qpos_after")})
        if float(ctx.world.gripper_qpos_list(arm)[0]) < 0.8:
            path_note["release_warning"] = (
                f"the fingers opened only to {float(ctx.world.gripper_qpos_list(arm)[0]):.2f}: something blocks them "
                "(table, container wall); the object may still be pinched - check a wrist image")
        here = np.asarray(ctx.world.eef_pose_list(arm), dtype=np.float64)
        retreat = np.concatenate([here[:2], [here[2] + 0.06], here[3:]])
        tracking = yield from servo_to(ctx, arm, retreat, max_steps=20, speed="free")
        stages.append(stage_report("retreat", tracking, here, ctx, arm))
    end = np.asarray(ctx.world.eef_pose_list(arm), dtype=np.float64)
    _set_result(ctx, "carry_held_object", {
        "ok": True, "error": None, "arm": arm, "stages": stages,
        "hand_world_m": [round(float(v), 4) for v in end[:3]],
        "hand_target_xy_m": [round(x, 4), round(y, 4)],
        "clearance_used_m": used_clearance,
        **({"path_obstacle": path_top} if path_top else {}), **path_note,
        "wrist_yaw_change_deg": yaw_used,
        "placement": placement,
        "grasp_offset_xy_m": [round(float(v), 4) for v in offset],
        # Without held_x/held_y the HAND goes to x, y and the object lands wherever it hangs from the
        # fingers (Qwen play_tic_tac_toe-0 11-02: a ring held at its band landed 2.5 cm off the cell,
        # the result looked like success and the agent never checked).
        **({"target_is_hand": "held_x/held_y not given: x, y was the HAND target; the object sits "
            "wherever it was held relative to the fingers. Measure the object now (measure_points on a "
            "new head capture) and compare its center with your target before relying on it."}
           if held_x is None else {}),
        "action_steps": sum(int(s["steps"]) for s in stages),
        "released": bool(release),
    })
    yield ctx.world.hold_action()


if __name__ == "__main__":
    from tools.util.cli import run_cli

    run_cli("carry_held_object", carry_held_object)
