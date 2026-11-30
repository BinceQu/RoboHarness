from __future__ import annotations

import numpy as np

from tools.util.motion_common import _gripper, _head_snapshot, _set_result
from tools.util.slab_moves import adjust, axes, head_world, move_hand, pads, preshape, slot_from_depth, yaw_to_align
from tools.util.thin_slab import click_on_height, world_points
from tools.util.v2_macros import ik_reach

ARGUMENTS = ("image_id", "u", "v", "arm", "hang_m", "lower_m")


def _episode_head_snapshots(ctx, session_id, exclude="", limit=8):
    store = ctx.snapshots
    directory = store._directory(str(session_id)) if session_id else None
    if directory is None:
        return []
    episode, out = ctx.world.episode_id(), []
    for path in sorted(directory.glob("img_*.json")):
        if path.stem == exclude:
            continue
        try:
            snapshot = store.load(str(session_id), path.stem)
        except (FileNotFoundError, KeyError, ValueError):
            continue
        if snapshot.role == "head" and str(snapshot.episode_id) == episode:
            out.append(snapshot)
        if len(out) >= limit:
            break
    return out


def insert_slab(ctx, image_id: str, u: float, v: float, arm: str | None = None, hang_m: float = 0.115,
                lower_m: float | None = None, **kwargs):
    """Put a thin slab, held FLAT by one edge with the fingers horizontal (as hand_over_slab
    leaves it), upright into a long narrow slot (a toaster slot, a rack or card slot).

    image_id/u/v: a head capture and a 0..1000 click INSIDE the slot opening, taken while the
    slot is not hidden by an arm or by a slab already standing in the next slot (the toaster does
    not move: the first capture of the episode is a good choice). The tool measures the slot (center, long axis, rim height),
    carries the flat slab over it with its bottom hang_m (0.115: the slab's size below the
    pads) + 2 cm above the rim, turns it upright over the slot (it hangs from its edge), turns
    the hand so the slab lies along the slot, then lowers until the gripper closes, downward
    motion stalls, or the height limit is reached. It opens the hand, backs out and lifts.
    Those stop conditions do not establish that the slab reached the slot bottom.
    lower_m: limit the lowering (default: down to 1 cm above the rim for the pads).
    arm: the holding hand (default: the one whose gripper is part-closed). About 70-110 steps.
    Check a head image afterwards: the slab should stand in the slot.
    """
    stages: list[dict] = []
    session_id = kwargs.get("session_id")
    result: dict = {"stages": stages}

    def finish(error=None, **extra):
        result.update(extra)
        result.update({"ok": error is None, "error": error,
                       "action_steps": sum(int(s.get("steps", 0) or 0) for s in stages)})
        _set_result(ctx, "insert_slab", result)

    def note(name, r):
        stages.append({"stage": name, "steps": int(r.get("action_steps") or r.get("steps") or 0),
                       "error": r.get("error"), "warning": r.get("warning")})
        return r.get("error")

    try:
        unknown = sorted(set(kwargs) - {"session_id"})
        if unknown:
            raise ValueError(f"insert_slab has no argument(s) {unknown}; nothing was done. "
                             f"Arguments: {', '.join(ARGUMENTS)}")
        if arm is None:
            holding = [a for a in ("left", "right") if 0.005 < float(ctx.world.gripper_qpos_list(a)[0]) < 0.3]
            if len(holding) != 1:
                raise ValueError("pass arm: cannot tell which hand holds the slab")
            arm = holding[0]
        if arm not in ("left", "right"):
            raise ValueError("arm must be left or right")
        a = axes(ctx, arm)
        if abs(a["fingers"][2]) > 0.35 or abs(a["jaw"][2]) < 0.8:
            raise ValueError(
                f"the {arm} hand must hold the slab flat by an edge: fingers horizontal and jaw vertical "
                f"(now fingers {np.round(a['fingers'], 2).tolist()}, jaw {np.round(a['jaw'], 2).tolist()}); "
                "use hand_over_slab")
        slot, used_image, first_error = None, None, None
        # The head camera does not move: the same click means the same place in every head capture.
        # When an arm or a standing slab hides part of the slot here, try this episode's other
        # head captures, oldest first.
        for snapshot in [_head_snapshot(ctx, {"session_id": session_id, "image_id": image_id}),
                         *_episode_head_snapshots(ctx, session_id, exclude=str(image_id))]:
            try:
                world, _, _ = world_points(snapshot.depth, snapshot.intrinsic_matrix, snapshot.extrinsic_matrix, stride=1)
                click = click_on_height(snapshot.depth, snapshot.intrinsic_matrix, snapshot.extrinsic_matrix,
                                        float(u), float(v))
                slot = slot_from_depth(world, click)
                used_image = snapshot.image_id
                break
            except ValueError as exc:
                first_error = first_error or exc
        if slot is None:
            raise first_error
        result["slot_image_id"] = used_image
    except (TypeError, ValueError, KeyError) as exc:
        _set_result(ctx, "insert_slab", {"ok": False, "error": str(exc)})
        yield ctx.world.hold_action()
        return
    result.update({"arm": arm, "slot": slot})
    fingers_xy = a["fingers"][:2] / (np.linalg.norm(a["fingers"][:2]) or 1.0)
    center = np.asarray(slot["center_xy"], dtype=np.float64)
    rim = float(slot["rim_z"])
    # The slab swings down on the side it reaches toward (the giver's side): anything standing
    # there (a slab already in the next slot) must stay below its lowest edge during the swing.
    reach = -1.0 if arm == "right" else 1.0
    now, now_id = head_world(ctx, session_id)
    hands = [pads(ctx, side) for side in ("left", "right")]
    swept = now[((now[:, 0] - center[0]) * reach > 0.005) & ((now[:, 0] - center[0]) * reach < 0.13)
                & (np.abs(now[:, 1] - center[1]) < 0.08) & (now[:, 2] > rim - 0.05)]
    for h in hands:
        swept = swept[np.linalg.norm(swept - h, axis=1) > 0.18]
    obstacle = float(np.percentile(swept[:, 2], 99)) if len(swept) > 30 else rim
    result["swept_obstacle_top_z"] = round(obstacle, 4)
    result["obstacle_image_id"] = now_id
    travel_z = max(rim, obstacle) + float(hang_m) + 0.02
    # The pad sits about 1 cm behind the slab's middle along the fingers (hand_over_slab grip).
    pad_xy = center - 0.01 * fingers_xy
    # Highest reachable travel height up to the wanted one.
    hand_now = a["hand"]
    lowest_ok = max(rim, obstacle) + float(hang_m) - 0.005
    for height in np.arange(travel_z, lowest_ok, -0.005):
        pose = hand_now.copy()
        pose[:3] = np.r_[pad_xy - 0.12 * fingers_xy, height]
        if ik_reach(ctx, arm, pose)["reachable"]:
            travel_z = float(height)
            break
    else:
        finish(f"the {arm} hand cannot hold the flat slab high enough over the slot (needs the pads at z "
               f"{max(rim, obstacle) + hang_m:.3f}+; something {obstacle - rim:.3f} m above the rim stands where "
               "the slab swings down: fill the slot on the other side first)")
        yield ctx.world.hold_action()
        return
    result["travel_pads_z"] = round(travel_z, 4)

    def held():
        return float(ctx.world.gripper_qpos_list(arm)[0]) > 0.005

    def stop_if_grip_lost(stage):
        if held():
            return False
        finish(f"the gripper closed while {stage}; the slab may have dropped or rotated in the fingers. "
               "Inspect a fresh head and wrist image before moving again.", placement_verified=False)
        return True

    # 1. Up, then over the slot, still flat.
    p = pads(ctx, arm)
    if p[2] < travel_z - 0.005:
        r = yield from move_hand(ctx, arm, [0.0, 0.0, travel_z - p[2]])
        note("raise_flat", r)
    p = pads(ctx, arm)
    r = yield from move_hand(ctx, arm, [float(pad_xy[0] - p[0]), float(pad_xy[1] - p[1]), 0.0])
    note("over_slot_flat", r)
    if not held():
        finish(f"the slab dropped while carried flat to the slot: {r.get('error')}")
        yield ctx.world.hold_action()
        return
    # 2. Turn it upright: roll about the fingers so the slab swings down below the pads.
    roll = 90.0 if arm == "left" else -90.0
    for _ in range(6):  # 15 deg steps: a fast 90 deg swing throws a thin slab out of the fingers
        r = yield from adjust(ctx, arm, roll=roll / 6.0)
        note("hang_upright", r)
        if stop_if_grip_lost("turning the slab upright"):
            yield ctx.world.hold_action()
            return
    after = axes(ctx, arm)
    if abs(after["jaw"][2]) > 0.4:  # the roll went the other way: undo and turn back
        r = yield from adjust(ctx, arm, roll=-2 * roll)
        note("hang_upright_other_way", r)
    if not held():
        finish(f"the slab dropped while turning it upright: {r.get('error')}")
        yield ctx.world.hold_action()
        return
    # 3. Lay the slab along the slot (turn about the vertical) and re-center slowly.
    f_now = axes(ctx, arm)["fingers"][:2]
    turn = yaw_to_align(f_now, slot["axis_xy"])
    if abs(turn) > 1.0:
        r = yield from adjust(ctx, arm, yaw_world=turn)
        note("align_with_slot", r)
        if stop_if_grip_lost("turning to align with the slot"):
            yield ctx.world.hold_action()
            return
    f_now = axes(ctx, arm)["fingers"][:2]
    f_now = f_now / (np.linalg.norm(f_now) or 1.0)
    p = pads(ctx, arm)
    target = center - 0.01 * f_now
    if float(np.hypot(*(target - p[:2]))) > 0.003:
        r = yield from adjust(ctx, arm, x=float(target[0] - p[0]), y=float(target[1] - p[1]), pos_tol=0.003)
        note("center_over_slot", r)
        if stop_if_grip_lost("centering above the slot"):
            yield ctx.world.hold_action()
            return
    # 4. Hang the slab just above the rim and measure where it really is across the slot (the
    #    slot is often only a few mm wider than the slab): the slab's points between the rim and
    #    the pads, inside the slot footprint, seen by a fresh head capture.
    normal = np.array([-slot["axis_xy"][1], slot["axis_xy"][0]])
    hover = rim + float(hang_m) + 0.015
    p = pads(ctx, arm)
    if p[2] > hover + 0.003:
        r = yield from adjust(ctx, arm, z=hover - p[2], pos_tol=0.004)
        note("hover_above_rim", r)
        if stop_if_grip_lost("moving above the rim"):
            yield ctx.world.hold_action()
            return
    for attempt in range(2):
        p = pads(ctx, arm)
        world2, image2 = head_world(ctx, session_id)
        rel = world2[:, :2] - center
        box = (np.abs(rel @ np.asarray(slot["axis_xy"])) < slot["length_m"] / 2 + 0.02) & (np.abs(rel @ normal) < 0.05)
        box &= (world2[:, 2] > rim + 0.004) & (world2[:, 2] < p[2] - 0.03)
        if np.count_nonzero(box) < 30:
            result["alignment"] = {"image_id": image2, "seen_points": int(np.count_nonzero(box))}
            break
        across = rel[box] @ normal
        # The head camera sees the slab's face toward it; its middle is half a thickness further.
        camera_side = 1.0 if (center @ normal) > 0 else -1.0
        offset = float(np.median(across)) + camera_side * 0.006
        result["alignment"] = {"image_id": image2, "slab_offset_across_slot_m": round(offset, 4),
                               "seen_points": int(np.count_nonzero(box))}
        if abs(offset) < 0.002:
            break
        r = yield from adjust(ctx, arm, x=float(-offset * normal[0]), y=float(-offset * normal[1]), pos_tol=0.002)
        note("align_across_slot", r)
        if stop_if_grip_lost("aligning across the slot"):
            yield ctx.world.hold_action()
            return
    # 5. Lower in short steps; a closed gripper or stalled hand does not prove placement.
    floor = rim + 0.01 if lower_m is None else pads(ctx, arm)[2] - float(lower_m)
    lowered = 0.0
    stop = "reached the lowest pads height; the slab's position and depth are unverified"
    while pads(ctx, arm)[2] > floor + 0.002:
        step = min(0.015, pads(ctx, arm)[2] - floor)
        z0 = pads(ctx, arm)[2]
        r = yield from adjust(ctx, arm, z=-step, pos_tol=0.004)
        note("lower", r)
        lowered += z0 - pads(ctx, arm)[2]
        if not held():
            stop = ("the gripper closed during lowering: the slab may have settled in the slot, "
                    "caught on the rim, or fallen; its position and depth are unverified")
            break
        if z0 - pads(ctx, arm)[2] < 0.5 * step:
            stop = ("downward motion was blocked: the slab may have reached the bottom, "
                    "hit the rim, or the arm may be blocked; its position and depth are unverified")
            break
    result["lowered_m"] = round(float(lowered), 4)
    result["lowering_stop"] = stop
    # 6. Let go and back out along the fingers.
    yield from _gripper(ctx, "open_gripper", arm, 1.0, 1.2)
    stages.append({"stage": "open", "steps": int((ctx.result or {}).get("action_steps") or 0)})
    f3 = axes(ctx, arm)["fingers"]
    r = yield from adjust(ctx, arm, x=float(-0.10 * f3[0]), y=float(-0.10 * f3[1]))
    note("back_out", r)
    r = yield from adjust(ctx, arm, z=0.06)
    note("lift", r)
    finish(None, slot_center_xy=slot["center_xy"], placement_verified=False,
           warning="Lowering and release do not verify that the slab is upright or deep enough in the slot.",
           check="capture a clear head image and verify the slab is upright, inside the intended slot, and "
                 "deep enough before treating the placement as complete")
    yield ctx.world.hold_action()


if __name__ == "__main__":
    from tools.util.cli import run_cli

    run_cli("insert_slab", insert_slab)
