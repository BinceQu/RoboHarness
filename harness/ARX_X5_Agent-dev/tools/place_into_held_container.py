from __future__ import annotations

import re
import time

import numpy as np

from tools.util.geometry import quaternion_multiply
from tools.util.motion_common import (PINCH_FROM_HAND_M, _finger_axis, _gripper, _set_result, rotate_vector,
                                      turned_pose)
from tools.util.v2_macros import ik_reach

TIME_BUDGET_S = 20.0            # search before the first action (evaluator requests time out at 120 s)
TURNS_DEG = (0.0, 45.0, 90.0)   # tilt of the holding hand toward the container
SHIFTS_M = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25)   # container moved toward the holding arm
LIFTS_M = (0.0, 0.04)           # container raised
RISE_MARGIN_M = 0.03
RELEASE_OPEN_S = 1.5


def _conjugate(quat):
    return np.asarray(quat, dtype=np.float64) * np.array([1.0, -1.0, -1.0, -1.0])


def place_into_held_container(ctx, arm: str, container_arm: str, container_x: float, container_y: float,
                              container_floor_z: float, held_point: list | None = None, drop_height_m: float = 0.15,
                              release: bool = True, session_id: str = "", **kwargs):
    """Put what `arm` holds into a container that `container_arm` holds up, then release it.

    Two hands rarely reach the same spot high above the table with the fingers down. This
    tool searches for a pair of poses both arms reach: the holding hand turned 0, 45 or 90
    degrees toward the container (the held object turns about the point between the finger
    pads) and the container moved up to 25 cm toward the holding arm (orientation kept).
    Then it executes: turn, raise the held object, move the container, bring the held object
    over the container, open (with `release`).
    container_x, container_y, container_floor_z: a world point on the container's inside
       floor, measured on a fresh head capture (e.g. top_down_map points_world or
       measure_points through an opening); the middle of the floor gives the most margin.
    held_point: world point of the held object now (default: the point between the finger
       pads). It is placed `drop_height_m` (0.15) above the floor point, so the object's
       bottom must clear the container's walls from there: use the wall height + the part of
       the object below held_point + a few cm.
    Endpoint IK only; the path is not collision checked. Check the newest image after it:
    `released` is the command, not proof of where the object landed.
    """
    tool = "place_into_held_container"
    try:
        allowed = {"timeout_s"}
        unexpected = sorted(set(kwargs) - allowed)
        if unexpected:
            raise ValueError(f"unsupported arguments: {', '.join(unexpected)}")
        if arm not in ("left", "right") or container_arm not in ("left", "right") or arm == container_arm:
            raise ValueError("arm and container_arm must be 'left' and 'right' (one each)")
        if not 0.03 <= float(drop_height_m) <= 0.35:
            raise ValueError("drop_height_m must be in 0.03..0.35")
        floor = np.array([float(container_x), float(container_y), float(container_floor_z)])
        hand = np.asarray(ctx.world.eef_pose_list(arm), dtype=np.float64)
        holder = np.asarray(ctx.world.eef_pose_list(container_arm), dtype=np.float64)
        pinch = hand[:3] + _finger_axis(hand) * PINCH_FROM_HAND_M
        held = pinch if held_point is None else np.asarray(held_point, dtype=np.float64)[:3]
        if held.shape != (3,) or not np.all(np.isfinite(held)):
            raise ValueError("held_point must be [x, y, z]")
        # Held point in the hand frame: follows the hand rigidly, through turns and moves.
        held_local = rotate_vector(_conjugate(hand[3:]), held - hand[:3])
        toward = [1.0 if floor[0] > held[0] else -1.0, 0.0]
        shift_sign = -1.0 if container_arm == "right" else 1.0   # toward the holding arm
    except (TypeError, ValueError) as exc:
        _set_result(ctx, tool, {"ok": False, "error": str(exc)})
        yield ctx.world.hold_action()
        return

    def hand_goal(quat, held_target):
        return np.concatenate([held_target - rotate_vector(quat, held_local), quat])

    started, chosen, tried = time.monotonic(), None, 0
    for shift in SHIFTS_M:
        for lift in LIFTS_M:
            move = np.array([shift_sign * shift, 0.0, lift])
            holder_goal = holder.copy()
            holder_goal[:3] += move
            if (shift or lift) and not ik_reach(ctx, container_arm, holder_goal)["reachable"]:
                tried += 1
                continue
            for turn in TURNS_DEG:
                if time.monotonic() - started > TIME_BUDGET_S:
                    break
                quat = turned_pose(hand, tilt_deg=turn, tilt_toward=toward)[3:] if turn else hand[3:]
                target = floor + move + np.array([0.0, 0.0, float(drop_height_m)])
                goal = hand_goal(quat, target)
                rise = goal.copy()
                rise[:3] = hand_goal(quat, np.array([held[0], held[1], target[2] + RISE_MARGIN_M]))[:3]
                tried += 1
                if ik_reach(ctx, arm, goal)["reachable"] and ik_reach(ctx, arm, rise)["reachable"]:
                    chosen = (shift, lift, turn, move, quat, goal, rise)
                    break
            if chosen or time.monotonic() - started > TIME_BUDGET_S:
                break
        if chosen or time.monotonic() - started > TIME_BUDGET_S:
            break
    if chosen is None:
        _set_result(ctx, tool, {
            "ok": False, "arm": arm, "container_arm": container_arm, "candidates_checked": tried,
            "error": ("no reachable pair of poses: the holding hand cannot get the held point "
                      f"{float(drop_height_m):.2f} m above the container floor even with a 90 deg turn and the "
                      "container moved 25 cm toward it. Move the container nearer the holding arm's shoulder "
                      "first, or lower drop_height_m if the walls allow. Nothing moved."),
        })
        yield ctx.world.hold_action()
        return

    shift, lift, turn, move, quat, goal, rise = chosen
    adjust = __import__(f"tools.adjust_{arm}_eef_pose_in_head_frame",
                        fromlist=["x"]).__dict__[f"adjust_{arm}_eef_pose_in_head_frame"]
    adjust_holder = __import__(f"tools.adjust_{container_arm}_eef_pose_in_head_frame",
                               fromlist=["x"]).__dict__[f"adjust_{container_arm}_eef_pose_in_head_frame"]
    stages: list[dict] = []

    def run(label, generator):
        yield from generator
        outcome = dict(ctx.result or {})
        stages.append({"stage": label, "steps": int(outcome.get("action_steps") or 0),
                       "error": outcome.get("error"), "moved_world_m": outcome.get("moved_world_m")})
        return outcome

    def stop(message):
        end = np.asarray(ctx.world.eef_pose_list(arm), dtype=np.float64)
        _set_result(ctx, tool, {"ok": False, "error": message, "arm": arm, "container_arm": container_arm,
                                "stages": stages, "released": False,
                                "hand_world_m": [round(float(v), 4) for v in end[:3]]})

    def far(outcome, limit=0.02):
        """An adjust that stopped more than `limit` m (or 6 deg) short of its target."""
        text = str(outcome.get("error") or "")
        found = re.search(r"stopped ([0-9.]+) cm(?: / ([0-9.]+) deg)?", text)
        if not text:
            return False
        if not found:
            return True
        return float(found.group(1)) / 100 > limit or float(found.group(2) or 0) > 6.0

    if turn:
        outcome = yield from run("turn", adjust(ctx, tilt_deg=turn, tilt_toward=toward))
        if far(outcome, 0.03):
            stop(f"turning the holding hand failed: {outcome.get('error')}")
            yield ctx.world.hold_action()
            return
    # Raise the held object above the walls before anything moves under it.
    here = np.asarray(ctx.world.eef_pose_list(arm), dtype=np.float64)
    up = float(rise[2] - here[2])
    if up > 0.005:
        outcome = yield from run("raise", adjust(ctx, z=up))
        if far(outcome):
            stop(f"raising the held object failed: {outcome.get('error')}")
            yield ctx.world.hold_action()
            return
    if shift or lift:
        outcome = yield from run("move_container", adjust_holder(ctx, x=float(move[0]), z=float(move[2])))
        if far(outcome):
            stop(f"moving the container failed: {outcome.get('error')}")
            yield ctx.world.hold_action()
            return
    here = np.asarray(ctx.world.eef_pose_list(arm), dtype=np.float64)
    delta = goal[:3] - here[:3]
    outcome = yield from run("over_container", adjust(ctx, x=float(delta[0]), y=float(delta[1]), z=float(delta[2])))
    if far(outcome, 0.025):
        stop(f"bringing the object over the container failed: {outcome.get('error')}")
        yield ctx.world.hold_action()
        return
    end = np.asarray(ctx.world.eef_pose_list(arm), dtype=np.float64)
    held_now = end[:3] + rotate_vector(end[3:], held_local)
    released = False
    if release:
        yield from _gripper(ctx, "open_gripper", arm, 1.0, RELEASE_OPEN_S)
        stages.append({"stage": "release", "steps": int((ctx.result or {}).get("action_steps") or 0),
                       "aperture": round(float(ctx.world.gripper_qpos_list(arm)[0]), 3)})
        released = True
    _set_result(ctx, tool, {
        "ok": True, "error": None, "arm": arm, "container_arm": container_arm,
        "turn_deg": turn, "container_moved_m": [round(float(v), 3) for v in move],
        "held_point_at_release_m": [round(float(v), 4) for v in held_now],
        "container_floor_now_m": [round(float(v), 4) for v in floor + move],
        "released": released, "stages": stages,
        "action_steps": sum(int(s.get("steps") or 0) for s in stages),
        "next_step": "Capture the head camera and check the object is inside the container; keep holding the container.",
    })
    yield ctx.world.hold_action()


if __name__ == "__main__":
    from tools.util.cli import run_cli

    run_cli("place_into_held_container", place_into_held_container)
