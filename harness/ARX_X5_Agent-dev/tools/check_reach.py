from __future__ import annotations

import time

import numpy as np

from tools.util.geometry import quaternion_multiply
from tools.util.motion_common import (PINCH_FROM_HAND_M, _current_snapshot, _finger_axis, _point, _set_result,
                                      rotate_vector, turned_pose)
from tools.util.v2_macros import HAND_ABOVE_GRASP_M, best_reach, hand_pose_over, ik_reach, shoulder_distance

SIDEWAYS_DIRECTIONS = {"forward": (0.0, 1.0), "left": (-1.0, 0.0), "right": (1.0, 0.0)}
# Tools run inside the evaluator's action request: a 10-point check took 100-120 s and the evaluator's 120 s
# request timeout ended the episode (Qwen organize_table-4 11-03). Stop checking after this budget.
TIME_BUDGET_S = 25.0


def sideways_reach(ctx, arm, point, height_above_m):
    """Fingers pointing horizontally at the point (grasp center at the point), for targets that a
    fingers-down hand cannot reach: high or far places such as a stand's cradle or a laptop lid
    (Qwen store_laptop-0 11-02: both read unreachable fingers-down; the demo used fingers forward)."""
    trials = []
    target = np.asarray(point, dtype=np.float64) + [0.0, 0.0, float(height_above_m)]
    for name, (dx, dy) in SIDEWAYS_DIRECTIONS.items():
        direction = np.array([dx, dy, 0.0])
        for yaw in (0.0,):
            down = hand_pose_over(target, yaw, 0.0)
            pose = turned_pose(down, tilt_deg=90.0, tilt_toward=[dx, dy])
            pose[:3] = target - direction * HAND_ABOVE_GRASP_M
            check = ik_reach(ctx, arm, pose)
            trials.append({"fingers_toward": name, "jaw_yaw_deg": yaw,
                           "hand_target_m": [round(float(c), 4) for c in pose[:3]], **check})
    ok = [t for t in trials if t["reachable"]]
    best = min(ok, key=lambda t: t["max_joint_change_rad"]) if ok else min(trials, key=lambda t: t["position_error_m"])
    return {"reachable": bool(ok), **best,
            "how": (f"turn the hand with adjust_* tilt_deg 90 tilt_toward {best['fingers_toward']} (fingers horizontal), "
                    "then move it to hand_target_m" if ok else "no horizontal-fingers pose reaches either")}


def check_reach(ctx, session_id: str = "", points_world: list | None = None, image_id: str = "",
                points: list | None = None, height_above_m: float = 0.0, keep_hand_orientation: bool = False,
                arm: str = "", held_point: list | None = None, turn: dict | None = None):
    """Which arm can reach each point with the fingers pointing down? No motion, 0 steps.
    Where no fingers-down (or tilted) hand reaches, `fingers_horizontal` reports whether a hand with
    the fingers pointing horizontally (forward / sideways) at the point reaches, and how to turn there.

    By default, points are grasp centers, not hand positions. Give world points
    `points_world` [[x, y, z], ...] (e.g. from measure_points or a plan's hit_world),
    or normalized clicks `points` [[u, v], ...] on `image_id`. A vertical hand is
    0.12 m above the grasp center; a tilted hand uses the rotated grasp-to-hand offset.
    `height_above_m` adds a vertical offset to that hand pose (e.g. 0.10 for an approach).
    Do not pass a computed hand height in the default mode: that adds the offset again.
    This checks endpoint IK only; it does not check the travel path or collisions.
    For each point and arm: `reachable`, `yaw_deg` of the fingers-down
    hand that works (`tilt_deg` when only a grasp tilted outward from vertical reaches, as
    for rims far from the shoulder; the grasp planner finds such grasps itself), `max_joint_change_rad` from the current pose, and the shoulder distance.
    `recommended_arm` is the reachable arm needing the least joint change. Use it before
    choosing where to place or which arm to grasp with.
    arm: "left" or "right" to check only that arm (default both).
    keep_hand_orientation: check each hand at its CURRENT orientation instead of fingers-down,
    i.e. what carry_held_object does with a held object (a tilted rim grasp reaches
    differently). Points are then hand positions, with no grasp-to-hand offset added;
    `height_above_m` still adds a vertical offset. For a held-object placement, check
    the intended hand height and current orientation, not just the support surface.
    held_point + arm (+ turn): for the arm holding an object. held_point is where a point of the
    held object is NOW (e.g. a plug's prongs, a key's tip); each target is where that point must go.
    turn applies an adjust_* rotation first ({"pitch": -70} or {"tilt_deg": 30, "tilt_toward":
    "left"}, about the pinch point as adjust_* does while holding). Reports the hand pose needed and
    whether it, and the hand height_above_m above it (the way down), are reachable - before you
    rotate or carry (plug_in_charger 11-02: a 70 deg turn made the strip unreachable for that arm).
    This assumes the measured held_point rigidly follows the hand. A reachable hand pose does
    not certify grasp retention or object orientation. Hand axes are not object axes: remeasure
    the object's ends after motion or re-grasp instead of inferring its tilt from hand axes.
    """
    try:
        targets = []
        if points_world:
            targets = [np.asarray(p, dtype=np.float64)[:3] for p in points_world]
            if any(t.shape != (3,) for t in targets):
                # [x, y] points crashed with a numpy broadcast error (Qwen swap_T-2 11-03)
                raise ValueError("points_world are [x, y, z] world points (z: e.g. the top of the object, from "
                                 "measure_points); got " + str([list(np.round(t, 3)) for t in targets if t.shape != (3,)][:2]))
        elif points and image_id:
            snapshot = _current_snapshot(ctx, ctx.snapshots.load(session_id, image_id))
            targets = [np.asarray(_point(snapshot, float(u), float(v))[0]) for u, v in points]
        if not targets or len(targets) > 10:
            raise ValueError("give 1..10 points_world, or image_id with points")
        if held_point is not None:
            if arm not in ("left", "right"):
                raise ValueError("held_point needs arm: the arm that holds the object")
            hand = np.asarray(ctx.world.eef_pose_list(arm), dtype=np.float64)
            turned = turned_pose(hand, **{k: v for k, v in (turn or {}).items()
                                         if k in ("roll", "pitch", "yaw", "yaw_world", "tilt_deg", "tilt_toward")})
            delta = quaternion_multiply(turned[3:], hand[3:] * np.array([1.0, -1.0, -1.0, -1.0]))
            pinch = hand[:3] + _finger_axis(hand) * PINCH_FROM_HAND_M
            offset = rotate_vector(delta, np.asarray(held_point, dtype=np.float64)[:3] - pinch)
            rows = []
            for point in targets:
                pinch_goal = point - offset
                goal = np.concatenate([pinch_goal - _finger_axis(turned) * PINCH_FROM_HAND_M, turned[3:]])
                above = goal.copy()
                above[2] += float(height_above_m)
                at, over = ik_reach(ctx, arm, goal), ik_reach(ctx, arm, above)
                rows.append({"held_point_target_m": [round(float(c), 4) for c in point],
                             "hand_target_m": [round(float(c), 4) for c in goal[:3]],
                             "fingers_direction": [round(float(c), 2) for c in _finger_axis(turned)],
                             "reachable": bool(at["reachable"] and over["reachable"]),
                             "at_target": at, "above_target": over})
            _set_result(ctx, "check_reach", {"ok": True, "error": None, "arm": arm, "turn": turn or {},
                                             "height_above_m": float(height_above_m), "points": rows,
                                             "note": "Endpoint IK only: held_point assumes the measured point "
                                             "rigidly follows the hand. This does not verify grasp retention, "
                                             "object orientation, insertion or path collisions. Hand axes are "
                                             "not object axes; remeasure the object's ends after motion or re-grasp."})
            yield ctx.world.hold_action()
            return
        rows = []
        started = time.monotonic()
        for point in targets:
            if time.monotonic() - started > TIME_BUDGET_S:
                rows.append({"point_world_m": [round(float(c), 4) for c in point],
                             "not_checked": f"time budget ({TIME_BUDGET_S:.0f} s) used up: check at most a few points per call"})
                continue
            per_arm = {}
            for side in ((arm,) if arm in ("left", "right") else ("left", "right")):
                if keep_hand_orientation:
                    quat = np.asarray(ctx.world.eef_pose_list(side), dtype=np.float64)[3:]
                    target = np.concatenate([point + [0.0, 0.0, float(height_above_m)], quat])
                    reach = {**ik_reach(ctx, side, target), "yaw_deg": None, "orientation": "current"}
                else:
                    reach = best_reach(ctx, side, point, float(height_above_m))
                    if not reach["reachable"]:
                        reach["fingers_horizontal"] = sideways_reach(ctx, side, point, float(height_above_m))
                per_arm[side] = {**reach, "shoulder_distance_m": round(shoulder_distance(side, point), 3)}
            ok = [a for a in per_arm if per_arm[a]["reachable"]]
            rows.append({
                "point_world_m": [round(float(c), 4) for c in point],
                "recommended_arm": min(ok, key=lambda a: per_arm[a]["max_joint_change_rad"]) if ok else None,
                **per_arm,
            })
        result = {"ok": True, "error": None, "height_above_m": float(height_above_m), "points": rows}
    except (FileNotFoundError, KeyError, OSError, TypeError, ValueError, IndexError) as exc:
        result = {"ok": False, "error": str(exc)}
    _set_result(ctx, "check_reach", result)
    yield ctx.world.hold_action()


if __name__ == "__main__":
    from tools.util.cli import run_cli

    run_cli("check_reach", check_reach)
