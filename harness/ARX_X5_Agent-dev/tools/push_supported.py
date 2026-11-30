"""Short table-supported push primitive for the isolated harness revision.

Unlike ``push_straight``, this macro has a small distance cap and explicitly
reports that object motion remains unverified.  It is intended for thick blocks
that can tolerate a fingertip contact stroke.  Thin or T-shaped pieces should be
grasped and translated with the existing adjust tools.
"""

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


def push_supported(
    ctx,
    arm: str,
    start: list,
    end: list,
    yaw_deg: float | None = None,
    approach_m: float = 0.03,
    max_push_m: float = 0.08,
    retreat_m: float = 0.02,
    session_id: str | None = None,
    **kwargs,
):
    """Make one short horizontal push while keeping the contact height bounded.

    ``start`` and ``end`` are fingertip world points.  The stroke is limited to
    8 cm and the hand clears the table by ``retreat_m`` after the stroke.  The
    tool never claims that a block moved or that the official goal is complete.
    Inspect a fresh image before deciding on another stroke.
    """
    stages: list[dict] = []
    try:
        unknown = sorted(set(kwargs))
        if unknown:
            raise ValueError(f"push_supported has no argument(s) {unknown}")
        if arm not in ("left", "right"):
            raise ValueError("arm must be left or right")
        a = np.asarray(start, dtype=np.float64).reshape(-1)
        b = np.asarray(end, dtype=np.float64).reshape(-1)
        if a.size < 3 or b.size < 3 or not np.isfinite(a[:3]).all() or not np.isfinite(b[:3]).all():
            raise ValueError("start and end must contain finite world [x, y, z] points")
        a, b = a[:3].copy(), b[:3].copy()
        displacement = b[:2] - a[:2]
        distance = float(np.linalg.norm(displacement))
        if not 0.005 <= distance <= float(max_push_m) <= 0.08:
            raise ValueError("horizontal push must be 5 mm..max_push_m, with max_push_m <= 80 mm")
        approach_m = float(approach_m)
        retreat_m = float(retreat_m)
        if not 0.01 <= approach_m <= 0.05 or not 0.005 <= retreat_m <= 0.05:
            raise ValueError("approach_m must be 0.01..0.05 and retreat_m must be 0.005..0.05")
        # Callers provide fingertip points.  ``hand_pose_over`` consumes the
        # corresponding grasp-centre point, so preserve a small table clearance
        # and apply the same offset as the existing push_straight macro.
        a[2] = max(float(a[2]), TABLE_Z + 0.005)
        b[2] = max(float(b[2]), TABLE_Z + 0.005)
        a[2] += FINGERTIP_BELOW_GRASP_M
        b[2] += FINGERTIP_BELOW_GRASP_M
        if yaw_deg is None:
            yaw_deg = math.degrees(math.atan2(displacement[1], displacement[0]))
        yaw_deg = float(yaw_deg)
        if not math.isfinite(yaw_deg):
            raise ValueError("yaw_deg must be finite")
        top, seen_in = goal_top_z(ctx, session_id, float(a[0]), float(a[1]), 0.012)
        if top is not None and top > float(a[2]) + 0.012:
            raise ValueError(
                f"start is under a surface {top - TABLE_Z:.3f} m above the table in {seen_in}; "
                "choose an empty support point behind the object"
            )
        poses = {
            "approach": hand_pose_over(a, yaw_deg, approach_m),
            "lower": hand_pose_over(a, yaw_deg),
            "push": hand_pose_over(b, yaw_deg),
            "retreat": hand_pose_over(b, yaw_deg, retreat_m),
        }
        for name in ("approach", "lower", "push", "retreat"):
            reach = ik_reach(ctx, arm, poses[name])
            if not reach["reachable"]:
                raise ValueError(f"{arm} hand cannot reach {name} pose: {reach}")
    except (TypeError, ValueError, OverflowError) as exc:
        _set_result(ctx, "push_supported", {"ok": False, "error": str(exc), "arm": arm})
        yield ctx.world.hold_action()
        return

    if float(ctx.world.gripper_qpos_list(arm)[0]) > 0.05:
        yield from _gripper(ctx, "close_gripper", arm, 0.0, 1.6, confirm_close_preload=True)
        stages.append({"stage": "close_gripper", "steps": int((ctx.result or {}).get("action_steps") or 0)})
    for name, speed in (("approach", "free"), ("lower", "precise"), ("push", "precise"), ("retreat", "free")):
        before = np.asarray(ctx.world.eef_pose_list(arm), dtype=np.float64)
        tracking = yield from servo_to(ctx, arm, poses[name], max_steps=96, ori_tol_deg=6.0, speed=speed)
        report = stage_report(name, tracking, before, ctx, arm)
        stages.append(report)
        if not (tracking["converged"] or tracking["position_error_m"] <= 0.015):
            _set_result(ctx, "push_supported", {
                "ok": False,
                "arm": arm,
                "stages": stages,
                "error": f"{name} stopped {tracking['position_error_m'] * 100:.1f} cm short ({tracking['stop_reason']})",
                "object_motion_verified": False,
            })
            yield ctx.world.hold_action()
            return
    _set_result(ctx, "push_supported", {
        "ok": True,
        "error": None,
        "arm": arm,
        "yaw_deg": round(yaw_deg, 1),
        "push_distance_m": round(distance, 4),
        "stages": stages,
        "object_motion_verified": False,
        "warning": "Inspect a fresh capture. This tool does not verify contact, object motion, alignment, or score.",
        "action_steps": sum(int(s.get("steps", 0) or 0) for s in stages),
    })
    yield ctx.world.hold_action()


if __name__ == "__main__":
    from tools.util.cli import run_cli

    run_cli("push_supported", push_supported)
