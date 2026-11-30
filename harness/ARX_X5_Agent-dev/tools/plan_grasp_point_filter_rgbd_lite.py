from __future__ import annotations

from pathlib import Path
import numpy as np
from tools.util.storage import file_data_url
from tools.util.background_planning import (
    BUILD as RGBD_PLANNING_WORKER_BUILD,
    run_frozen_rgbd_planner,
)
from tools.util.x5_grasp_planner import (
    X5GraspPlanningError,
)
from tools.util.x5_grasp_planner import (
    plan_x5_grasp_point_filter_rgbd_lite,
)
from tools.util.x5_gripper_visualization import (
    render_x5_grasp_plan_three_views,
    render_x5_gripper_overlay,
)

from tools.util.motion_common import _current_snapshot, _point, _save_pose_plan, _set_result, not_head_capture_error
from tools.util.v2_macros import TABLE_Z


SHALLOW_GRASP_CM3 = 5.0
MIN_TILT_DEG = 5.0  # planner lower bound for max_tilt_deg
AUTO_TILT_DEG = 30.0
TILT_RETRY_FAILURES = ("final_ik", "safe_ik", "paired IK", "no_collision_free_candidate")


NEAR_RAISED_RADIUS = 30   # normalized clicks (~19 px on a 640 px image)
RAISED_ABOVE_TABLE_M = 0.008


def _nearest_raised(ctx, session_id, image_id, u, v):
    """The closest click around (u, v) that lands on something above the table, or None.

    Qwen play_Xylophone-0 (11-02) clicked 4-10 px beside a thin mallet head, read "the click hits
    the table" and concluded depth fails on thin objects; the head was a few pixels away."""
    try:
        snapshot = ctx.snapshots.load(str(session_id), str(image_id))
    except Exception:  # advice only
        return None
    best = None
    for du in range(-NEAR_RAISED_RADIUS, NEAR_RAISED_RADIUS + 1, 3):
        for dv in range(-NEAR_RAISED_RADIUS, NEAR_RAISED_RADIUS + 1, 3):
            r = (du * du + dv * dv) ** 0.5
            if r > NEAR_RAISED_RADIUS or (best and r >= best[0]):
                continue
            cu, cv = float(u) + du, float(v) + dv
            if not (0 <= cu <= 1000 and 0 <= cv <= 1000):
                continue
            try:
                z = float(_point(snapshot, cu, cv)[0][2])
            except Exception:
                continue
            if z > TABLE_Z + RAISED_ABOVE_TABLE_M:
                best = (r, round(cu), round(cv), z)
    return best


def _failure_advice(ctx, message: str, plan_arm: str = "any", click_z: float | None = None,
                    nearest=None) -> str:
    """Turn the planner's failure class into what to do next."""
    advice = []
    # A click on the bare table explains most failures; say so first (self-test 11-01: a
    # click beside a 1 cm pen was reported as "open the other gripper", which would have
    # dropped the pen holder that hand was holding).
    if click_z is not None and click_z < TABLE_Z + 0.006:
        if nearest:
            advice.append(f"The click hits the table (z {click_z:.3f}), not an object; the nearest raised point "
                          f"is [{nearest[1]}, {nearest[2]}] (z {nearest[3]:.3f}), {nearest[0]:.0f} units away: "
                          "plan again there if that is the object (thin objects need an exact click).")
        else:
            advice.append(f"The click hits the table (z {click_z:.3f}), not an object, and nothing raised is "
                          "within 30 units: zoom_image and click the object's body.")
    for arm in ("left", "right"):
        latch = ctx.world.gripper_command_latch(arm)
        if latch is None or float(latch) >= 0.5:
            continue
        if plan_arm == arm:
            advice.append(f"The {arm} gripper is closed; planning assumes an open gripper, open it first.")
        elif plan_arm not in ("left", "right"):
            other = "right" if arm == "left" else "left"
            advice.append(f"The {arm} gripper is closed: if it holds something keep it closed and pass "
                          f"plan_arm={other}.")
    if "stale" in message or "different evaluator episode" in message:
        advice.append("The image is older than the robot's last motion. Run capture_head_camera "
                      "and click on the new image_id.")
    elif "surface_missing" in message:
        advice.append("No object surface lies between the fingers at this click: it is probably on the "
                      "table, background or the inside floor of the object. Click the object's visible "
                      "body, rim or edge.")
    elif "no_collision_free_candidate" in message:
        advice.append("Every grasp pose here would hit the table or a nearby object. Click a part that "
                      "stands up from the table (rim, edge, top), or a side away from neighbouring objects "
                      "(a 30 deg tilted approach was tried too).")
    elif "path_envelope" in message:
        advice.append("The arm's own links would pass through observed geometry on the way (often the "
                      "other arm, a held object or a nearby stack). Move the arm(s) clear with "
                      "return_arm_to_start, capture again and re-plan; it is not a reach problem.")
    elif "paired IK" in message or "final_ik" in message or "safe_ik" in message:
        advice.append("The object is out of reach for a near-vertical grasp by the tried arm(s). Run "
                      "check_reach on it and use the recommended arm (plan_arm) or grasp a closer part "
                      "(a 30 deg tilted approach was tried too). The IK starts from the arm's current pose: "
                      "if the arm is far from its start pose, return_arm_to_start and plan again.")
    elif "anchor_on_observed_robot" in message:
        advice.append("The click lands on the robot or is occluded by it. Move the arm aside "
                      "(return_arm_to_start or adjust z), capture again, then click the object.")
    elif "vertical opening/direction" in message:
        advice.append("The object's shape here does not fit between vertically closing fingers; try "
                      "another part (an edge or a narrower section).")
    elif "uncertain_support_plane" in message:
        advice.append("The table around the click could not be identified; click closer to the "
                      "object's center in a fresh capture.")
    return " ".join(advice) or "Check the click lands on the object in the newest image and plan again."


def _click_height(ctx, session_id, image_id, u, v) -> float | None:
    """World z of the clicked pixel, or None when it cannot be read."""
    try:
        snapshot = ctx.snapshots.load(str(session_id), str(image_id))
        return float(_point(snapshot, float(u), float(v))[0][2])
    except Exception:  # advice only; never mask the planner's own error
        return None


def plan_grasp_point_filter_rgbd_lite(
    ctx,
    session_id: str,
    image_id: str,
    u: float,
    v: float,
    arm: str | None = None,
    seed: int = 42,
    plan_arm: str = "any",
    max_tilt_deg: float = 5.0,
    **kwargs,
):
    """Plan a near-vertical grasp at a click on the object body. No motion, 0 steps.

    image_id/u/v: the newest head capture and a 0..1000 click on the object's body, rim or
    edge (not the table beside it). plan_arm: "any" (default: the planner picks) or
    "left"/"right" (e.g. when the other hand holds something); `arm` means the same.
    max_tilt_deg: approach cone around straight down, default 5. When no near-vertical grasp
    reaches or fits, the tool retries once at 30 deg by itself (`tilted_grasp_deg` says so);
    pass up to 30 to allow a tilted grasp from the start.
    The arm being planned must have its gripper open. Returns `plan_id` (execute with
    exec_plan_pose, then close_gripper), `recommended_arm`, `hit_world` (clicked surface
    point), `grasp_vol_cm3` (object volume between the closed fingers: deep grasps hold,
    fingertip-only ones slip) and render images to check. Takes 30-150 s; on failure
    `next_step` says what to change.
    """
    # `arm` is accepted as an alias of plan_arm like in every other tool (self-test 11-01:
    # {"arm": "left"} was silently ignored and the right arm planned).
    if arm in ("left", "right") and str(plan_arm) == "any":
        plan_arm = arm
    tilt_fallback = None
    # Qwen pour_by_language-0 (11-02) asked for 35 deg eight times and got only a range error.
    tilt_clamped = None
    try:
        if max_tilt_deg is not None and float(max_tilt_deg) > AUTO_TILT_DEG:
            tilt_clamped, max_tilt_deg = float(max_tilt_deg), AUTO_TILT_DEG
        elif max_tilt_deg is not None and float(max_tilt_deg) < MIN_TILT_DEG:
            # 0 ("only vertical") was a range error (Qwen pour_by_language-1 11-03); 5 is the planner's vertical band
            tilt_clamped, max_tilt_deg = float(max_tilt_deg), MIN_TILT_DEG
    except (TypeError, ValueError):
        pass
    try:
        del kwargs
        snapshot = _current_snapshot(
            ctx, ctx.snapshots.load(str(session_id), str(image_id))
        )
        if snapshot.role != "head":
            raise not_head_capture_error(ctx, snapshot, image_id)
        capture_epoch = int(snapshot.robot.get("motion_epoch", -1))
        if capture_epoch != ctx.world.motion_epoch():
            raise ValueError(
                f"capture is stale: the robot moved after {image_id} was captured, so objects and hands may "
                "have moved; take a new image with capture_head_camera and click on that"
            )
        try:
            payload = yield from run_frozen_rgbd_planner(
                ctx,
                plan_x5_grasp_point_filter_rgbd_lite,
                snapshot=snapshot,
                u=float(u),
                v=float(v),
                plan_arm=str(plan_arm),
                seed=int(seed),
                return_scene_mesh_result=True,
                max_tilt_deg=float(max_tilt_deg),
            )
        except X5GraspPlanningError as exc:
            # No near-vertical grasp reaches or fits: try once with a 30 deg cone (self-test 11-01:
            # nesting dolls planned every time at 30 deg after 5 deg failed on safe_ik).
            if float(max_tilt_deg) > 5.0 or not any(k in str(exc) for k in TILT_RETRY_FAILURES):
                raise
            tilt_fallback = str(exc)
            payload = yield from run_frozen_rgbd_planner(
                ctx,
                plan_x5_grasp_point_filter_rgbd_lite,
                snapshot=snapshot,
                u=float(u),
                v=float(v),
                plan_arm=str(plan_arm),
                seed=int(seed),
                return_scene_mesh_result=True,
                max_tilt_deg=AUTO_TILT_DEG,
            )
        payload["plan_audit"]["planning_execution"] = {
            "build": RGBD_PLANNING_WORKER_BUILD,
            "mode": "background_read_only_frozen_inputs",
            "waiting_action": "defer_no_evaluator_step",
            "episode_and_motion_epoch_revalidated": True,
            "evaluator_rpc_timeout_changed": False,
            "public_tool_arguments_changed": False,
        }
        scene_mesh_result = payload.pop("_scene_mesh_result", None)
        selected_arm = str(payload["recommended_arm"])
        safe_pose = dict(payload["safe_eef_pose"])
        final_pose = dict(payload["eef_pose"])
        ideal_safe_pose = dict(payload["ideal_safe_eef_pose"])
        ideal_final_pose = dict(payload["ideal_eef_pose"])
        parameters = {
            "point": payload["point_observation"],
            "seed": int(seed),
            "plan_arm": str(plan_arm),
            "pos_tol": 0.012,
            "ori_tol_deg": 5.0,
            "gripper_policy": "preserve",
            "compat_plan_mode": "grasp_point_filter_rgbd_lite",
            "compat_gripper_transition": "preserve",
            "exec_sequence": "move_only",
            "semantic_status": "rgbd_volume_and_paired_local_ik",
            "planner_variant": payload["planner_variant"],
            "execution_pose_source": payload["execution_pose_source"],
            "cartesian_metrics_semantics": (
                "reported pose and volume use capture-calibrated FK of signed joints; "
                "candidate selection uses minimum ideal/FK grasp volume"
            ),
            "selected_pose_ik_q": payload["selected_pose_ik_q"],
            "ik_solution": payload["ik_solution"],
            "grip_fit": payload["grip_fit"],
            "plan_audit": payload["plan_audit"],
        }
        result = _save_pose_plan(
            ctx,
            tool_name="plan_grasp_point_filter_rgbd_lite",
            snapshot=snapshot,
            arm=selected_arm,
            waypoints=[
                {
                    "label": "safe",
                    "pose": [*safe_pose["pos"], *safe_pose["quat"]],
                    "planned_joint_target": payload["ik_solution"]["safe_q"],
                    "pose_source": "capture_calibrated_fk_of_signed_safe_q",
                    "ideal_pose": [
                        *ideal_safe_pose["pos"],
                        *ideal_safe_pose["quat"],
                    ],
                    "planning_ik_position_residual_m": payload["ik_solution"][
                        "safe_position_error_m"
                    ],
                    "planning_ik_orientation_residual_deg": payload["ik_solution"][
                        "safe_orientation_error_deg"
                    ],
                },
                {
                    "label": "grasp",
                    "pose": [*final_pose["pos"], *final_pose["quat"]],
                    "planned_joint_target": payload["ik_solution"]["final_q"],
                    "pose_source": "capture_calibrated_fk_of_signed_final_q",
                    "ideal_pose": [
                        *ideal_final_pose["pos"],
                        *ideal_final_pose["quat"],
                    ],
                    "planning_ik_position_residual_m": payload["ik_solution"][
                        "final_position_error_m"
                    ],
                    "planning_ik_orientation_residual_deg": payload["ik_solution"][
                        "final_orientation_error_deg"
                    ],
                },
            ],
            parameters=parameters,
        )
        rgb_path = Path(snapshot.paths.get("rgb", snapshot.paths["rgb_array"]))
        overlay_path = rgb_path.with_name(
            f"{snapshot.image_id}.{result['plan_id']}.gripper.png"
        )
        three_view_path = rgb_path.with_name(
            f"{snapshot.image_id}.{result['plan_id']}.grasp_three_views.png"
        )
        visualization = render_x5_gripper_overlay(
            rgb=snapshot.rgb,
            depth_linear=snapshot.depth,
            intrinsic_matrix=snapshot.intrinsic_matrix,
            extrinsic_matrix=snapshot.extrinsic_matrix,
            eef_pose=final_pose,
            output_path=overlay_path,
        )
        three_views = render_x5_grasp_plan_three_views(
            rgb=snapshot.rgb,
            depth_linear=snapshot.depth,
            intrinsic_matrix=snapshot.intrinsic_matrix,
            extrinsic_matrix=snapshot.extrinsic_matrix,
            eef_pose=final_pose,
            hit_world=payload["hit_world"],
            grasp_vol_cm3=payload["grasp_vol_cm3"],
            overlap_vol_cm3=payload["overlap_vol_cm3"],
            inflated_overlap_vol_cm3=payload["inflated_overlap_vol_cm3"],
            arm=selected_arm,
            axial_point=str(payload["grip_fit"]["axial_point"]),
            output_path=three_view_path,
            support_plane_z=payload["grip_fit"].get("support_plane_z_m"),
            opening_surface_only=str(
                payload["grip_fit"].get("volume_source", "")
            ).endswith("surface_only"),
            opening_target_world=np.asarray(
                payload.get("grasp_anchor_world", payload["hit_world"]),
                dtype=np.float64,
            ),
            opening_target_radius_m=payload["grip_fit"].get("opening_target_radius_m"),
            scene_occupancy_route=payload["grip_fit"].get("mesh_effective_version"),
            scene_occupancy_fallback_reason=payload["grip_fit"].get(
                "mesh_fallback_reason"
            ),
            scene_mesh_result=scene_mesh_result,
            opening_query_version=payload["grip_fit"].get("opening_query_version"),
            surface_query_radius_cells=payload["grip_fit"].get(
                "surface_query_radius_cells"
            ),
        )
        debug_images = {}
        if visualization.get("ok"):
            debug_images["frozen_rgb_overlay"] = str(overlay_path)
        if three_views.get("ok"):
            debug_images["rgbd_mesh_three_views"] = str(three_view_path)
        payload["plan_audit"]["visualization"] = visualization
        payload["plan_audit"]["three_view_visualization"] = three_views
        result.update(payload)
        result.update(
            {
                "gripper_visualization": visualization,
                "grasp_plan_three_views_metadata": three_views,
                "debug_images": debug_images,
                "render_image": (
                    file_data_url(overlay_path)
                    if bool(visualization.get("ok"))
                    else None
                ),
                "render_image_path": (
                    str(overlay_path) if bool(visualization.get("ok")) else None
                ),
                "rgb_overlay_path": (
                    str(overlay_path) if bool(visualization.get("ok")) else None
                ),
                "render_image_3d": (
                    str(three_view_path) if bool(three_views.get("ok")) else None
                ),
                "render_image_3d_path": (
                    str(three_view_path) if bool(three_views.get("ok")) else None
                ),
                "3d_point_render": (
                    str(three_view_path) if bool(three_views.get("ok")) else None
                ),
                "grasp_volume_three_views": (
                    file_data_url(three_view_path)
                    if bool(three_views.get("ok"))
                    else None
                ),
                "grasp_volume_three_views_path": (
                    str(three_view_path) if bool(three_views.get("ok")) else None
                ),
                "grasp_volume_three_views_metadata": three_views,
                "identity_source": "agent_selected_rgbd_point",
                "identity_verified": False,
                "rgbd_collision_estimated": True,
                "collision_checked": False,
                "observation_contract": [
                    "frozen_evaluator_rgb",
                    "frozen_evaluator_depth_linear",
                    "frozen_evaluator_camera_matrices",
                    "capture_time_evaluator_proprioception",
                    "policy_local_static_official_x5_model",
                ],
                "segmentation_used": False,
                "object_identity_used": False,
                "simulator_mesh_used": False,
                "simulator_fk_ik_used": False,
                "direct_simulator_mutation": False,
            }
        )
    except (
        FileNotFoundError,
        KeyError,
        OSError,
        TypeError,
        ValueError,
        X5GraspPlanningError,
    ) as exc:
        result = {
            "ok": False,
            "error": str(exc),
            "next_step": _failure_advice(
                ctx, str(exc), str(plan_arm), click_z := _click_height(ctx, session_id, image_id, u, v),
                _nearest_raised(ctx, session_id, image_id, u, v)
                if click_z is not None and click_z < TABLE_Z + 0.006 else None),
            "plan_audit": getattr(exc, "audit", {}),
        }
    if result.get("ok") and tilt_fallback:
        tilt = ((result.get("plan_audit") or {}).get("orientation_policy") or {}).get("selected_fk_tilt_deg")
        result["tilted_grasp_deg"] = round(float(tilt), 1) if tilt is not None else AUTO_TILT_DEG
        result["note"] = (f"no near-vertical grasp reached or fitted, so this plan approaches tilted "
                          f"{result['tilted_grasp_deg']:.0f} deg from vertical")
    if tilt_clamped is not None:
        result["max_tilt_deg_used"] = float(max_tilt_deg)
        result["tilt_note"] = (f"max_tilt_deg {tilt_clamped:g} is outside {MIN_TILT_DEG:g}..{AUTO_TILT_DEG:g}; "
                               f"planned with {float(max_tilt_deg):g}")
    if result.get("ok") and float(result.get("grasp_vol_cm3") or 0.0) < SHALLOW_GRASP_CM3:
        result["warning"] = (
            f"shallow grasp: only {result.get('grasp_vol_cm3'):.1f} cm3 of the object lies between "
            "the fingers; fingertip-only grasps usually slip. Unless the object itself is that small, "
            "click nearer its middle or thickest part and plan again, or after exec_plan_pose lower the "
            "hand 1-3 cm (adjust z; it stops if blocked) before closing.")
    _set_result(ctx, "plan_grasp_point_filter_rgbd_lite", result)
    yield ctx.world.hold_action()


if __name__ == "__main__":
    from tools.util.cli import run_cli

    run_cli("plan_grasp_point_filter_rgbd_lite", plan_grasp_point_filter_rgbd_lite)
