"""Short printed view of a tool result; the complete result stays in tool_call_history.

Agents read every printed character, and a full result is 14-250 KB (camera
matrices, traces, audits, mesh metadata). The printed view keeps the measured
outcome: errors, stop reasons, step counts, errors vs tolerances, poses, image
ids and image paths. Everything else is one `full_result` path away.
"""

from __future__ import annotations

import os
import re

# Large or provenance-only fields: never printed (they remain in result.json).
DROP_KEYS = {
    "observation", "memory", "robot", "camera", "images", "track_object_distance_binding",
    "tracking_trace", "final_tracking_trace", "plan_audit", "grip_fit", "segments_executed",
    "ik_solution", "selected_pose_ik", "point_observation", "arm_position_hold",
    "grasp_zone_overlay", "gripper_visualization", "debug_images", "control_stages",
    "stationary_capture_confirmation", "execution_start_rebase", "closure_stall_eligibility",
    "error_decomposition", "base_path_overlay", "perception", "history", "modalities",
    "forbidden_modalities_omitted", "observation_contract", "session_id", "tool_version",
    "backend", "robot_profile", "direct_simulator_access", "direct_simulator_mutation",
    "segmentation_used", "object_identity_used", "simulator_mesh_used", "simulator_fk_ik_used",
    "contact_truth_used", "identity_source", "identity_verified", "exit_capture_attempted",
    "exit_capture_skill", "trajectory_schema", "trajectory_schema_version", "trajectory_digest",
    "plan_record_path", "rgb_main", "rgb_main_path", "rgb_overlay_path", "red_mask_path",
    "grasp_volume_three_views", "render_image", "render_image_3d", "3d_point_render",
    "depth", "image_width", "image_height", "vlm_pixel", "input_pixel_uv",
    "interaction_progress_action_steps", "evaluator_action_count", "feed",
    # Controller internals: limits and bookkeeping the agent never acts on.
    "max_steps", "timeout_s", "elapsed_s", "control_elapsed_s", "cartesian_path_limited",
    "max_cartesian_step_m", "max_orientation_step_deg", "max_joint_delta_per_action_rad",
    "joint_tracking_blocked_threshold_rad", "max_joint_tracking_error_rad", "gripper_command_latch",
    "gripper_command_latched", "persistent_gripper_target", "commanded_gripper_action",
    "tracking_error", "tracking_tolerance", "closure_candidate_reason", "preload_confirmation_steps",
    "required_preload_confirmation_steps", "preload_confirmation_control_s", "close_action_budget",
    "opening_rebound_resets", "blockage_loss_resets", "opening_controller", "open_confirmation_steps",
    "required_open_confirmation_steps", "open_confirmation_control_s", "open_action_budget",
    "open_depth_confirmation_samples", "trajectory_waypoint_count", "exec_sequence", "mode",
    "planner_variant", "candidate_count", "selected_pose_ik_q", "render_image_3d_path",
    "rgbd_collision_estimated", "input_image_id", "target_robodojo_env_m", "safe_eef_pose",
    "next_eef_move", "gripper_transition_handled", "gripper_control", "plan_stale_action_steps_at_start",
    "stop_after_safe", "requested_back_m", "observation_sequence_start", "observation_sequence_end",
    "stall_limit", "keep_ori_arm", "retrace_used", "retrace_waypoints_available_by_arm",
    "retrace_waypoints_completed", "requested_max_dq_per_step", "effective_max_dq_per_step",
    "tolerance_rad", "max_gripper_error", "gripper_tolerance", "target_qpos", "start_qpos",
    "error_rad", "achieved_qpos", "control_mode", "start_eef_pose", "target_eef_pose",
    "pixel_uv", "source", "unit", "neighborhood_interpolation", "action_budget_policy",
    "action_budget_exhausted", "execution_waypoint_count", "physical_open_verified",
    "translation_frame", "grasp_detected", "per_arm_detail", "ideal_grasp_vol_cm3", "overlap_frac",
}
# Tools whose whole output is instructions or a small catalogue: printed as is.
PASSTHROUGH_TOOLS = {"activate_skill", "deactivate_skill"}
# Bounded structured payloads of the V2 macro tools: printed whole (rounded).
STRUCTURED_KEYS = {"hands_m", "points", "stages", "left", "right", "pairwise_distance_m", "heights_m", "grid_size_cells", "lift_before_home"}
# Explanatory text is printed in full.
LONG_TEXT_KEYS = {"instructions", "message", "hint", "note", "warning", "next_step", "error"}
DROP_PATTERNS = re.compile(
    r"(_metadata|_build|_semantics|_convention|_contract|_policy|_source|_version|_digest|"
    r"_trace|_audit|_qvel|^exact_opening|^ideal_|^robust_|^inflated_|^closure_evidence|"
    r"^compat_|_query_|^execution_(controller|schedule|target)|^dense_|^signed_|"
    r"^stream_recovery|^waypoint_completion|_preflight_error$|^plan_requested_)"
)
MAX_STRING = 240
MAX_LIST = 8


def _round(value):
    if isinstance(value, float):
        return round(value, 4)
    if isinstance(value, list):
        return [_round(v) for v in value]
    if isinstance(value, dict):
        return {k: _round(v) for k, v in value.items()}
    return value


def _short(value, root: str, limit: int = MAX_STRING):
    """Return a printable copy of a small value, or None when it is too big to print."""
    if isinstance(value, str):
        if root and value.startswith(root + os.sep):
            value = os.path.relpath(value, root)
        return value if len(value) <= limit else value[:limit] + "…"
    if value is None or isinstance(value, (bool, int, float)):
        return _round(value)
    if isinstance(value, list):
        if len(value) <= MAX_LIST and all(isinstance(v, (int, float, str, bool)) or v is None for v in value):
            return [_short(v, root) for v in value]
        if len(value) <= 2 and all(isinstance(v, list) and len(v) <= MAX_LIST for v in value):
            return [_short(v, root) for v in value]
        return None
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            if k in DROP_KEYS or DROP_PATTERNS.search(k):
                continue
            s = _short(v, root)
            if s is None:
                return None
            out[k] = s
        return out if len(str(out)) <= 400 else None
    return None


# Tools that do not move the robot: they report on the image they were given, not on the
# capture taken after them (which shows the same scene).
NO_MOTION_TOOLS = {"measure_points", "measure_planar_pose", "check_reach", "zoom_image", "top_down_map", "read_depth"}


def _tool_view(tool: str, result: dict) -> dict:
    """Drop per-tool detail an agent does not act on (kept in full_result)."""
    result = dict(result)
    if tool in NO_MOTION_TOOLS:
        # The capture taken after the call shows the same scene; report the input image.
        result.pop("rgb_path", None)
        if result.get("input_image_id"):
            result["image_id"] = result["input_image_id"]
        elif tool not in ("zoom_image", "top_down_map"):
            result.pop("image_id", None)
    robot = result.get("robot") or (result.get("observation") or {}).get("robot") or {}
    hands = {side: (robot.get(f"eef_{side}") or {}).get("pos") for side in ("left", "right")}
    if tool not in NO_MOTION_TOOLS and all(isinstance(h, list) and len(h) >= 3 for h in hands.values()):
        result["hands_m"] = {side: [round(float(c), 3) for c in h[:3]] for side, h in hands.items()}
    if tool in ("open_gripper", "close_gripper"):
        result.pop("grasp_volume_three_views_path", None)  # no longer attached for gripper calls
    if tool == "measure_points" and isinstance(result.get("points"), list):
        result["points"] = [{k: p[k] for k in (
            "uv", "world_m", "depth_m", "radius_px", "center_depth_m", "depth_range_m",
            "error", "warning") if k in p}
                            for p in result["points"] if isinstance(p, dict)]
        if len(result["points"]) > 4:
            result.pop("pairwise_distance_m", None)
    if tool == "check_reach" and isinstance(result.get("points"), list):
        # Keep fingers_horizontal and the held_point rows: they were printed as nulls, and the agent
        # concluded an arm could not hang a mug that a forward-pointing hand reaches (Qwen hang_mugs-3 11-03).
        rows = []
        for row in result["points"]:
            if "held_point_target_m" in row:  # held_point mode
                rows.append({"held_point_target_m": row.get("held_point_target_m"),
                             "hand_target_m": row.get("hand_target_m"), "reachable": row.get("reachable"),
                             "ik_error_m": (row.get("at_target") or {}).get("position_error_m"),
                             "above_ik_error_m": (row.get("above_target") or {}).get("position_error_m")})
                continue
            if "not_checked" in row:
                rows.append({"point_world_m": row.get("point_world_m"), "not_checked": row["not_checked"]})
                continue
            short = {"point_world_m": row.get("point_world_m"), "recommended_arm": row.get("recommended_arm")}
            for arm in [a for a in ("left", "right") if a in row]:
                info = row.get(arm) or {}
                if info.get("reachable"):
                    short[arm] = {"reachable": True, "yaw_deg": info.get("yaw_deg"),
                                  **({"tilt_deg": info["tilt_deg"]} if info.get("tilt_deg") else {})}
                else:
                    short[arm] = {"reachable": False, "ik_error_m": info.get("position_error_m")}
                    side = info.get("fingers_horizontal")
                    if isinstance(side, dict):
                        short[arm]["fingers_horizontal"] = {k: side.get(k) for k in (
                            "reachable", "fingers_toward", "hand_target_m", "how") if side.get(k) is not None}
            rows.append(short)
        result["points"] = rows
    return result


def compact(result: dict, root: str = "", tool: str | None = None) -> dict:
    """Printed view of a tool result; see module docstring."""
    if not isinstance(result, dict) or (tool or result.get("tool")) in PASSTHROUGH_TOOLS:
        return result
    result = _tool_view(tool or result.get("tool"), result)
    root = os.path.abspath(root) if root else ""
    out = {}
    for key, value in result.items():
        if key in DROP_KEYS or DROP_PATTERNS.search(key):
            continue
        if key == "error" and value is None:
            continue
        if value is None or value == [] or value == {}:
            continue
        if key in STRUCTURED_KEYS:
            out[key] = _round(value)
            continue
        s = _short(value, root, 4000 if key in LONG_TEXT_KEYS else MAX_STRING)
        if s is not None:
            out[key] = s
    history = result.get("history")
    if isinstance(history, str):
        rel = os.path.relpath(history, root) if root and history.startswith(root) else history
        out["full_result"] = rel.rstrip("/") + "/result.json"
    return out
