"""Grasp feedback must distinguish closed-command purchase from an open hand."""

from types import SimpleNamespace

import numpy as np
import pytest

from tools.util import motion_common as motion


def adjust(monkeypatch, latch, before, after, blocked=False):
    state = SimpleNamespace(aperture=before)
    world = SimpleNamespace(
        eef_pose_list=lambda _: [0.0, 0.0, 1.1, 1.0, 0.0, 0.0, 0.0],
        gripper_command_latch=lambda _: latch,
        gripper_qpos_list=lambda _: [state.aperture],
        arm_qpos_list=lambda _: (motion.X5_JOINT_LOWER + motion.X5_JOINT_UPPER) / 2,
        hold_action=lambda: "hold",
    )
    result = {}
    ctx = SimpleNamespace(world=world, set_result=result.update)

    def drive(*args, **kwargs):
        yield "motion"
        state.aperture = after
        return dict(
            observed_pose=np.asarray(kwargs["target"]),
            position_error_m=0.02 if blocked else 0.0, orientation_error_deg=0.0,
            converged=not blocked, action_steps=1, elapsed_s=0.0, trace=[],
            stop_reason="stalled" if blocked else "target_reached",
            stationary_capture_confirmation=True, cartesian_path_limited=False,
            max_cartesian_step_m=0.01, max_orientation_step_deg=1.0,
            max_joint_delta_per_action_rad=0.01, max_joint_tracking_error_rad=0.0,
            joint_tracking_blocked_threshold_rad=0.1,
        )

    monkeypatch.setattr(motion, "_drive_eef_target", drive)
    actions = list(motion._eef_adjust(
        ctx, tool_name="adjust_left_eef_pose_in_head_frame", arm="left", frame="head",
        forward=None, upward=None, leftward=None, x=0.005, y=None, z=None,
        roll=0, pitch=0, yaw=0, pos_tol=None, ori_tol_deg=2, max_steps=5, timeout_s=5,
    ))
    assert actions == ["motion", "hold"]
    return result


@pytest.mark.parametrize("latch", [None, 1.0, 0.5])
@pytest.mark.parametrize("after", [0.85, 0.0])
def test_open_or_unknown_command_does_not_invent_held_object(monkeypatch, latch, after):
    result = adjust(monkeypatch, latch, 1.0, after)
    assert result["ok"]
    assert result["error"] is None
    assert "opening decreased" in result["warning"]
    assert "no closed-command grasp was established" in result["warning"]
    assert "held object" not in result["warning"]


def test_open_hand_stall_still_reports_motion_error(monkeypatch):
    result = adjust(monkeypatch, 1.0, 1.0, 0.85, blocked=True)
    assert not result["ok"]
    assert "stopped" in result["error"]
    assert "object" not in result["error"]
    assert "no closed-command grasp was established" in result["warning"]


def test_closed_command_purchase_still_warns_on_slip(monkeypatch):
    result = adjust(monkeypatch, 0.0, 0.31, 0.24)
    assert result["ok"]
    assert "closed further while holding" in result["warning"]


def test_closed_command_purchase_still_errors_on_loss(monkeypatch):
    result = adjust(monkeypatch, 0.0, 0.22, 0.0)
    assert not result["ok"]
    assert "object fell" in result["error"]
    assert "thin part turned edge-on" in result["error"]


def test_empty_closed_hand_does_not_invent_a_drop(monkeypatch):
    result = adjust(monkeypatch, 0.0, 0.0, 0.0)
    assert result["ok"]
    assert result["warning"] is None
