"""A stopped carry reports commands and aperture, not unobserved object retention."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

import tools.carry_held_object as carry


@pytest.mark.parametrize("reason", [
    "joint_tracking_blocked", "stalled_collision", "ik_failed: test", "max_steps",
])
@pytest.mark.parametrize("end_aperture", [0.58, 0.12, 0.0])
def test_failed_carry_does_not_promise_still_holding(reason, end_aperture):
    world = SimpleNamespace(
        eef_pose_list=Mock(return_value=[0.1, -0.2, 1.0, 0.0, 0.0, 0.0, 1.0]),
        gripper_qpos_list=Mock(side_effect=[[0.58], [end_aperture], [end_aperture]]),
        hold_action=Mock(return_value={"type": "hold"}),
    )
    ctx = SimpleNamespace(world=world)
    tracking = {"converged": False, "position_error_m": 0.05,
                "stop_reason": reason, "action_steps": 22}

    def stopped_servo(*args, **kwargs):
        yield {"type": "test_servo"}
        return tracking

    report = {"stage": "lift", "steps": 22, "stop_reason": reason,
              "position_error_m": 0.05, "hand_world_m": [0.1, -0.2, 1.0]}
    with patch.object(carry, "ik_reach", return_value={"reachable": True}), \
            patch.object(carry, "servo_to", side_effect=stopped_servo) as servo, \
            patch.object(carry, "stage_report", return_value=report), \
            patch.object(carry, "_gripper") as gripper, \
            patch.object(carry, "_set_result") as result:
        actions = list(carry.carry_held_object(
            ctx, "right", 0.05, -0.1, z=1.0, release=True))

    assert actions == [{"type": "test_servo"}, {"type": "hold"}]
    servo.assert_called_once()
    gripper.assert_not_called()
    payload = result.call_args.args[2]
    assert payload["ok"] is False
    assert payload["action_steps"] == 22
    assert payload["stages"] == [report]
    assert payload["gripper_qpos_before"] == [0.58]
    assert payload["gripper_qpos_after"] == [end_aperture]
    assert payload["stages"][0]["gripper_qpos_after"] == [end_aperture]
    assert "still holding" not in payload["error"]
    if end_aperture == 0.0:
        assert "fully closed after the lift stage" in payload["error"]
        assert "loss may have happened earlier" in payload["error"]
        assert "during the lift stage" not in payload["error"]
        assert "thin part turned edge-on" in payload["error"]
    else:
        assert "No release was commanded" in payload["error"]
        assert "does not confirm the object is still held" in payload["error"]
        if reason.startswith("ik_failed"):
            assert "kinematic limit" in payload["error"]
        elif reason in ("joint_tracking_blocked", "stalled_collision"):
            assert "not a reach limit" in payload["error"]
