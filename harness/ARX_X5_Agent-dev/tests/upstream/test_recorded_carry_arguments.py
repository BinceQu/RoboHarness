"""The stackblocks-0 invented carry arguments must fail before any motion."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import tools.carry_held_object as carry
from tools.util.registry import validate_submission


RECORDED = {"top_z": 0.8055, "extra_offset": 0.03, "clearance_cm": 1.0,
            "gripper_on_arrive": "open"}


@pytest.mark.parametrize("extra", [{k: v} for k, v in RECORDED.items()] + [RECORDED])
def test_recorded_carry_arguments_rejected_at_both_boundaries(monkeypatch, extra):
    args = {"arm": "right", "x": 0.0, "y": -0.226, "z": 0.9955, **extra}
    with pytest.raises(ValueError):
        validate_submission("carry_held_object", args)

    world = SimpleNamespace(hold_action=Mock(return_value={"hold": True}),
                            eef_pose_list=Mock())
    result = Mock()
    servo = Mock()
    gripper = Mock()
    monkeypatch.setattr(carry, "_set_result", result)
    monkeypatch.setattr(carry, "servo_to", servo)
    monkeypatch.setattr(carry, "_gripper", gripper)
    assert list(carry.carry_held_object(SimpleNamespace(world=world), **args)) == [{"hold": True}]
    payload = result.call_args.args[2]
    for name in extra:
        assert name in payload["error"]
    assert "nothing was done" in payload["error"]
    assert payload["ok"] is False
    world.eef_pose_list.assert_not_called()
    servo.assert_not_called()
    gripper.assert_not_called()
