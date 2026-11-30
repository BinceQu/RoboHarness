"""Reject invented execution limits instead of silently exceeding them."""

from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import pytest

from tools.exec_plan_pose import exec_plan_pose


@pytest.mark.parametrize("extra", [
    {"max_actions": 25},
    {"max_steps": 25},
    {"max_actions": 0},
    {"max_actions": None},
    {"speed": 0.4},
    {"max_speed": "medium"},
    {"max_actions": 25, "max_steps": 25},
])
def test_unknown_arguments_fail_before_plan_or_motion(extra):
    ctx = SimpleNamespace(plans=Mock(), world=Mock())
    ctx.world.hold_action.return_value = {"type": "hold"}
    with patch("tools.exec_plan_pose._set_result") as result:
        assert list(exec_plan_pose(ctx, plan_id="plan_000006", **extra)) == [
            {"type": "hold"}
        ]
    ctx.plans.load_any.assert_not_called()
    assert ctx.world.mock_calls == [call.hold_action()]
    payload = result.call_args.args[2]
    assert payload["ok"] is False
    assert "nothing was done" in payload["error"]
    assert "not supported" in payload["error"]
    for name in extra:
        assert name in payload["error"]


def test_existing_arguments_still_reach_plan_validation():
    ctx = SimpleNamespace(plans=Mock(), world=Mock())
    ctx.plans.load_any.side_effect = ValueError("test plan validation")
    with patch("tools.exec_plan_pose._set_result") as result:
        list(exec_plan_pose(ctx, plan_id="p", session_id="s", arm="left",
                            stop_after_safe=True, back_m=0.02, timeout_s=30,
                            reset_tool_roll_at_start=False))
    ctx.plans.load_any.assert_called_once_with("p", "s")
    assert result.call_args.args[2]["error"] == "test plan validation"
