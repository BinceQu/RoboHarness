"""Expose the click contract instead of an opaque **kwargs/float(None) error."""

import inspect
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from tools.plan_press_point import plan_press_point
from tools.util.registry import validate_submission


def test_schema_exposes_required_normalized_clicks():
    signature = inspect.signature(plan_press_point)
    for name in ("u", "v"):
        assert name in signature.parameters
        assert signature.parameters[name].default is inspect.Parameter.empty
    assert "0..1000" in (plan_press_point.__doc__ or "")
    assert "exec_plan_pose" in plan_press_point.__doc__


def test_recorded_wrong_click_names_are_rejected():
    with pytest.raises(ValueError, match="click_x"):
        validate_submission("plan_press_point", {
            "image_id": "img_000049", "click_x": 608, "click_y": 543,
            "plan_arm": "right", "session_id": "rdhint-p-insertkey-2",
        })


@pytest.mark.parametrize("arguments", [{}, {"u": 500}, {"v": 500}])
def test_missing_click_fails_before_snapshot_or_plan(arguments):
    ctx = SimpleNamespace(world=Mock(), set_result=Mock())
    with patch("tools.plan_press_point._contact_plan") as contact:
        with pytest.raises(TypeError, match="required positional argument"):
            list(plan_press_point(ctx, **arguments))
    contact.assert_not_called()
    assert ctx.world.mock_calls == []


@pytest.mark.parametrize("invalid", [None, True, "not-a-number", float("nan"), -1, 1001])
def test_invalid_click_has_named_error_before_snapshot(invalid):
    ctx = SimpleNamespace(world=Mock())
    with patch("tools.plan_press_point._contact_plan") as contact, patch(
        "tools.plan_press_point._set_result"
    ) as result:
        list(plan_press_point(ctx, u=invalid, v=500))
    contact.assert_not_called()
    assert "u must be" in result.call_args.args[2]["error"]


@pytest.mark.parametrize("arm,plan_arm,expected", [
    ("right", None, "right"), ("right", "left", "left"),
    ("any", None, "any"),
])
def test_existing_arguments_forward_without_changing_planner(arm, plan_arm, expected):
    ctx = SimpleNamespace(world=Mock())
    with patch("tools.plan_press_point._contact_plan", return_value={"ok": True}) as contact, patch(
        "tools.plan_press_point._set_result"
    ):
        list(plan_press_point(ctx, u=608, v=543, image_id="image", session_id="s",
                              arm=arm, plan_arm=plan_arm, seed=8,
                              _compat_plan_mode="open", _compat_distance_m=0.12))
    arguments = contact.call_args.kwargs["arguments"]
    assert arguments == {
        "u": 608.0, "v": 543.0, "image_id": "image", "session_id": "s",
        "arm": arm, "plan_arm": expected, "seed": 8,
        "_compat_plan_mode": "open", "_compat_distance_m": 0.12,
    }
    assert contact.call_args.kwargs["contact_kind"] == "press"
