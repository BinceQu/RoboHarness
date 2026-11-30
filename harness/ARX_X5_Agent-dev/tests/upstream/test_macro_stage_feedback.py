"""Macro feedback preserves pose failures hidden by positional acceptance."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tools.util.v2_macros import stage_report


@pytest.mark.parametrize("reason", [
    "ik_failed: policy-local X5 IK could not find a Cartesian-improving joint target",
    "tracking_stalled",
])
def test_near_position_keeps_orientation_failure(reason):
    ctx = SimpleNamespace(world=SimpleNamespace(eef_pose_list=Mock(
        return_value=[0.1, -0.2, 0.9, 1.0, 0.0, 0.0, 0.0])))
    tracking = {"action_steps": 44, "stop_reason": reason,
                "position_error_m": 0.0001, "orientation_error_deg": 19.0,
                "converged": False}

    report = stage_report("lower", tracking, [0.1, -0.2, 1.1], ctx, "left")

    assert report["controller_stop_reason"] == reason
    assert report["stop_reason"] == (
        "position_reached_only" if reason.startswith("ik_failed") else reason)
    assert report["converged"] is False
    assert report["orientation_error_deg"] == 19.0
    assert report["position_error_m"] == 0.0001
    assert report["steps"] == 44
    assert report["moved_m"] == 0.2


@pytest.mark.parametrize("converged,expected", [
    (True, "target_reached"),
    (False, "position_reached_only"),
    (None, "position_reached_only"),
])
def test_near_position_only_reports_full_target_when_pose_converged(converged, expected):
    ctx = SimpleNamespace(world=SimpleNamespace(eef_pose_list=Mock(
        return_value=[0.1, -0.2, 0.9, 1.0, 0.0, 0.0, 0.0])))
    reason = "ik_failed: policy-local X5 IK could not find a Cartesian-improving joint target"
    tracking = {"action_steps": 14, "stop_reason": reason, "position_error_m": 0.0001}
    if converged is not None:
        tracking["converged"] = converged
    report = stage_report("approach", tracking, [0.1, -0.2, 1.1], ctx, "right")

    assert report["stop_reason"] == expected
    assert report["controller_stop_reason"] == reason
    assert "orientation_error_deg" not in report


def test_unreached_position_keeps_ik_failure():
    ctx = SimpleNamespace(world=SimpleNamespace(eef_pose_list=Mock(
        return_value=[0.1, -0.2, 0.9, 1.0, 0.0, 0.0, 0.0])))
    reason = "ik_failed: no Cartesian-improving target"
    tracking = {"action_steps": 14, "stop_reason": reason, "position_error_m": 0.03,
                "converged": False, "orientation_error_deg": 0.5}
    report = stage_report("approach", tracking, [0.1, -0.2, 1.1], ctx, "right")

    assert report["stop_reason"] == reason
    assert report["controller_stop_reason"] == reason


def test_contact_stage_does_not_invent_orientation_measurement():
    ctx = SimpleNamespace(world=SimpleNamespace(eef_pose_list=Mock(
        return_value=[0.1, -0.2, 0.9, 1.0, 0.0, 0.0, 0.0])))
    tracking = {"action_steps": 8, "stop_reason": "contact",
                "position_error_m": 0.02, "converged": False}

    report = stage_report("lower", tracking, [0.1, -0.2, 1.1], ctx, "left")

    assert report["controller_stop_reason"] == "contact"
    assert report["converged"] is False
    assert "orientation_error_deg" not in report
