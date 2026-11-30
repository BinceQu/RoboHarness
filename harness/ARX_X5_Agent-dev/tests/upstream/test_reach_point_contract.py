"""A grasp-center reach query and a held-hand query use different origins."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

import tools.check_reach as reach
import tools.util.v2_macros as macros
from tools.util.compact import compact


@pytest.mark.parametrize("height", [0.0, 0.1])
@pytest.mark.parametrize("keep_orientation", [False, True])
def test_query_origin_matches_mode(monkeypatch, height, keep_orientation):
    point = np.array([0.012, -0.102, 0.9655])
    hand = [0.012, -0.102, 1.0084, 0.5, -0.5, 0.5, 0.5]
    ctx = SimpleNamespace(world=SimpleNamespace(
        eef_pose_list=Mock(return_value=hand), hold_action=Mock(return_value={"hold": True})))
    checked = []

    def ik(_ctx, arm, pose):
        checked.append(np.array(pose))
        return {"reachable": True, "position_error_m": 0.0,
                "orientation_error_deg": 0.0, "max_joint_change_rad": 0.1}

    result = Mock()
    monkeypatch.setattr(reach, "ik_reach", ik)
    monkeypatch.setattr(macros, "ik_reach", ik)
    monkeypatch.setattr(reach, "_set_result", result)
    assert list(reach.check_reach(
        ctx, points_world=[point.tolist()], arm="left", height_above_m=height,
        keep_hand_orientation=keep_orientation)) == [{"hold": True}]

    expected_z = point[2] + height + (0.0 if keep_orientation else 0.12)
    assert checked
    for pose in checked:
        np.testing.assert_allclose(pose[:3], [point[0], point[1], expected_z])
        if keep_orientation:
            np.testing.assert_allclose(pose[3:], hand[3:])
    assert result.call_args.args[2]["points"][0]["left"]["reachable"]


def test_doc_distinguishes_grasp_center_from_hand_position():
    doc = " ".join(reach.check_reach.__doc__.split())
    assert "grasp centers, not hand positions" in doc
    assert "0.12 m" in doc
    assert "does not check the travel path or collisions" in doc


@pytest.mark.parametrize("turn", [None, {"pitch": -64}])
@pytest.mark.parametrize("reachable", [False, True])
def test_held_point_receipt_does_not_certify_object_pose(monkeypatch, turn, reachable):
    hand = [0.012, -0.102, 1.0084, 0.5, -0.5, 0.5, 0.5]
    point = [0.02, 0.01, 0.88]
    held = [0.012, -0.102, 0.88]
    ctx = SimpleNamespace(world=SimpleNamespace(
        eef_pose_list=Mock(return_value=hand), hold_action=Mock(return_value={"hold": True})))
    checked = []

    def ik(_ctx, arm, pose):
        checked.append(np.array(pose))
        return {"reachable": reachable, "position_error_m": 0.0 if reachable else 0.1,
                "orientation_error_deg": 0.0, "max_joint_change_rad": 0.1}

    result = Mock()
    monkeypatch.setattr(reach, "ik_reach", ik)
    monkeypatch.setattr(reach, "_set_result", result)
    assert list(reach.check_reach(
        ctx, points_world=[point], arm="left", held_point=held, turn=turn,
        height_above_m=0.05)) == [{"hold": True}]

    raw = result.call_args.args[2]
    printed = compact({"tool": "check_reach", **raw})
    assert printed["note"] == raw["note"]
    for text in ("Endpoint IK only", "rigidly follows the hand", "not object axes",
                 "grasp retention", "object orientation", "collisions", "remeasure"):
        assert text in printed["note"]
    assert printed["points"][0]["reachable"] is reachable
    assert printed["points"][0]["held_point_target_m"] == point
    assert len(checked) == 2
    np.testing.assert_allclose(checked[1][:3] - checked[0][:3], [0, 0, 0.05])
    np.testing.assert_allclose(checked[0][:3], printed["points"][0]["hand_target_m"], atol=5e-5)
