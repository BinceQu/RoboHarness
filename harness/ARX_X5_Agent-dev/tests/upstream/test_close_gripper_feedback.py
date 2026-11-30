"""Aperture reports closure evidence, not visual proof of an empty hand."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from tools.close_gripper import close_gripper
from tools.util import motion_common as motion
from tools.util.compact import compact


def close_result(monkeypatch, apertures, arm="left"):
    readings = {"left": 1.0, "right": 1.0}
    world = SimpleNamespace(
        gripper_qpos_list=lambda side: [readings[side]],
        gripper_command_latch=lambda side: 0.0,
        eef_pose_list=lambda side: [0, 0, 1, 1, 0, 0, 0],
        hold_action=lambda: "hold",
        _official_adapter=SimpleNamespace(status=lambda: {"sequence": 1}),
    )
    ctx = SimpleNamespace(world=world, result=None)
    ctx.set_result = lambda value: setattr(ctx, "result", value)
    monkeypatch.setattr(motion, "_GripperArmHold", lambda world: SimpleNamespace(audit=lambda: {}))

    def drive(ctx, *, arm, **kwargs):
        yield "close_" + arm
        readings[arm] = apertures[arm]
        return dict(
            action_steps=1, elapsed_s=0.04, stop_reason="fixture_close", trace=[],
            closure_candidate_reason="fixture", confirmation_steps=1,
            required_confirmation_steps=1, confirmation_control_s=0.04,
            control_elapsed_s=0.04, action_budget=12, rebound_resets=0,
            blockage_loss_resets=0,
        )

    monkeypatch.setattr(motion, "_drive_close_gripper_target", drive)
    actions = list(close_gripper(ctx, arm=arm))
    expected = ["close_left", "hold", "close_right", "hold"] if arm == "both" else ["close_" + arm, "hold"]
    assert actions == expected
    return ctx.result


@pytest.mark.parametrize("aperture", [0.0, motion.GRIPPER_EMPTY_CLOSE])
def test_zero_width_close_is_unconfirmed_not_proven_empty(monkeypatch, aperture):
    result = close_result(monkeypatch, {"left": aperture})
    assert result["holding"] is False  # Existing numeric heuristic is unchanged.
    assert result["ok"] is False
    assert result["holding_status"] == "unconfirmed"
    assert "not proof of an empty hand" in result["error"]
    assert "Cloth" in result["error"]
    assert "wrist image" in result["error"]
    assert compact(result)["holding_status"] == "unconfirmed"
    assert (result["action_steps"], result["stop_reason"]) == (1, "fixture_close")


@pytest.mark.parametrize("aperture", [0.02, 0.3])
def test_partial_close_keeps_existing_purchase_heuristic(monkeypatch, aperture):
    result = close_result(monkeypatch, {"left": aperture})
    assert result["ok"] and result["holding"]
    assert result["holding_status"] == "obstruction_detected"
    assert result["error"] is None
    assert (result["action_steps"], result["stop_reason"]) == (1, "fixture_close")


def test_unclosed_gripper_is_still_a_failure(monkeypatch):
    result = close_result(monkeypatch, {"left": 1.0})
    assert not result["ok"] and not result["holding"]
    assert result["holding_status"] == "not_closed"
    assert "did not close" in result["error"]


def test_two_arm_compact_output_preserves_each_holding_status(monkeypatch):
    result = close_result(monkeypatch, {"left": 0.0, "right": 0.3}, arm="both")
    printed = compact(result)
    assert printed["left"]["holding_status"] == "unconfirmed"
    assert printed["right"]["holding_status"] == "obstruction_detected"
    assert printed["action_steps"] == 2


def test_close_contract_documents_thin_material_uncertainty():
    root = Path(__file__).resolve().parents[2]
    for text in (close_gripper.__doc__, (root / "tools/README.md").read_text()):
        assert "not proof of an empty hand" in text
        assert "Cloth" in text
        assert "holding_status" in text


def test_baseline_skill_does_not_restore_empty_hand_certainty():
    root = Path(__file__).resolve().parents[2]
    text = (root / "skills/robodojo-baseline/SKILL.md").read_text()
    assert "fingers closed fully: nothing between them" not in text
    assert "do not prove an empty hand" in text
    assert "pinched or snagged" in text
