from types import SimpleNamespace

import numpy as np
import pytest

import tools.press_down as press


@pytest.mark.parametrize("blocked", [False, True])
def test_press_reports_fingertip_motion_not_verified_part_travel(monkeypatch, blocked):
    ctx = SimpleNamespace(pose=np.array([0.0, 0.0, 1.3, 0.0, 0.0, 0.0, 1.0]), result=None)
    ctx.world = SimpleNamespace(
        eef_pose_list=lambda arm: ctx.pose.tolist(),
        gripper_qpos_list=lambda arm: [0.0],
        hold_action=lambda: None,
    )
    snapshot = SimpleNamespace(depth=None, intrinsic_matrix=None, extrinsic_matrix=None)
    monkeypatch.setattr(press, "_head_snapshot", lambda *args: snapshot)
    monkeypatch.setattr(press, "click_world", lambda *args, **kwargs: np.array([0.2, 0.0, 1.0]))
    monkeypatch.setattr(press, "ik_reach", lambda *args: {"reachable": True})
    monkeypatch.setattr(press, "axes", lambda *args: {"fingers": np.array([0.0, 0.0, -1.0])})
    monkeypatch.setattr(press, "stage_report", lambda name, *args: {"stage": name, "steps": 1})
    monkeypatch.setattr(press, "_set_result", lambda _ctx, _tool, result: setattr(ctx, "result", result))

    def servo(_ctx, _arm, target, **kwargs):
        is_press = kwargs["max_steps"] == 12
        if not (blocked and is_press):
            ctx.pose = np.asarray(target)
        yield None
        return {"converged": not (blocked and is_press), "position_error_m": 0.0}

    monkeypatch.setattr(press, "servo_to", servo)
    list(press.press_down(ctx, "head", 500, 500, arm="right", session_id="test"))

    assert ctx.result["ok"] is True
    assert ctx.result["press_verified"] is False
    assert "does not verify" in ctx.result["warning"]
    if blocked:
        assert "fingertip movement stalled" in ctx.result["stop"]
        assert "part movement is unverified" in ctx.result["stop"]
