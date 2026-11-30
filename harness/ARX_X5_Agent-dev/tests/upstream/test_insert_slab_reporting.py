from types import SimpleNamespace

import numpy as np
import pytest

import tools.insert_slab as slab


@pytest.mark.parametrize("stop_mode", ["grasp_lost", "blocked", "height_limit"])
def test_lowering_does_not_claim_unverified_placement(monkeypatch, stop_mode):
    ctx = SimpleNamespace(
        z=1.035,
        rolls=0,
        lower_steps=0,
        aperture=0.1,
        result=None,
    )
    ctx.world = SimpleNamespace(
        gripper_qpos_list=lambda arm: [ctx.aperture],
        hold_action=lambda: None,
    )
    snapshot = SimpleNamespace(depth=None, intrinsic_matrix=None, extrinsic_matrix=None, image_id="head")
    monkeypatch.setattr(slab, "_head_snapshot", lambda *args: snapshot)
    monkeypatch.setattr(slab, "_episode_head_snapshots", lambda *args, **kwargs: [])
    monkeypatch.setattr(slab, "world_points", lambda *args, **kwargs: (None, None, None))
    monkeypatch.setattr(slab, "click_on_height", lambda *args: None)
    monkeypatch.setattr(slab, "slot_from_depth", lambda *args: {
        "center_xy": [0, 0], "axis_xy": [0, 1], "rim_z": 0.9,
        "length_m": 0.14, "width_m": 0.03,
    })
    monkeypatch.setattr(slab, "head_world", lambda *args: (np.empty((0, 3)), "head"))
    monkeypatch.setattr(slab, "pads", lambda *args: np.array([0.0, -0.01, ctx.z]))
    monkeypatch.setattr(slab, "axes", lambda *args: {
        "fingers": np.array([0.0, 1.0, 0.0]),
        "jaw": np.array([1.0, 0.0, 0.0]) if ctx.rolls else np.array([0.0, 0.0, 1.0]),
        "hand": np.zeros(7),
    })
    monkeypatch.setattr(slab, "ik_reach", lambda *args: {"reachable": True})
    monkeypatch.setattr(slab, "yaw_to_align", lambda *args: 0)
    monkeypatch.setattr(slab, "_set_result", lambda _ctx, _tool, result: setattr(ctx, "result", result))

    def move_hand(_ctx, _arm, delta):
        ctx.z += delta[2]
        yield None
        return {"action_steps": 1}

    def adjust(_ctx, _arm, **kwargs):
        if kwargs.get("roll"):
            ctx.rolls += 1
        dz = kwargs.get("z", 0)
        error = None
        if dz < 0:
            ctx.lower_steps += 1
            if stop_mode == "blocked" and ctx.lower_steps == 4:
                error = "arm blocked"
            else:
                ctx.z += dz
            if stop_mode == "grasp_lost" and ctx.lower_steps == 4:
                ctx.aperture = 0
                error = "gripper closed"
        else:
            ctx.z += dz
        yield None
        return {"action_steps": 1, "error": error}

    def gripper(*args):
        yield None

    monkeypatch.setattr(slab, "move_hand", move_hand)
    monkeypatch.setattr(slab, "adjust", adjust)
    monkeypatch.setattr(slab, "_gripper", gripper)
    list(slab.insert_slab(ctx, "head", 500, 500, arm="right", session_id="test"))

    assert ctx.result["error"] is None
    assert ctx.result["placement_verified"] is False
    assert "unverified" in ctx.result["lowering_stop"]
    assert "do not verify" in ctx.result["warning"]
    if stop_mode == "grasp_lost":
        assert "may have" in ctx.result["lowering_stop"]
        assert "stood on the slot bottom" not in ctx.result["lowering_stop"]
    elif stop_mode == "blocked":
        assert "arm may be blocked" in ctx.result["lowering_stop"]


def test_alignment_stops_before_lowering_when_grip_closes(monkeypatch):
    ctx = SimpleNamespace(z=1.035, rolls=0, aperture=0.1, result=None, released=False)
    ctx.world = SimpleNamespace(gripper_qpos_list=lambda arm: [ctx.aperture], hold_action=lambda: None)
    snapshot = SimpleNamespace(depth=None, intrinsic_matrix=None, extrinsic_matrix=None, image_id="head")
    monkeypatch.setattr(slab, "_head_snapshot", lambda *args: snapshot)
    monkeypatch.setattr(slab, "_episode_head_snapshots", lambda *args, **kwargs: [])
    monkeypatch.setattr(slab, "world_points", lambda *args, **kwargs: (None, None, None))
    monkeypatch.setattr(slab, "click_on_height", lambda *args: None)
    monkeypatch.setattr(slab, "slot_from_depth", lambda *args: {
        "center_xy": [0, 0], "axis_xy": [0, 1], "rim_z": 0.9,
        "length_m": 0.14, "width_m": 0.03,
    })
    points = np.tile([0.01, 0.0, 0.97], (100, 1))
    monkeypatch.setattr(slab, "head_world", lambda *args: (points, "head"))
    monkeypatch.setattr(slab, "pads", lambda *args: np.array([0.0, -0.01, ctx.z]))
    monkeypatch.setattr(slab, "axes", lambda *args: {
        "fingers": np.array([0.0, 1.0, 0.0]),
        "jaw": np.array([1.0, 0.0, 0.0]) if ctx.rolls else np.array([0.0, 0.0, 1.0]),
        "hand": np.zeros(7),
    })
    monkeypatch.setattr(slab, "ik_reach", lambda *args: {"reachable": True})
    monkeypatch.setattr(slab, "yaw_to_align", lambda *args: 0)
    monkeypatch.setattr(slab, "_set_result", lambda _ctx, _tool, result: setattr(ctx, "result", result))

    def move_hand(_ctx, _arm, delta):
        ctx.z += delta[2]
        yield None
        return {"action_steps": 1}

    def adjust(_ctx, _arm, **kwargs):
        if kwargs.get("roll"):
            ctx.rolls += 1
        ctx.z += kwargs.get("z", 0)
        if "x" in kwargs:
            ctx.aperture = 0
        yield None
        return {"action_steps": 1}

    def gripper(*args):
        ctx.released = True
        yield None

    monkeypatch.setattr(slab, "move_hand", move_hand)
    monkeypatch.setattr(slab, "adjust", adjust)
    monkeypatch.setattr(slab, "_gripper", gripper)
    list(slab.insert_slab(ctx, "head", 500, 500, arm="right", session_id="test"))

    assert ctx.result["ok"] is False
    assert "aligning across the slot" in ctx.result["error"]
    assert ctx.result["placement_verified"] is False
    assert [s["stage"] for s in ctx.result["stages"]][-1] == "align_across_slot"
    assert not ctx.released
