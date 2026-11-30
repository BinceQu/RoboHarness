"""Bounded native image receipts retain action-budget and terminal evidence."""

import base64
import hashlib
import json

import pytest

from tools.util import observation_hook as hook


@pytest.fixture
def delivery(tmp_path, monkeypatch):
    pending = tmp_path / "pending.json"
    pending.write_text('{"counter": 0}')
    record = tmp_path / "tool_call_history/000001_carry_held_object/result.json"
    record.parent.mkdir(parents=True)
    raw = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aXioAAAAASUVORK5CYII="
    )
    picture = record.parent / "head.png"
    picture.write_bytes(raw)
    receipt = {
        "tool": "carry_held_object", "image_id": "img_1",
        "steps_used": 700, "steps_left": 0, "evaluator_action_count": 15,
        "episode_ended": True, "error": "episode ended before release",
        "plan_audit": "diagnostic " * 30000,
        "images": [{"path": str(picture), "mime_type": "image/png",
                    "sha256": hashlib.sha256(raw).hexdigest()}],
    }
    record.write_text(json.dumps(receipt))
    monkeypatch.setattr(hook, "binding", lambda event, env: (
        tmp_path, pending, {"latest_image_id": "img_1"}, 1))

    def deliver(stdout):
        result = hook.process({"tool_name": "Bash", "hook_event_name": "PostToolUse",
                               "tool_response": {"stdout": stdout, "stderr": ""}})
        return result["hookSpecificOutput"]["updatedToolOutput"]["structuredContent"]

    return deliver, record, receipt, raw


@pytest.mark.parametrize("mode", ["cut", "selected_json", "missing_budget", "stale_budget", "other_record", "missing_error"])
def test_truncated_output_retains_budget_and_terminal_state(delivery, mode):
    deliver, record, receipt, raw = delivery
    stdout = '{"tool": "carry_held_object", "stages": [{'
    if mode != "cut":
        short = {"tool": receipt["tool"]}
        if mode != "selected_json":
            short["full_result"] = str(record)
        if mode in {"stale_budget", "other_record", "missing_error"}:
            short.update({k: receipt[k] for k in (
                "steps_used", "steps_left", "episode_ended", "evaluator_action_count")})
        if mode == "stale_budget":
            short["steps_left"] = 15
        if mode == "other_record":
            short["full_result"] = "tool_call_history/000000_capture/result.json"
        stdout = json.dumps(short)
    before = record.read_bytes()
    blocks = deliver(stdout)
    assert blocks[0]["text"] == stdout
    brief = json.loads(blocks[1]["text"])
    for key in ("steps_used", "steps_left", "evaluator_action_count", "episode_ended", "error"):
        assert brief[key] == receipt[key]
    assert brief["full_result_path"] == str(record)
    assert "plan_audit" not in brief
    assert sum(len(b.get("text", "")) for b in blocks) < 3000
    images = [b for b in blocks if b["type"] == "image"]
    assert len(images) == 1
    assert base64.b64decode(images[0]["source"]["data"]) == raw
    assert record.read_bytes() == before


@pytest.mark.parametrize("mode", ["complete", "compact", "cli_compact"])
def test_complete_output_does_not_duplicate_receipt(delivery, mode):
    deliver, record, receipt, _ = delivery
    output = dict(receipt)
    if mode == "compact":
        output.pop("images")
        output.pop("plan_audit")
        output["full_result"] = str(record.relative_to(record.parents[2]))
    elif mode == "cli_compact":
        from tools.util.compact import compact
        output = compact({**receipt, "history": str(record.parent)}, str(record.parents[2]))
    blocks = deliver(json.dumps(output))
    assert not any('"full_result_path"' in b.get("text", "") for b in blocks)
    assert len([b for b in blocks if b["type"] == "image"]) == 1


def test_false_terminal_and_zero_cost_survive(delivery):
    deliver, record, receipt, _ = delivery
    receipt.update(steps_used=0, steps_left=700, evaluator_action_count=0, episode_ended=False)
    record.write_text(json.dumps(receipt))
    brief = json.loads(deliver("truncated")[1]["text"])
    assert brief["steps_used"] == 0
    assert brief["evaluator_action_count"] == 0
    assert brief["episode_ended"] is False


@pytest.mark.parametrize("mode", ["filtered", "compact_without_plan_status"])
def test_filtered_plan_output_keeps_unexecuted_status_and_correct_entrypoint(delivery, mode):
    deliver, record, receipt, raw = delivery
    receipt.update(tool="plan_grasp_point_filter_rgbd_lite", plan_id="plan_000004",
                   steps_used=530, steps_left=270, evaluator_action_count=0,
                   episode_ended=False, error=None, plan_status="ready_not_executed",
                   next_step="Planning only. Use tools/exec_plan_pose.py for plan_000004.")
    record.write_text(json.dumps(receipt))
    stdout = {"plan_id": "plan_000004", "error": None}
    if mode == "compact_without_plan_status":
        stdout.update({key: receipt[key] for key in (
            "steps_used", "steps_left", "evaluator_action_count", "episode_ended")})
        stdout["full_result"] = str(record)
    before = record.read_bytes()
    blocks = deliver(json.dumps(stdout))
    brief = json.loads(blocks[1]["text"])
    assert brief["plan_status"] == "ready_not_executed"
    assert brief["next_step"] == receipt["next_step"]
    assert brief["steps_used"] == 530 and brief["steps_left"] == 270
    assert "plan_audit" not in brief
    assert len(blocks[1]["text"]) < 1000
    assert record.read_bytes() == before
    assert [base64.b64decode(b["source"]["data"]) for b in blocks if b["type"] == "image"] == [raw]


@pytest.mark.parametrize("mode", ["filtered", "missing_warning", "stale_warning"])
def test_filtered_motion_output_keeps_slip_warning(delivery, mode):
    """A target-reached move can still change the grasp (pourliquidintoc-3/call58)."""
    deliver, record, receipt, raw = delivery
    receipt.update(tool="adjust_left_eef_pose_in_head_frame", error=None,
                   episode_ended=False, steps_used=163, steps_left=237,
                   warning="the fingers closed further while holding (aperture 0.23 -> 0.21): "
                           "the held object slid or turned; check a wrist and a head image")
    record.write_text(json.dumps(receipt))
    stdout = "hand [-0.026 -0.243 1.144] steps_left 237 err None stop target_reached"
    if mode != "filtered":
        short = {key: receipt[key] for key in (
            "tool", "error", "steps_used", "steps_left", "episode_ended")}
        short["full_result"] = str(record)
        if mode == "stale_warning":
            short["warning"] = "old warning"
        stdout = json.dumps(short)
    before = record.read_bytes()
    blocks = deliver(stdout)
    assert blocks[0]["text"] == stdout
    brief = json.loads(blocks[1]["text"])
    assert brief["warning"] == receipt["warning"]
    assert brief["steps_left"] == 237
    assert "plan_audit" not in brief
    assert record.read_bytes() == before
    assert [base64.b64decode(b["source"]["data"]) for b in blocks if b["type"] == "image"] == [raw]


def test_long_warning_is_bounded_and_complete_warning_is_not_duplicated(delivery):
    from tools.util.compact import compact

    deliver, record, receipt, _ = delivery
    receipt["warning"] = "slip " * 10000
    record.write_text(json.dumps(receipt))
    brief = json.loads(deliver("truncated")[1]["text"])
    assert brief["warning"] == receipt["warning"][:2048]
    assert len(json.dumps(brief)) < 3000
    receipt["warning"] = "Grip changed; verify the held object."
    record.write_text(json.dumps(receipt))
    output = compact({**receipt, "history": str(record.parent)}, str(record.parents[2]))
    assert output["warning"] == receipt["warning"]
    assert not any('"full_result_path"' in b.get("text", "")
                   for b in deliver(json.dumps(output)))
