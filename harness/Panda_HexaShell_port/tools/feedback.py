"""Readable tool evidence; serialization never calls a robot or steps physics.

Run this file to read the last recorded tool result. It is a saved observation,
not a fresh measurement. Large arrays are stored as ordinary readable .npy files.
"""
import dataclasses
import json
from pathlib import Path

import numpy as np

MOTIONS = frozenset(("goto", "arc", "push_arc", "rim_pick", "gripper", "home", "wait", "drive"))


def pose_fields(name):
    """Label existing native fields; never measure, infer, or change a pose."""
    fields = {"frame": "fixed_start", "state.at": "grasp_point_xyz_m",
              "state.base": "mobile_base_xy_m", "state.heading": "mobile_base_heading_deg"}
    if name == "state":
        fields.update({"result.at": "grasp_point_xyz_m", "result.base": "mobile_base_xy_m"})
    elif name == "drive":
        fields["result.at"] = "mobile_base_xy_m"
    elif name in ("goto", "arc", "home"):
        fields["result.at"] = "grasp_point_xyz_m"
    return fields


def plain(value, directory=None, key="result"):
    if isinstance(value, np.ndarray):
        if value.size <= 128:
            return value.tolist()
        result = {"shape": list(value.shape), "dtype": str(value.dtype)}
        if directory is not None:
            path = Path(directory) / (key + ".npy")
            np.save(path, value, allow_pickle=False)
            result["array_file"] = str(path)
        return result
    if dataclasses.is_dataclass(value):
        result = {f.name: plain(getattr(value, f.name), directory, key + "-" + f.name)
                  for f in dataclasses.fields(value)}
        # These native properties were lost by dataclasses.asdict-style output.
        # Do not enumerate arbitrary properties (Spot.xyz, for example, can raise).
        for name in ("ok", "steps_left"):
            if isinstance(getattr(type(value), name, None), property):
                result[name] = plain(getattr(value, name), directory, key + "-" + name)
        return result
    if isinstance(value, dict):
        return {str(k): plain(v, directory, key + "-" + str(i))
                for i, (k, v) in enumerate(value.items())}
    if isinstance(value, (tuple, list)):
        return [plain(v, directory, key + "-" + str(i)) for i, v in enumerate(value)]
    if isinstance(value, np.generic):
        return value.item()
    return value


def evidence(name, result, *, before, after, horizon, state=None, previous=None,
             error=None, pending=False, directory=None):
    reasons = []
    if error is not None:
        reasons.append("tool_error")
    if pending:
        reasons.append("pending_acknowledgement_do_not_replay")
    if getattr(result, "blocked", False):
        reasons.append("blocked")
    if getattr(result, "ok", None) is False:
        reasons.append("result_not_ok")
    if name == "rim_pick" and not getattr(result, "dry_run", False) and getattr(result, "holding", None) is not True:
        reasons.append("rim_grasp_not_confirmed")
    if name == "gripper" and getattr(result, "goal", 1) <= .05 and getattr(result, "holding", None) is not True:
        reasons.append("closed_grasp_not_confirmed")
    if previous is not None and state is not None and previous.holding is True and state.holding is not True:
        reasons.append("previous_hold_lost")
    width_change = None
    if state is not None and state.grasp_m is not None:
        width_change = state.width_m - state.grasp_m
        if abs(width_change) >= .002:
            reasons.append("grasp_width_changed_check_image")
    return {"tool": name, "result_type": type(result).__name__ if error is None else None,
            "budget": {"step": after, "horizon": horizon,
                       "steps_left": max(0, horizon - after), "steps_consumed": after - before},
            "review_required": bool(reasons), "review_reasons": reasons,
            "pending_acknowledgement": pending,
            "error": None if error is None else {"type": type(error).__name__, "message": str(error)},
            "state": plain(state), "pose_fields": pose_fields(name),
            "grasp_width_change_m": width_change,
            "summary": str(result) if error is None else str(error),
            "result": plain(result, directory)}


def preview(value, path, limit=8000):
    text = json.dumps(value, ensure_ascii=False)
    if len(text) <= limit:
        return {**value, "full_feedback_file": str(path)}
    # Keep the complete data in the sidecar. Safety evidence leads the console
    # output even for huge perception results or long native error text.
    keep = {k: value[k] for k in ("tool", "result_type", "budget", "review_required",
            "review_reasons", "pending_acknowledgement", "error", "state", "pose_fields", "grasp_width_change_m")}
    if keep["error"] is not None:
        keep["error"] = {**keep["error"], "message": keep["error"]["message"][:1600]}
    return {**keep, "summary": value["summary"][:1600], "full_feedback_file": str(path),
            "console_preview_only": True}


def pending_snapshot(runtime):
    """Inspect the client fence without connecting, acknowledging or removing it."""
    path = Path(runtime) / "pending.json"
    result = {"fence_present": False, "backend_state_checked": False}
    try:
        raw = path.read_text()
    except FileNotFoundError:
        pass
    except OSError as error:
        result.update(fence_present=True, inspection_error=type(error).__name__)
    else:
        result["fence_present"] = True
        try:
            value = json.loads(raw)
            if not isinstance(value, dict):
                raise ValueError("pending record must be an object")
            result.update({key: value[key] for key in
                           ("op", "session_id", "request_id", "call_id", "expected_sequence")
                           if key in value})
        except (ValueError, TypeError) as error:
            result["inspection_error"] = type(error).__name__
    # An interrupted atomic write can leave only this file, including zero
    # bytes. It is unresolved evidence, not a published request or an ACK.
    # Never parse it or promote its contents to transport identifiers.
    try:
        temporary = (Path(runtime) / "pending.json.tmp").stat()
    except FileNotFoundError:
        pass
    except OSError as error:
        result.update(fence_present=True,
                      temporary_inspection_error=type(error).__name__)
    else:
        result.update(fence_present=True, temporary_fence_present=True,
                      temporary_fence_bytes=temporary.st_size)
    return result


def saved_feedback(root):
    """Return saved evidence with a conservative, read-only client-fence check.

    Reading before and after the saved result avoids reporting an old negative
    when a fence is created during that read. A present fence never proves that
    the backend did not commit; reconciliation belongs to the transport.
    """
    runtime = Path(root) / ".runtime"
    before = pending_snapshot(runtime)
    path = runtime / "latest_feedback.json"
    try:
        value = json.loads(path.read_text())
        if not isinstance(value, dict):
            raise ValueError("saved feedback must be an object")
    except (OSError, ValueError, TypeError) as error:
        value = {"summary": "No readable saved tool feedback.",
                 "feedback_read_error": type(error).__name__}
    after = pending_snapshot(runtime)
    fence = after if after["fence_present"] else before
    recorded_pending = bool(value.get("pending_acknowledgement"))
    pending = recorded_pending or fence["fence_present"]
    reasons = list(value.get("review_reasons") or [])
    if pending and "pending_acknowledgement_do_not_replay" not in reasons:
        reasons.append("pending_acknowledgement_do_not_replay")
    return {**value, "feedback_snapshot_only": True, "state_is_current": False,
            "feedback_source_file": str(path),
            "recorded_pending_acknowledgement": recorded_pending,
            "pending_acknowledgement": pending, "pending_snapshot": fence,
            "review_required": bool(value.get("review_required")) or pending,
            "review_reasons": reasons}


if __name__ == "__main__":
    print(json.dumps(saved_feedback(Path(__file__).resolve().parents[1]), ensure_ascii=False))
