"""Expose the same public task notes as native HexaShell's skills=yes card.

Notes are model input, never backend actions. Keep their source and hash so
results made before the missing-inline-notes fix remain distinguishable.
"""
import hashlib
import json
from pathlib import Path
import re


INPUT_PROTOCOL = "native-task-notes-v1"
HERE = Path(__file__).resolve().parent


def task_prompt(workspace, native_source, task, instruction, horizon):
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", task):
        raise ValueError("Invalid task identifier")
    if type(horizon) is not int or horizon <= 0:
        raise ValueError("Invalid official control horizon")
    relative = Path("skills/robocasa") / (task + ".md")
    local = Path(workspace) / relative
    local_bytes = local.read_bytes() if local.exists() else None
    if native_source is not None:
        source = Path(native_source) / relative
        source_bytes = source.read_bytes() if source.exists() else None
        if source_bytes != local_bytes:
            raise ValueError("Workspace task notes differ from sealed native source")
        notes_bytes = source_bytes
    else:
        pins = json.loads((HERE / "native_sources.json").read_text())
        expected = (pins.get("skill_hashes") or {}).get(task)
        actual = hashlib.sha256(local_bytes).hexdigest() if local_bytes is not None else None
        if expected is not None and actual != expected:
            raise ValueError(f"Workspace task notes hash mismatch for {task}: {actual} != {expected}")
        notes_bytes = local_bytes
    notes = notes_bytes.decode("utf-8").strip() if notes_bytes is not None else ""
    receipt = {"input_protocol": INPUT_PROTOCOL, "task": task, "skill": bool(notes),
               "relative_path": relative.as_posix(),
               "sha256": hashlib.sha256(notes_bytes).hexdigest() if notes_bytes is not None else None,
               "placement": "initial user task card"}
    text = (f"# Task\n\nInstruction (from the benchmark; it is authoritative): {instruction!r}\n"
            f"Task: {task} (RoboCasa)\n\n"
            f"Official budget: {horizon} control steps at 20 Hz. Thinking and sensing cost no steps.\n")
    if notes:
        text += "\n## Notes for this task\n\n" + notes + "\n"
    return text, receipt
