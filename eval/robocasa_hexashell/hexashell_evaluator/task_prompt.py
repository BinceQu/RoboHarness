"""Expose the same public task notes as native HexaShell's skills=yes card.

Notes are model input, never backend actions. Keep their source and hash so
results made before the missing-inline-notes fix remain distinguishable.
"""
import hashlib
from pathlib import Path
import re


INPUT_PROTOCOL = "native-task-notes-v1"


def task_prompt(workspace, native_source, task, instruction, horizon):
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", task):
        raise ValueError("Invalid task identifier")
    if type(horizon) is not int or horizon <= 0:
        raise ValueError("Invalid official control horizon")
    relative = Path("skills/robocasa") / (task + ".md")
    source = Path(native_source) / relative
    local = Path(workspace) / relative
    # Only missing files are optional, as in upstream CasaSession.card().
    # Present but changed/unreadable notes must not silently change an input.
    source_bytes = source.read_bytes() if source.exists() else None
    local_bytes = local.read_bytes() if local.exists() else None
    if source_bytes != local_bytes:
        raise ValueError("Workspace task notes differ from sealed native source")
    notes = source_bytes.decode("utf-8").strip() if source_bytes is not None else ""
    receipt = {"input_protocol": INPUT_PROTOCOL, "task": task, "skill": bool(notes),
               "relative_path": relative.as_posix(),
               "sha256": hashlib.sha256(source_bytes).hexdigest() if source_bytes is not None else None,
               "placement": "initial user task card"}
    text = (f"# Task\n\nInstruction (from the benchmark; it is authoritative): {instruction!r}\n"
            f"Task: {task} (RoboCasa)\n\n"
            f"Official budget: {horizon} control steps at 20 Hz. Thinking and sensing cost no steps.\n")
    if notes:
        text += "\n## Notes for this task\n\n" + notes + "\n"
    return text, receipt
