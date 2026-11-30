"""Attach exactly the RGB images emitted by the current Bash tool call."""
import base64
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]


def process(event):
    if event.get("hook_event_name") == "PreToolUse":
        return {}
    stdout = event.get("tool_response", {}).get("stdout", "")
    images = []
    seen = set()
    for raw in re.findall(r"^IMAGE: (.+)$", stdout, flags=re.MULTILINE):
        path = Path(raw).resolve(strict=True)
        if not path.is_relative_to(ROOT / "tool_call_history") or path.suffix != ".png":
            raise ValueError("image must be a current workspace tool observation")
        if path in seen:
            continue
        seen.add(path)
        data = path.read_bytes()
        images.append({"type": "image", "source": {"type": "base64", "media_type": "image/png",
                       "data": base64.b64encode(data).decode()}})
        record = {"tool_call_id": event.get("tool_use_id"), "image": str(path.relative_to(ROOT)),
                  "sha256": hashlib.sha256(data).hexdigest()}
        with (ROOT / ".runtime/images_shown.jsonl").open("a") as out:
            out.write(json.dumps(record) + "\n")
    if not images:
        return {}
    return {"hookSpecificOutput": {"updatedToolOutput": {"structuredContent": [
        {"type": "text", "text": stdout}, *images]}}}
