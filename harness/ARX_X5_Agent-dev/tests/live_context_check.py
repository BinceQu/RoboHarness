"""What the agent actually receives per tool call (live evaluator required).

Emulates Claude Code: PreToolUse hook, the Bash tool call, PostToolUse hook, then counts
the images and text characters of the tool output the model would read.
    .venv/bin/python tests/live_context_check.py
"""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = str(ROOT / ".venv/bin/python")


def hook(event):
    out = subprocess.run([PY, "-m", "tools.util.observation_hook"], cwd=ROOT, input=json.dumps(event),
                         capture_output=True, text=True, timeout=60)
    return json.loads(out.stdout) if out.stdout.strip() else {}


def call(n, tool, args):
    command = f".venv/bin/python tools/{tool}.py '{json.dumps(args)}'"
    base = {"session_id": "ctxcheck", "tool_use_id": f"t{n}", "tool_name": "Bash",
            "tool_input": {"command": command}}
    hook({**base, "hook_event_name": "PreToolUse"})
    run = subprocess.run(command, shell=True, cwd=ROOT, capture_output=True, text=True, timeout=900)
    post = hook({**base, "hook_event_name": "PostToolUse",
                 "tool_response": {"stdout": run.stdout, "stderr": run.stderr, "interrupted": False}})
    blocks = (post.get("hookSpecificOutput") or {}).get("updatedToolOutput", {}).get("structuredContent")
    if blocks is None:
        blocks = [{"type": "text", "text": run.stdout + run.stderr}]
    images = sum(b.get("type") == "image" for b in blocks)
    chars = sum(len(b.get("text", "")) for b in blocks if b.get("type") == "text")
    captions = [b["text"][:110] for b in blocks if b.get("type") == "text" and b["text"].startswith("[image")]
    print(f"{tool:38s} images={images} text_chars={chars}")
    for c in captions:
        print("    ", c)
    try:
        return json.loads(run.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return {}


cap = call(1, "capture_head_camera", {})
img = cap.get("image_id")
call(2, "measure_points", {"image_id": img, "points": [[294, 448], [534, 517], [681, 429]]})
call(3, "check_reach", {"image_id": img, "points": [[294, 448]], "height_above_m": 0.1})
call(4, "zoom_image", {"image_id": img, "box": [440, 420, 640, 600]})
call(5, "plan_grasp_point_filter_rgbd_lite", {"image_id": img, "u": 681, "v": 429})
call(6, "close_gripper", {"arm": "left"})
call(7, "open_gripper", {"arm": "left"})
call(8, "adjust_left_eef_pose_in_head_frame", {"z": 0.02})
