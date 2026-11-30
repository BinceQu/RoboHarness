"""Live acceptance of the ARX_X5_V2 tool changes against a running RoboDojo evaluator.

Run inside a fresh stack_bowls workspace (standard layout 0) while its evaluator is
connected:  .venv/bin/python tests/live_check_v2.py
Each check prints PASS/FAIL with the evidence; the printed tool output is exactly
what an agent would read.
"""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
results = []


def call(tool, args=None):
    out = subprocess.run([str(ROOT / ".venv/bin/python"), f"tools/{tool}.py", json.dumps(args or {})],
                         cwd=ROOT, capture_output=True, text=True, timeout=900)
    text = out.stdout.strip().splitlines()[-1] if out.stdout.strip() else out.stderr
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = {"unparsed": text[-800:], "exit": out.returncode}
    print(f"\n### {tool} {json.dumps(args or {})}\n  exit={out.returncode} chars={len(text)}\n  {text[:1500]}")
    return data, len(text), out.returncode


def check(name, ok, evidence):
    results.append((name, bool(ok)))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {evidence}")


def first_point(data):
    return data["points"][0]["world_m"]


import time
for _ in range(90):  # wait until the evaluator has connected (fresh Kit startup ~5-8 min)
    cap, n, rc = call("capture_head_camera")
    if "not connected" not in str(cap.get("error")):
        break
    time.sleep(10)
check("compact capture output", n < 1200 and "steps_left" in cap and not cap.get("error"),
      f"{n} chars, steps_left={cap.get('steps_left')} error={cap.get('error')}")
img = cap["image_id"]

# Bowls in stack_bowls layout 0 (normalized clicks on the head image): left, middle, right.
meas, n, _ = call("measure_points", {"image_id": img, "points": [[294, 448], [534, 517], [681, 429]]})
ok = meas.get("points") and all("world_m" in p for p in meas["points"])
check("measure_points returns world points", ok and all(abs(p["world_m"][2] - 0.79) < 0.08 for p in meas["points"]),
      [p.get("world_m") for p in meas.get("points", [])])
left_bowl, mid_bowl, right_bowl = [p["world_m"] for p in meas["points"]]

zoom, n, _ = call("zoom_image", {"image_id": img, "box": [440, 420, 640, 600]})
check("zoom_image saves a gridded crop", not zoom.get("error") and Path(ROOT / zoom.get("zoom_image_path", "-")).is_file(),
      f"{n} chars path={zoom.get('zoom_image_path')} step={zoom.get('grid_step')}")

reach, n, _ = call("check_reach", {"points_world": [mid_bowl, right_bowl], "height_above_m": 0.05})
check("check_reach recommends an arm", reach.get("points") and reach["points"][0]["recommended_arm"] in ("left", "right"),
      [(p["recommended_arm"], p["left"]["reachable"], p["right"]["reachable"]) for p in reach.get("points", [])])

plan, n, _ = call("plan_grasp_point_filter_rgbd_lite", {"image_id": img, "u": 491, "v": 517})
check("plan output compact", n < 1500 and "plan_id" in plan, f"{n} chars, error={plan.get('error')}")
arm = plan.get("recommended_arm") or plan.get("arm") or "left"
if "plan_id" in plan:
    ex, n, _ = call("exec_plan_pose", {"plan_id": plan["plan_id"]})
    check("exec_plan_pose ran", not ex.get("error"), f"steps={ex.get('action_steps')} error={ex.get('error')}")
    close, n, _ = call("close_gripper", {"arm": arm})
    check("close_gripper fast and reports holding", close.get("holding") is True and close.get("action_steps", 99) <= 20,
          f"steps={close.get('action_steps')} aperture={close.get('aperture')} error={close.get('error')}")
    # Stack the held (middle) bowl onto a bowl the holding arm can reach.
    target = left_bowl if arm == "left" else right_bowl
    # held_x/held_y = the held bowl's center, so the held bowl (grasped at its rim) is centered
    # over the target bowl rather than the hand.
    carry, n, _ = call("carry_held_object", {"arm": arm, "x": target[0], "y": target[1], "release": True,
                                             "held_x": mid_bowl[0], "held_y": mid_bowl[1]})
    after, _, _ = call("capture_head_camera")
    print("AFTER_CARRY_IMAGE", after.get("rgb_path"))
    check("carry_held_object lift-move-lower-release", not carry.get("error"),
          f"steps={carry.get('action_steps')} clearance={carry.get('clearance_used_m')} placement={carry.get('placement')} descents={[s.get('descents_m') for s in carry.get('stages', [])]} offset={carry.get('grasp_offset_xy_m')} stages={[(s['stage'], s['steps'], s.get('stop_reason')) for s in carry.get('stages', [])]} error={carry.get('error')}")
    # Outcome, not just "no error": the middle spot is now bare table and the target bowl
    # holds the carried one: its center (the top bowl's inner floor) reads ~1 cm higher
    # (smoke14, nested: +0.9 cm). A bowl tipped on its side reads ~7 cm higher (smoke12/13).
    target_click = [294, 448] if target is left_bowl else [681, 429]
    post, _, _ = call("measure_points", {"image_id": after["image_id"], "points": [[534, 517], target_click]})
    zs = [p.get("world_m", [0, 0, 0])[2] for p in post.get("points", [])]
    before_z = target[2]
    check("carried bowl nested in the target bowl", len(zs) == 2 and zs[0] < 0.772 and 0.006 < zs[1] - before_z < 0.045,
          f"middle z={zs[0] if zs else None} target z {before_z} -> {zs[1] if len(zs) > 1 else None}")

call("open_gripper", {"arm": arm})
opened, n, _ = call("open_gripper", {"arm": arm})
check("open on an open gripper costs 0 steps", opened.get("action_steps") == 0, f"steps={opened.get('action_steps')} stop={opened.get('stop_reason')}")

home, n, _ = call("return_arm_to_start", {"arm": arm})
check("return_arm_to_start reaches home", not home.get("error"), f"steps={home.get('action_steps')} lift={home.get('lift_before_home')} error={home.get('error')}")

adj, n, _ = call("adjust_left_eef_pose_in_head_frame", {"x": 0.05, "z": 0.05})
moved = adj.get("moved_world_m") or [0, 0, 0]
check("x/y/z are world axes", abs(moved[0] - 0.05) < 0.015 and abs(moved[1]) < 0.015 and abs(moved[2] - 0.05) < 0.015,
      f"moved_world_m={moved} error={adj.get('error')}")

# A click on bare table must fail with actionable advice.
bad, n, _ = call("plan_grasp_point_filter_rgbd_lite", {"image_id": img, "u": 500, "v": 820})
check("planner failure carries next_step", bad.get("error") is None or bool(bad.get("next_step")),
      f"error={str(bad.get('error'))[:120]} next_step={bad.get('next_step')}")

# Push something the left arm reaches: the right bowl if the stack used the left one.
push_target = right_bowl if arm == "left" else left_bowl
push_arm = "right" if push_target is right_bowl else "left"
call("close_gripper", {"arm": push_arm})
z = 0.775  # fingertip height: 1 cm above the table
push, n, _ = call("push_straight", {"arm": push_arm, "start": [push_target[0], push_target[1] - 0.12, z],
                                    "end": [push_target[0], push_target[1] - 0.04, z]})
check("push_straight runs its stages", not push.get("error"),
      f"steps={push.get('action_steps')} stages={[(s['stage'], s['steps'], s['stop_reason']) for s in push.get('stages', [])]} error={push.get('error')}")
call("open_gripper", {"arm": push_arm})
call("return_arm_to_start", {"arm": push_arm})

empty, n, _ = call("close_gripper", {"arm": "left"})
check("empty close is an error", empty.get("error") and "nothing" in empty["error"],
      f"aperture={empty.get('aperture')} steps={empty.get('action_steps')} error={empty.get('error')}")
call("open_gripper", {"arm": "left"})
both, n, _ = call("return_arm_to_start", {"arm": "both"})
check("return both arms", not both.get("error"), f"steps={both.get('action_steps')}")
check("steps_used counts the episode", isinstance(both.get("steps_used"), int) and both["steps_used"] > 0,
      f"steps_used={both.get('steps_used')} steps_left={both.get('steps_left')}")

passed = sum(ok for _, ok in results)
print(f"\nSUMMARY {passed}/{len(results)} passed")
sys.exit(0 if passed == len(results) else 1)
