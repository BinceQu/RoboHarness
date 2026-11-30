# ARX_X5_V2: changes from ARX_X5 and how each was verified

Source of the issues: the 2026-10-31 audit of all 69 RoboHarness V2 + Codex + GPT-6-Astra
RoboDojo trajectories (10-14 general_pickup, 10-15 five tasks), see
the 2026-10-31 harness audit summary (issue numbers below).

Verification:
- `tests/live_check_v2.py` drives a live stack_bowls evaluator (15/15 checks pass).
- `tests/upstream` is the official tool acceptance suite adapted to V2; it passes except
  for planner tests that time out under heavy host load (ARX_X5 behaves the same).
- Astra episodes on baseline-failed layouts: results are collected under
  `robodojo_evaluator/runs/arxv2-astra-*`.

| # | Audit issue | Change | Live evidence |
|---|---|---|---|
| 1 | close_gripper always spent ≥ 29-30 steps, up to 88; an empty close returned ok | Close confirmation 25 → 5 steps, default timeout 3.5 → 1.6 s. Result has measured `aperture` and `holding`; a close on nothing is an `error` ("nothing is between them"). `grasp_detected: "unknown"` removed. | Bowl rim grasp: 13 steps, aperture 0.29, holding (was 31). Empty close: 10 steps, error. |
| 1 | open_gripper spent 11-16 steps even when open; failed after opening | 0 steps when already open. A fully open reading is success even if the wrist-depth check disagrees. Confirmation 10 → 4 steps. Both tools accept `arm: "both"`. | Re-open: 0 steps. |
| 2 | adjust_*_in_head_frame x/y/z were robot-base axes (x forward, y left), unlike every observed pose | x/y/z are world axes. Results add `requested_world_m` and `moved_world_m`. `error` says how far the arm stopped and why. Within tolerance is no longer an error. Docstrings state the frame. | x=+5 cm, z=+5 cm moved (+4.2, 0.0, +4.2) cm, inside the 1.2 cm tolerance. |
| 3 | exec_plan_pose moved held bowls at 0.158 rad/step; joint-space jumps swept the scene | While the gripper is closed: ≤ 0.05 rad/step, and plans needing > 0.8 rad joint change are refused, pointing to carry_held_object. | Covered by the acceptance suite; refusal path is text-checked. |
| 3 | set_arm_to_grasp_position homed straight through objects when it had no retrace | Lifts the hand 8 cm first, homes slower when holding. Reports `lift_before_home`. New name `return_arm_to_start`. | Lifted 6.3 cm in 12 steps, then homed (28 steps total). |
| 4 | Concurrent episodes shared /tmp | Codex sandbox excludes /tmp (codex_astra_arxv2.py). TMPDIR and `scratch/` are inside the workspace; docs say so. | Config accepted by Codex 0.161 --strict-config. |
| 5 | Codex SQLite on NAS stalled 12-23 min; command channel hung | `sqlite_home`/CODEX_SQLITE_HOME on local /var/tmp. Resource guard (`arxv2_guard.py`) and staggered queue (`arxv2_queue.py`) for concurrent runs. | - |
| 6 | Remaining budget invisible | Every result carries `steps_used` / `steps_left` (official step_lim written by start.py). | steps_used 312 + steps_left 488 = 800. |
| 7 | Planner failures only gave IK counters; fingertip grasps accepted | Failures carry `next_step` advice per failure class. Grasps under 5 cm³ get a `warning`. | Stale capture → "Run capture_head_camera and click on the new image_id." |
| 8 | No pixel → 3D tool | `measure_points` (batched clicks → world points, median depth). | Three bowls measured at z ≈ 0.77, x −0.30 / 0.04 / 0.26. |
| 9 | No reach check | `check_reach` (fingers-down IK per arm and yaw, multi-seed). | Right bowl: left unreachable (16.6 cm IK error), right reachable. |
| 10 | Agents hand-wrote lift-move-lower and pushes | `carry_held_object` (lift, move at clearance, lower until contact, release) and `push_straight` (fingertip-height straight push). Three speed profiles. | Carry stacked a bowl in 72 steps. Push ran its 4 stages in 67 steps. |
| 12 | Joint limit check had no tolerance (3.1400005 rejected) | Values within 0.02 rad of a limit are clipped. | Unit-checked. |
| 13 | Tool output 14-250 KB per call | Printed result is a short summary plus `full_result` path. `--full` prints everything. | One episode's tool output: 2.65 M → 29 K characters. |
| 15 | Docs listed signatures only | tools/README.md is a contract catalogue (frame, args, steps, failure meaning). AGENTS.md, README.md and skills updated. Docstrings for `--schema`. | - |
| 16 | Success ended on an `episode_reset` error | Reported as `episode_ended` with a stop instruction, not an error. | - |
| - | RoboDojo blank frames / reset hang (found while validating) | Corrupted or shared Kit DerivedDataCache. `start.py --private-kit-cache` gives each evaluator its own Kit portable root. | 5 concurrent evaluators render. |

## Round 2: first Qwen3.8-Flash-Next episodes on ARX_X5_V2 (10-31)

Five Qwen episodes (stack_bowls, stack_blocks, layout 0) via Claude Code on the A/C
endpoints. Each new feature was used as intended (measure_points, check_reach, compact
output, holding/aperture). New problems found and fixed:

| Problem in the Qwen runs | Change | Live evidence |
|---|---|---|
| All 5 agents passed the target object's center to carry_held_object as the hand target; a rim-grasped bowl (~6 cm off-center) landed rim-on-rim | `held_x, held_y` = held object's center measured before the pick; `x, y` is then where that center goes and the tool adds the grasp offset | offset (-5.6, -1.7) cm applied |
| Carry refused when the arm could not lift to the travel clearance far from its shoulder; agent probed heights by hand | Highest reachable clearance >= 2 cm is used and reported (`clearance_used_m`) | unit-tested |
| "Lower until contact" pressed 7-10 cm into the bowl below and tipped both bowls; light objects slide/tip instead of blocking the arm, so lag-based contact detection cannot stop it (smoke12/13) | After a close_gripper grasp the tool remembers the grasp height and releases with the held object's bottom 1 cm above the highest point under its footprint at the goal (`placement`), read from the newest head capture that sees the goal with no hand over it. Matches the 14 successful bowl placements in earlier runs (released 3-8.6 cm above grasp height). Without a recorded grasp: 1.5 cm descent segments, stop on first lag. | smoke14: released at grasp + 6 cm, bowl nested (target center +0.9 cm, not tipped) |
| Agents wrote PIL crop/zoom scripts | `zoom_image`: attached, gridded crop; labels are clicks on the original image_id | grid readable; used to verify the stacks above |
| live_check passed a carry that tipped the bowls (only checked "no error") | Checks the outcome: middle spot empty, target center one nesting step higher | fails on tipped (+7.4 cm), passes nested (+0.9 cm) |

## Round 3: context per tool call (from the same Qwen episodes)

Qwen episodes ran 100-146 turns and grew to 90-133 K context tokens with 48-78 attached
images each. Measured with `tests/live_context_check.py` (emulates the Claude Code hooks):

| Waste | Change | Live (smoke15) |
|---|---|---|
| No-motion tools (measure_points, check_reach, planners, skills) attached a new, identical head image; ~25% of all images. Their `image_id` was replaced by that new capture, not the image the clicks referred to | No new camera image for these tools (planner renders and zooms still attach). The printed `image_id` is the input image | measure_points / check_reach: 0 images (were 1) |
| Gripper calls attached 3 images (grasp-volume three views, wrist overlay, head) | open_gripper: current wrist + head; close_gripper: wrist overlay + head | close 2 images (was 3) |
| ~250 chars of boilerplate per image plus ~330 per call | `[image <relative path>] current head camera img_N (clicks 0..1000)`; trailer `latest_head_image_id=..; active_skill=..` | capture 684 chars total |
| measure_points printed all pairwise distances (36 for 9 points); check_reach 6 fields per arm | Pairwise only for <= 4 points, no depth_m; check_reach per arm `reachable` + `yaw_deg` (or `ik_error_m`) | -29% / -44% printed chars on a real episode |
| Agent grepped the source for the hand position | Motion tools print `hands_m` (both hands, world) | - |
| Planner said "out of reach" when the arm's own path hit observed geometry (path envelope) | Separate next_step: move the arms clear and re-plan | - |
