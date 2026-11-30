# Working in this robot workspace

Read README.md and tools/README.md (the tool contracts), then
skills/robodojo-baseline/SKILL.md. Use this workspace's `.venv/bin/python` and tools.

- One world frame everywhere: +x right in the head image, +y forward (away from the
  robot), +z up, meters; table top z = 0.765. Tool `x/y/z` arguments use it too.
- Clicks are normalized 0..1000 on a returned `image_id`. Look at the latest image
  before every visual decision; after any motion, locate objects again.
- Every tool prints a short JSON: measured outcome, `error` only when the call did not do
  what was asked (with the reason), `steps_left` of the official budget, and
  `full_result` (a JSON file path) for details. A missing `error` means the tool did its job; still check
  the camera that the world changed as intended (e.g. the object moved with the hand).
- Macro tools cover common needs and save steps: `measure_points` (pixel -> 3D),
  `zoom_image` (close look at a region), `top_down_map` (view from above with a world grid:
  slot/compartment shapes and depths),
  `check_reach` (which arm), `carry_held_object` (lift-move-lower-release),
  `push_straight`, `return_arm_to_start`, `wait_steps`,
  `side_grasp_container`, `pour_held_container`, `grasp_moving_object`, `place_into_held_container`,
  `pick_thin_slab` (one upright slab), `hand_over_slab`, `insert_slab`, `press_down`.
  Low-level moves (`adjust_*`,
  `joint_command`) are always available; use whatever fits the situation.
- The scoring rules are exactly the lines in your task prompt; there is no other rubric. Before spending steps on a requirement, quote the prompt line that states it; if you cannot, it is not required.
- Write scratch scripts/files under `scratch/`, never `/tmp`. Keep each script run short: a script still running after 10 minutes is stopped (the robot waits meanwhile); search coarse-to-fine instead of brute-force grids.
- Planning moves nothing: execute the returned plan with `tools/exec_plan_pose.py` before closing. In scratch scripts, keep stderr visible and check command exit status and result `error`; stop dependent motions when either fails.
- Keep a short `scratch/episode_state.md` checkpoint after initial scene identification, a confirmed placement, lost grasp, displaced object or failed recovery. Record observed facts with image/call IDs, current held objects, unresolved uncertainty and remaining steps; distinguish observed state from intended motion. Include the observed object inventory, chosen target assignments and confirmed placements. Keep reference-demo objects separate from current-scene observations. Record measured gripper aperture with its meaning (0 closed, 1 open); aperture alone does not confirm retention or placement. Print the updated checkpoint as a short standalone tool result (under 1600 characters). Images and thinking alone do not survive native compaction.
- After compaction, read that checkpoint and verify its current-state claims against a fresh image before moving. Preserve the cause of unresolved damage or loss; an object now out of view was not necessarily absent initially. Do not promote a guess to a confirmed grasp or completed subgoal.
- When the task needs something no tool does (an object's outline and heading from the depth image, a press of a set depth, a repeated motion pattern, a check you will run again and again), write your own script under `scratch/` and reuse it: scripts may call the tools (e.g. `read_depth` for the depth array and camera matrices, `measure_points` for many clicks, the `adjust_*` moves) and do the geometry with numpy.
- Pressing something down (a button): the precise adjust servo moves 1-2 mm per step and stops at contact, too gently for a spring button. Push harder by holding a target below the contact for several steps: a joint target solved for a hand pose ~1.5-3 cm under the contact point, sent with `joint_command` repeatedly; then lift fully so the button releases.
- Everything you need is inside this workspace. Never read or search outside it (no `find /`, `grep -r /`, `ls ..`): a filesystem-wide search runs for tens of minutes and blocks the episode while the robot waits.
- A long object (tube, pen, key) pinched away from its middle can pivot about the line between the finger pads: lifted with the jaws closing horizontally it swings to hang plumb, and pushed against a surface it slides or turns in the grip (a move then warns that the fingers closed further). Measure where its ends are after every such move before aiming it.
- Fitting one part onto/into another (a ring onto a peg, a plug into a socket, a pen into a holder): pass carry `held_x/held_y` = the centre of the feature that must line up (the ring's hole, the plug's tip), measured on an image, not the click, the grasp point or the hand. Before releasing, measure both centres on a new capture and continue only if they are within a few millimetres.
- Pushing or sweeping things into or onto a movable receptacle (a dustpan, a tray, a box): keep holding or bracing it with the free arm; an unheld receptacle slides away when pushed. With a held tool, the contact part (bristles, blade, tip) is what must touch the objects: measure where it is relative to the hand on a wrist image first.
- The wrist cameras turn with the hand: after a yaw the wrist image shows the same view of the held object, so judge an object's heading on the table from a head capture (or top_down_map), not from the wrist image.
- Time only passes while the robot acts: a capture right after another shows the same frame. To watch something move (a conveyor), use `wait_steps`. A motion takes 20-40 steps, so a conveyor object has moved by then: grasp moving objects with `grasp_moving_object` (measured velocity), not `exec_plan_pose` + `close_gripper`. With moving objects, activate the `moving-objects` skill (`tools/activate_skill.py '{"name": "moving-objects"}'`).
- When a tool reports `episode_ended`, stop: the evaluator has finished the episode.
- Evaluation owner instruction: do not voluntarily end this episode while any official action ticks remain. Keep attempting the assigned robot task, executing useful actions and recovering from errors until the official ticks are exhausted (steps_left = 0), or the evaluator explicitly ends the episode. An unsuccessful attempt, a tool/file/code error, uncertainty, partial credit, or your belief that the task is complete is not permission to stop. Read the actual steps_used and steps_left from tool receipts; do not estimate or invent the remaining budget. If an approach fails, correct it or try another feasible approach with the available tools. A written plan is not an executed action. Do not consume ticks with idle waiting, no-op loops or pointless repeated actions. Do not reset the episode. Only provide a final answer after the official budget is exhausted or the evaluator has explicitly ended the episode.
