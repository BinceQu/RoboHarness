# Decide from measured results

Use the available tool directly before building wrappers. `python tools/NAME.py
--schema` gives its exact signature, defaults and documentation without opening
a session. Python calls use `from tools.runtime import connect` and
`with connect() as robot:`. Results are native typed objects: `Move.ok` and
`Status.steps_left` are properties, not dictionary keys. CLI JSON includes them.
All coordinates are the fixed start frame; see tools/README.md for the API map.
Result fields depend on the type: `Move.ok` exists; `Drive` uses
`drive.reached and not drive.blocked` and has no `.ok`. Inspect the result or
its saved feedback before using an unfamiliar field.
For base navigation use `state.base` (x, y) and `state.heading` (degrees).
`state.at` is the grasp point (x, y, z), not the base. A `Drive` result's
`at` is the base (x, y); a `Move` result's `at` is the grasp point (x, y, z).
Feedback `pose_fields` identifies each coordinate field and its units.

After each motion, ROBOT_FEEDBACK (or the CLI JSON) reports the actual used and
remaining budget, achieved pose, holding estimate, gripper width, native error
type and notes. The complete result is in `full_feedback_file`; large depth
arrays have `array_file` paths loadable with numpy. Read these files if console
output is only a preview. `python tools/feedback.py` reads the latest saved
feedback without moving. Its state and budget are saved observations, not fresh
measurements; its pending check also inspects the current local ACK fence.
An unfinished `pending.json.tmp` write also requires reconciliation, even when
empty. Its presence does not establish whether the backend executed a command.
Thinking, sensing and dry runs consume no physics.

Write task-specific scripts with branches. Check `move.ok` / `move.blocked`
before the next dependent motion. A normally returned BLOCKED result is not an
exception. Do not continue the old path unconditionally after a refusal, short
move or lost grasp. Read the new pose and a camera image, revise the plan, then
issue a new command. NotExecuted means examine why execution was refused;
an error after motion may still have consumed steps. A pending acknowledgement
is uncertain: never replay it or remove its fence.
Do not wrap a physical tool or motion script in a shell `timeout`, kill it, or
leave it running in the background. Interrupting its client can leave a command
committed at the backend but unacknowledged locally. Let the foreground tool
return; the official step budget and evaluator wall limit still apply. A pending
fence requires transport reconciliation, not another motion or a guessed retry.
An exception in your own code after a tool returns (including a print or
attribute error) does not undo that tool's motion. Read the saved feedback and
current state before continuing; rerunning the whole script repeats completed
motions. Resume after the last confirmed action.

For a carry, check `robot.state().holding`, `width_m`, `grasp_m` and the image
after closing and a short lift. A closed gripper or an initial holding=True is
not proof the object remained held. A narrowing gap or slip note needs a new
image and, when necessary, a deeper/repositioned grasp. For a rim grasp retain
the measured carry pitch/roll; use translations to place the dish rather than
turning it in the pinch. These are sensor estimates, not an object-pose oracle.
`grip` in `goto` / `arc` is the target opening: 0 or `'close'` closes,
1 or `'open'` opens, and intermediate numbers open proportionally. Omitting
`grip` (or `None`) preserves the current gripper goal. After closing, carry
with `robot.goto(by=(0, 0, .04))` and check holding; adding `grip=1` opens
the fingers during that lift. Opening is appropriate when you intend release.

Track `state.steps_left` and the actual `steps_consumed`. Choose short,
goal-directed recovery moves, avoid repeated long home/retreat cycles, and
reserve enough steps to place/release safely when the task requires it. Reuse
the latest measurement and exact API rather than repeatedly searching source.
For thousands of depth pixels, use `tools/pointcloud.py` or import its `capture`
in your scratch script; avoid a separate `to_world` call per pixel. The batch
result is raw depth, includes robot pixels, and needs your RGB/surface filtering.
Fit N-by-3 clouds with `np.linalg.svd(..., full_matrices=False)` to avoid an
unnecessary N-by-N allocation and heavy swapping. Reacquire observations after
motion rather than reusing an old camera pose or depth frame.
`Push.turned` measures the hand's travel, not the hinged object's angle: inspect
an image before claiming it closed. Read every emitted observation image.
Use observations to judge progress, adapt failed approaches, and continue working until the simulator ends the episode.
