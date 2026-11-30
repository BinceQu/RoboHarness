# Tools

Each named file is a Bash CLI with JSON arguments and `--schema`. The methods
are goto, arc, push_arc, rim_pick, gripper, home, wait, drive, find, measure,
to_world, to_pixel, task, state, image, depth, look, camera and things.
The simulator determines completion (official success or official horizon).
The native typed results are available
in Python scratch scripts. CLI results include derived `ok` and `steps_left`.
Every result has a complete `full_feedback_file`; large arrays have `array_file`
paths and can be loaded with `numpy.load`. Output previews never discard the
underlying measurements. `python tools/feedback.py` reads the latest saved
feedback. `OPERATING.md` explains how to branch on these results.

| Need | Exact Python API | Result / fields |
|---|---|---|
| Pose / grasp / budget | `robot.state()` | Status: `at` = grasp point xyz, `base` = mobile base xy, `heading` = base degrees; `angles`, `holding`, `width_m`, `grasp_m`, `steps_left` |
| Move | `robot.goto(xyz=None, by=None, pitch=None, yaw=None, roll=None, grip=None, speed=None, dry_run=False)` (all after xyz keyword-only) | Move: `ok`, `blocked`, `reached`, `at`, `err_mm`, `steps`, `steps_left`, `notes` |
| Rim grasp | `robot.rim_pick(target, pitch=45, inset=.012, under=.015, lift=.10, outer=False, dry_run=False)` (keywords after target) | RimPick: `holding`, `width_m`, `angles`, `pinch`, `notes` |
| Gripper | `robot.gripper('open' / 'close' / 'light' / 0..1)` | Grip: `holding` may be None while moving; `width_m`, `notes` |
| Base | `robot.drive(forward=0, left=0, turn=0, to=None, heading=None, about=None, dry_run=False)` (keywords after turn) | Drive: `reached`, `blocked`, `at` = mobile base xy, `heading`, `steps_left` |
| Observe | `robot.look('all', tile=True)`; `robot.image('left')`; `robot.depth('left')` | Attached IMAGE files; RGB uint8 / depth float32 numpy arrays |
| Camera model | `robot.camera('left')` | CameraInfo: `focal_px`, `fy_px`, `center_px`, `k`, `position`, `rotation`; there is no `.fov` |
| Pixel to point | `robot.to_world('left', (x, y), z=None, pair=None)` (keywords after xy) | Spot, inspect validity before using `.xyz` |
| Point to pixel | `robot.to_pixel((x,y,z), 'left')` | Pixel or None |
| Many raw depth pixels | `from tools.pointcloud import capture`; `capture(robot, 'wrist', stride=4)` | `xy`, `xyz` numpy arrays, source camera/depth feedback, fixed observation step; includes robot pixels |
| Segment / measure | `robot.find('left', text='...')`; `robot.measure(target, cams='auto')` | Masks / measured Things; inspect fields and uncertainty |
| Hinge motion | `robot.arc(center, angle, axis='z', ...)`; `robot.push_arc(center, angle, axis='z', ...)` | Move / Push; `Push.turned` is hand travel, not object angle |

Use `python tools/NAME.py --schema` for every optional parameter and its native
documentation. `robot.task` and `robot.things` are Python properties; `state()`
and `camera(cam)` are methods. Catch errors from `hexashell.robot.proxy`
(`NotExecuted`, `Blocked`, `Dropped`, `RobotError`) and `NotFound` from
`hexashell.robot.results`; argument errors retain ValueError/TypeError. An
ordinary `Move(blocked=True)` is a returned value, so inspect it explicitly.
`Drive` has `reached` and `blocked`, not `.ok`; printing a missing field after
a motion can raise even though the motion has already completed. Read feedback
and resume after that action instead of rerunning the entire script.

For navigation, read `robot.state().base` (x, y) and `.heading` (degrees).
`Status.at` is the grasp point (x, y, z), so its first two coordinates differ
from the mobile base even when the arm stays still relative to the base.
`Drive.at` is the base (x, y); `Move.at` is the grasp point (x, y, z).
Feedback `pose_fields` labels these existing fields, including on errors.

`goto` / `arc` use `grip` as an opening: 0 / `'close'` closes, 1 / `'open'`
opens, and omitting it / `None` retains the current goal. For a carry after
closing, leave `grip` omitted; `grip=1` would open the fingers during the move.

```python
from tools.runtime import connect
with connect() as robot:
    print(robot.state())
    robot.look("all", tile=True)
    # Choose actions after viewing the pictures, then run another script.
```

For a cloud or pixel mask, use `python tools/pointcloud.py
'{"cam":"wrist","stride":4}'`, then `numpy.load(result['array_file'])`, or
import `capture` inside your own scratch script. It reads one camera model and
one depth image, checks the same control step, and unprojects the pixels in one
numpy operation. A Python loop calling `robot.to_world` tens of thousands of
times produces a separate feedback record for each call and can take many
minutes on network storage. Use `to_world` for a few individually checked spots.
The batch cloud contains raw optical depth, including robot pixels; it does not
apply `to_world`'s local median or surface warnings and does not identify objects.
Inspect RGB and filter points yourself. Reacquire after moving. For point-cloud
principal axes use `numpy.linalg.svd(P - P.mean(0), full_matrices=False)`; default
full SVD allocates an N-by-N matrix, which is unnecessary for N-by-3 points.

`runtime.py` keeps the planner's hold target/integral and gripper goal, host
state and visual object memory across separate CLI processes. `mirror.py`
uses a robot-only model for FK/IK. It never steps physics. Motion algorithms
are in `hexashell/benches/arm.py`, `armserver.py`, `robocasa/control.py` and
`host.py`. The file called `armserver.py` is reused as a **local library**;
no motion macro is accepted by the evaluator socket. Perception is in
`hexashell/vision/`. These files are readable and editable like any script.

In the default `joint_actuator` profile, `joint_controller.py` and the vendored
`hexashell_control/` implement the official OSC, base, torso and gripper
controllers locally. `mirror.step` prepares proprioception, computes each
substep's 13 actuator values and sends a named, range-checked 2 ms command.
The `native12` profile is an explicit reference mode for debugging only.

Motion tools can stop short, be refused, or drop what they held. Read the
returned evidence and view images. `dry_run` does not consume steps. The
private evaluator saves exact per-action commands and code snapshots; the
workspace saves calls, results and displayed images in `tool_call_history/`.
