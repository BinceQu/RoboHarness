---
name: robodojo-baseline
description: Always-active perception and control rules for the fixed dual ARX X5 tabletop robot.
---

Use the English workspace README as the robot operating instructions. Read
the robot manual and examine its offline body view before unfamiliar joint
control. All commands run as `.venv/bin/python tools/NAME.py 'JSON'`.

For the current body posture, run
`.venv/bin/python tools/read_proprioception.py '{}'` only when you need to
inspect it, and view the returned front/side/top image (native Read if only a
path is shown). This reads public joints without motion or camera capture.
Ordinary tools update numeric joint state but do not render body views. Do
not add a render after every action. A saved body image describes its recorded
episode/sequence, not later motion. Body diagrams show no scene or held objects
and cannot be clicked or used to prove a grasp.

Inspect the actual latest image before selecting every point. Latest images
represent current state; older images, remembered coordinates and old tracks
represent past states. Re-identify the object after every movement; never
translate an old imagined object diagram into the new frame. If uncertain,
capture again. Use the returned image_id and normalized 0..1000 coordinates.
Do not confuse depth previews, body renderings or click-history overlays with
the live camera used for control. Original RGB pixels are never resized.

Use head and both wrist cameras, measure_points (clicks -> world 3D points),
check_reach, track_object_distance and the current state in perception/. Tracks have validity and observation bindings;
check them against current pixels. Read tool schemas before unfamiliar calls.
Learn parameter names from tools/README.md and each readable Python file.

Results report concrete measurements. `error` is set exactly when a call did not
do what was asked, and says what happened instead (e.g. "stopped 3.2 cm from the
target: the arm is blocked", "fingers closed fully: grasp unconfirmed").
Fully closed fingers do not prove an empty hand: thin material may remain
pinched or snagged. Check current wrist/head images before moving or retracting.
`steps_left` is the remaining official action budget: plan the rest of the task
within it. Still confirm task-level effects (object moved, stacked, inside) in the
newest camera image.

The robot has two fixed six-joint arms. Mobile-base, torso and head-pitch
tools are unsupported. Use arm planning and wrist views to manipulate objects.
Prefer plan → inspect returned visualization/result → execute → inspect new
RGB-D. A planner failure is not evidence that the object has bad depth: first
check whether the clicked pixel is actually on the intended object surface.
Do not repeat seeds/arms at an unverified point on a support surface.

Activate only the task skill needed for the current manipulation. Complete
or abandon it explicitly with deactivate_skill; do not load an unrelated
skill just to clear the previous one. You may also read any skill file using
the agent's native skill/read mechanism. Do not inject every skill up front.

Atomic joint commands are available for informed adjustments. They bypass
macro-level IK and collision checks; read the current joints and axis diagrams
first, use small deliberate changes, and observe the result. Preserve the
other arm and both gripper targets unless intentionally changing them.

Use only public camera/state evidence. Do not read evaluator score/scene
truth to choose actions. Context management and image reading stay native to
the host agent. If native image attachment fails, use Read on the saved PNG.

Write scratch scripts and files under `scratch/` in this workspace, never `/tmp`:
other episodes run at the same time and share `/tmp`.
