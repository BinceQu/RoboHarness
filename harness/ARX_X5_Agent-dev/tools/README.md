# Tool catalogue (ARX_X5_V2)

Run `.venv/bin/python tools/NAME.py 'JSON'` from the workspace root. `session_id` is
inserted for you. `--schema` prints a tool's contract; `--full` prints its complete result.

## Conventions shared by every tool

- **World frame**: every pose, point and `x/y/z` argument uses the same axes:
  +x = right side of the head image, +y = forward (away from the robot), +z = up (meters).
  The table top is at z = 0.765. The left arm's shoulder is at (-0.30, -0.45), the right
  one's at (0.30, -0.45).
- **Clicks**: normalized 0..1000 image coordinates (top-left 0,0) on a returned `image_id`.
- **Printed result**: a short JSON. It carries measured outcomes, `error` (set only when the
  call did not do what was asked, explaining what happened), `steps_used` / `steps_left`
  (this episode's evaluator actions and remaining official budget), image ids/paths, and
  `full_result` (a file path string, not a nested result dictionary; read and parse
  that JSON file only when you need more detail).
- **Hand pose**: `eef_pose`/hand positions are a point 0.12 m above the grasp center
  (between the finger pads) when the fingers point down.
- **Hand axes**: poses use quaternion order `[w, x, y, z]`. The fingers extend along
  hand-local +X; the jaw-closing axis is local Y, not local Z. `hand_axes_world`
  reports these physical directions in the world frame, not camera axes:
  fingers `[0, 1, 0]` point forward, `[0, 0, -1]` point down. The start pose has
  horizontal fingers; a translation keeps that orientation. The 0.12 m vertical
  offset above applies only after the fingers point down. Plans report the target
  as `planned_eef_pose` / `planned_hand_axes_world`; `exec_plan_pose` reports the
  actual final `observed_eef_pose` / `hand_axes_world`, including after a blocked move.
- **Step costs**: listed per tool. Reading, measuring and planning cost 0 steps; only
  motion consumes the budget.
- **Macro stage feedback**: `stages` includes `controller_stop_reason` and, when
  measured, `converged` and `orientation_error_deg`. These preserve the controller's
  outcome even when `stop_reason` accepts a near-enough hand position.
  `position_reached_only` means a late IK stop left the position close, without
  confirming the full pose; it does not mean no motion occurred. A small
  `position_error_m` alone does not confirm the requested orientation was reached.
- **Episode end**: when the evaluator ends the episode (task done or budget out) a running
  tool returns `episode_ended: true`. Stop calling robot tools then.
- **Scratch files**: write helper scripts and outputs under `scratch/` in this workspace,
  never in `/tmp` (other episodes run concurrently).
- **Plan execution**: a successful plan has moved nothing. Execute its `plan_id` with
  `tools/exec_plan_pose.py` and inspect the actual result before closing or moving again.
  Scratch scripts must check both command exit status and the result's `error` before
  proceeding to dependent actions. Keep stderr visible; stop on a missing command or
  failed result instead of continuing a sequence of motions.

## See

| Tool | What it does | Steps |
|---|---|---|
| `capture_head_camera`, `capture_left_wrist_camera`, `capture_right_wrist_camera` | Freeze RGB-D of one camera; returns `image_id`, `rgb_path`, `depth_path`. Wrist captures show the space between the fingers (plain image, no overlay). | 0 |
| `read_proprioception` | Current body views and measured left/right `observed_eef_pose` (world xyz in meters, quaternion wxyz), `hand_axes_world` (fingers = local +X, jaw = local Y), and `aperture` (0 closed, 1 open). Use these measured directions when planning; the body views do not show object contact. | 0 |
| `measure_points` | World 3D points for clicks: `{"image_id", "points": [[u,v],...]}` → `points[i].world_m`, `depth_m`, pairwise distances. Use for object tops, place targets, heights. | 0 |
| `zoom_image` | Enlarged crop: `{"image_id", "box": [u0, v0, u1, v1]}` (0..1000). Grid labels are clicks on that same `image_id`, usable directly in `measure_points` / planners. The zoom is attached. | 0 |
| `top_down_map` | Top-down (orthographic) view of a head capture: `{"image_id", "x_range": [xmin, xmax], "y_range": [ymin, ymax]}` (world m; default the table in front), `resolution_m` (0.003). Attaches the top-surface colours and a height map (z legend), +y (away) up, +x right, grid labelled in world metres every 5 cm; dark grey = not seen. `points_world: [[x, y], ...]` → `points[i].top_z`, `lowest_z_2cm`, `highest_z_2cm` (a slot/well: lowest well below the rim; an object/boss: top_z above its surroundings). Use to see slot and compartment shapes before placing. | 0 |
| `read_depth` | Depth (m) at one click. Prefer `measure_points`. | 0 |
| `check_reach` | Which arm can put its fingers-down hand at given world points (`points_world`) or clicks (`image_id`+`points`), optionally `height_above_m` higher; where none reaches, `fingers_horizontal` says whether fingers pointing forward/sideways at the point reach (high or far targets) and how to turn there. Returns per arm `reachable`, `yaw_deg`, `tilt_deg` (present when only a hand tilted that far from vertical reaches; to grasp there pass `max_tilt_deg` >= it to the planner), and `recommended_arm`. While holding something, add `keep_hand_orientation: true`: checks each hand at its current orientation, which is what `carry_held_object` uses. With `arm` + `held_point` (where a point of the held object is now) + optional `turn` (an adjust_* rotation such as {"pitch": -70}): where the hand must be for that point to reach each target after the turn, and whether that pose and `height_above_m` above it are reachable - check before rotating or carrying a held object. | 0 |
| `track_object_distance` | Track a clicked surface point across frames. | 0 |
| `measure_shoulder_distance` | Distance from each shoulder to a clicked point. `check_reach` answers the actual question. | 0 |

`check_reach` checks endpoint IK, not the travel path or collisions. Its `held_point`
mode assumes the measured point rigidly follows the hand; `reachable: true` does
not verify grasp retention, object orientation or insertion. Hand axes are not
object axes. Remeasure the object's ends after motion or re-grasp before deciding
its tilt or reusing an offset; write a task-specific scratch measurement when needed.

## Grasp

| Tool | What it does | Steps |
|---|---|---|
| `plan_grasp_point_filter_rgbd_lite` | Plan a near-vertical grasp at a click on the object body (`image_id`, `u`, `v`). Returns `plan_id`, `recommended_arm`, `hit_world` (clicked surface point), `grasp_vol_cm3` (object volume inside the closed fingers; deep grasps hold, fingertip-only ones slip), and render images to inspect. `plan_arm` picks the arm (`any` default); `max_tilt_deg` (default 5, up to 30) allows a tilted grasp when no near-vertical one reaches. Takes 30-150 s; the planned arm's gripper must be open. | 0 |
| `exec_plan_pose` | Execute a plan: `{"plan_id"}`. Max 50 steps per call. While the gripper is closed it moves slowly and refuses plans that swing joints by > 0.8 rad (use `carry_held_object`). | 10-50 |
| `grasp_moving_object` | Grasp something riding a moving surface (conveyor): a click on its top (`image_id`, `u`, `v`, `arm`) or a `plan_id`, plus `velocity_m_per_step` or `velocity_from` (the same feature clicked on an earlier capture). From the depth around a click it picks the jaw direction (across the narrow side; a rim: across the wall), the centre and the depth (fingertips kept above the surface around). Predicts the object from the image's step count, waits above the first reachable point of its path, follows it down, closes while moving with it and lifts `lift_m` (0.10). exec_plan_pose + close_gripper arrive 20-40 steps after the image and miss moving objects. Returns `aperture`/`holding` and `grasp`. | 25-60 (+ waiting) |
| `place_into_held_container` | Put what `arm` holds into a container `container_arm` holds up: `{"arm", "container_arm", "container_x", "container_y", "container_floor_z"}` (a point on the container's inside floor). Searches a turn of the holding hand (0/45/90 deg toward the container) and a shift of the container (up to 25 cm toward the holding arm) that both arms reach, then turns, raises the object `drop_height_m` (0.15) above the floor point, moves the container, brings the object over it and opens. Check a new image afterwards. | 30-150 |
| `close_gripper` | `{"arm": "left"/"right"/"both"}`. Returns `aperture` (0 closed .. 1 open) and aperture-based `holding`, not object/contact truth. `holding_status`: `obstruction_detected` for a part-way close, `unconfirmed` for fully closed, `not_closed` otherwise. `holding=false` is not proof of an empty hand. Cloth, paper and other thin soft material can read 0 while pinched: inspect the wrist image and whether material moves with the hand before carrying or retracting. `error` means the grasp was not confirmed or the gripper did not close. | ~8-12 |
| `pick_thin_slab` | Pick ONE thin slab standing on edge among neighbours (a bread slice in a rack, a plate, a book, a tile): `{"image_id", "u", "v"}` = a click on its TOP EDGE in the newest head capture. Measures the edge from depth, turns the jaw across the slab, comes over the edge center with the fingers pre-opened to `opening` (0.40), re-measures with the wrist camera, lowers until the fingertips are `tip_depth_m` (0.045) below the top, closes, test-lifts 2 cm, lifts `lift_m` (0.06) and slides the slab out along its own plane by `exit_m` (edge length + 2 cm) toward the robot. A fully open jaw (8.8 cm) or the RGB-D planner pinches several slabs or only a rounded top edge, and the slab slips on the lift. Afterwards the slab hangs from its top edge and pivots between the pads if swung: keep moves short, or turn it flat first (see the schema). | 60-110 |
| `hand_over_slab` | Pass the slab that `pick_thin_slab` left hanging in one hand to the other hand: `{"arm": <the hand holding it>}`. Turns it about the vertical until the jaw lies along x, lays it flat toward the other arm (a flat slab may be moved fast; a hanging one swung sideways slips), brings it to the middle, measures its far edge, and the other hand pinches a 1.5 cm band along that edge with its fingers pointing forward and lying along the edge; the first hand opens and backs out. The other hand then holds the slab flat. | 90-130 |
| `insert_slab` | Put a slab held flat by its edge (as `hand_over_slab` leaves it) upright into a long narrow slot: `{"image_id", "u", "v"}` = a click INSIDE the slot opening in a head capture where no arm hides it. Measures the slot, carries and turns the slab, lowers it, opens the hand, backs out and lifts. A closed gripper or stalled lowering does not prove that the slab reached the slot bottom. Check a clear head image for upright placement and depth afterwards. | 70-110 |
| `open_gripper` | `{"arm": "left"/"right"/"both"}`, optional `aperture` 0.1..1 to open only partly. The reported aperture is not a linear finger gap: a 1.2 cm slab pinched by the fingertips reads 0.03-0.15. To get the fingers around one slab between close neighbours use `pick_thin_slab` (it pre-opens to 0.40). 0 steps if already open; >= 0.9 counts as open (0.85-0.9: ok with a warning; many task checks need >= 0.8). | 0 if open, else 10-30 |

## Move

| Tool | What it does | Steps |
|---|---|---|
| `adjust_left_eef_pose_in_head_frame`, `adjust_right_eef_pose_in_head_frame` | Relative hand move: `x/y/z` in WORLD axes (m), or `forward/upward/leftward` in head-camera axes; `roll/pitch/yaw` (deg) about the hand's own axes: roll = finger direction (fingers down: turn about vertical), pitch = jaw-closing axis (the line through both finger pads: a held object pivots between the pads and slips out unless it rests on a support), yaw = the third axis (tilts a held object WITH the jaws; for container pouring use `side_grasp_container` + `pour_held_container`); `yaw_world` (deg) turns about the vertical world axis (turns a held object in the table plane). Returns `moved_world_m`, `position_error_m`; `error` says how far it stopped and why (blocked, out of reach, step limit); a translation that arrived with small orientation drift gets a `warning` instead; `hand_axes_world` gives the finger and jaw directions after the move. `tilt_deg` + `tilt_toward` (forward/back/left/right) rotate about a fixed world axis; see the sign convention below. All angles are increments from the current pose, not absolute. While the gripper holds something, every rotation turns about the point between the finger pads (`rotated_about: pinch point`), so the held object turns in place instead of swinging around the wrist. Moves over 4 cm / 15 deg run fast, then finish precisely. | ~10-20 per 10 cm, 20-40 per 90 deg |
| `adjust_left_eef_pose_in_wrist_frame`, `adjust_right_eef_pose_in_wrist_frame` | Same, with `forward/upward/leftward` in that arm's wrist-camera axes. | same |
| `carry_held_object` | Move what the gripper holds to world `x, y`. Pass `held_x, held_y` = the held reference point's CURRENT world XY (a rim grasp is ~6 cm off-center). Remeasure after horizontal motion, rotation or slip; a pre-pick measurement is reusable only while that point's XY is unchanged. The tool subtracts it from the current hand position, not a historical pose. Then `x, y` is where that point goes. Without them `x, y` is the hand target. Lift `clearance_m` (0.10), move at height, lower to hand `z` or an estimated placement height: normally the object's bottom 1 cm above the highest support surface, not verified contact (container and contact-fallback details in schema). This is not a precision insertion or peg-threading tool: use `release: false` and inspect fresh feature alignment and orientation before further descent or release. Optional `release: true` opens then lifts 6 cm; it does not verify seating. Commands normally preserve hand orientation, but the object can pivot or slip; a reachability fallback can turn the wrist and reports `wrist_yaw_change_deg` as OUTPUT ONLY, not an input. Reports each stage. | ~1 per 1.2 cm of path |
| `side_grasp_container` | Grip an upright cup/bottle ACROSS ITS BODY with horizontal fingers (the grasp `pour_held_container` needs): `arm`, `center_world` = the body's axis point at the grasp height (table + 3.5 cm or higher; e.g. the ring centre from `top_down_map`), `radius_m` (0.01-0.04) at that height, fresh head `image_id`, optional `approach_xy` (default [0, 1]: from the robot side). `mode: "plan"` (default) checks IK only; `"execute"` approaches open, closes, lifts `lift_m` (0.07). Look that the object rose. | plan 0; execute ~60 |
| `pour_held_container` | Pour from a side-gripped container into an opening by turning only the wrist (roll about the fingers) while the arm keeps the pouring lip fixed just inside the near edge of the opening, slowly through the spill angles. Measure with the container held upright: `mouth_world` (centre of its top opening), optional `bottom_world`, `mouth_radius_m` (for a wide bottle body also `body_radius_m` and `body_height_m`); target `target_xy` (opening centre), `target_rim_z` (rim top), `target_radius_m` (inner radius). `mode: "plan"` (default) checks IK for every step; `"execute"` lifts, moves over, rolls (default 125 deg), holds `wait_steps`, lifts above the highest pour pose and rolls back upright above the target. Not collision checked; the pour is not verified. | plan 0; execute ~130-180 |
| `push_straight` | Fingers-down straight push from world `start` to `end`, whose z is the fingertip height (about half the object height, kept 5 mm above the table; objects thinner than ~2 cm slide under the fingertip wedge and lift: grasp and slide those instead): fast approach from above (as high as reachable), lower, push, lift. It closes the gripper itself and refuses a start point that sits on an object. | approach ~10-25, push ~1 per 1.2 cm |
| `press_down` | Press a lever, tab or button DOWN: `{"image_id", "u", "v"}` = a click on the TOP of the part in a head capture; `depth_m` (0.06) how far. The closed fingertips come over it, tilted `tilt_deg` (22) toward the far side so the thick finger roots stay clear of the face the part sticks out of, then go down in 1 cm steps until the hand stalls or the depth is reached. `pressed_m` is estimated fingertip depth relative to the clicked top, not measured part travel; inspect the part before and after. The hand stays down (lift it with adjust_* afterwards). | 30-60 |
| `return_arm_to_start` | Arm(s) back to the episode's start pose (all joints 0), which tasks require at the end: `{"arm": "left"/"right"/"both", "gripper": "keep"/"open"}` (`open` also opens the gripper on the way). Lifts the hand first when it cannot retrace its own path. Release and lift clear of placed objects before calling. | 15-40 |
| `wait_steps` | Hold both arms and grippers still for `steps` (1..200) and attach the new head image. The simulation only advances while actions are sent, so two captures in a row show the same frame: use this to let a conveyor or a settling object move. `frames_every: N` adds a contact sheet of head frames every N steps (to see the order things moved). | exactly `steps` |
| `set_arm_to_grasp_position` | Same motion as `return_arm_to_start` (older name). | 15-40 |
| `plan_eef_translation_to_uvd_point`, `plan_press_point` | Plan a hand translation to / press at a clicked point; execute with `exec_plan_pose`. The hand origin, not the fingertips, goes to the point. | 0 |
| `move_point_to_point`, `move_tracked_point`, `move_to_reach_point` | Constraint-based motions of tracked points (advanced). | varies |
| `joint_command` | Exactly one 14-value absolute joint action (6 arm joints + gripper per arm, radians / 0..1). No IK, no collision checks. | 1 |

`tilt_deg` is an incremental rotation about the fixed world axis
`cross(normalized [dx, dy, 0], world +z)`, not an absolute finger direction.
A positive tilt takes DOWNWARD fingers toward `tilt_toward`. If the fingers
already point forward (world +y), +90 degrees toward forward points them UP;
-90 degrees points them DOWN. Check the current `hand_axes_world` before
choosing the sign. This convention is the same in the head and wrist tools.

## Skills

`activate_skill` / `deactivate_skill` load task instructions from `skills/` (0 steps).

Mobile-base tools (`adjust_chassis`, `adjust_pitch`, `adjust_height`, `spin_to_facing_point`,
`move_chassis_to_floor_point`, `reset_body`) exist for API compatibility and always return
`unsupported`: this robot has two fixed arms.

## Typical pick and place

```bash
.venv/bin/python tools/capture_head_camera.py '{}'
.venv/bin/python tools/measure_points.py '{"image_id": "img_000001", "points": [[540, 520], [680, 430]]}'
.venv/bin/python tools/plan_grasp_point_filter_rgbd_lite.py '{"image_id": "img_000001", "u": 520, "v": 515}'
.venv/bin/python tools/exec_plan_pose.py '{"plan_id": "plan_000001"}'
.venv/bin/python tools/close_gripper.py '{"arm": "left"}'          # check holding / error
.venv/bin/python tools/carry_held_object.py '{"arm": "left", "held_x": 0.04, "held_y": -0.11, "x": 0.25, "y": -0.04, "release": true}'
.venv/bin/python tools/return_arm_to_start.py '{"arm": "left"}'
```
# Harness V2 additions

The isolated campaign keeps every official ARX X5 V2 tool and adds three public
tools. They use the same workspace runtime and the same evaluator action boundary.

| `measure_planar_pose` | Read-only orthographic RGB/depth map plus world XY surface-height queries. It does not identify objects, infer contact, or certify a score. |
| `push_supported` | A bounded 5--80 mm table-height fingertip push followed by a small retreat. The receipt always marks object motion unverified. Use it for thick blocks after measuring a fresh scene. |
| `press_cycle` | Existing `press_down` followed by a hand-clear move. Button travel remains unverified and requires a fresh image. |
