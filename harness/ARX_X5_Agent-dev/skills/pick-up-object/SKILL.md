---
name: pick-up-object
description: Pick a visible object with a fixed X5 arm using RGB-D planning and visual verification.
---

Before grasping, record the object's center with `measure_points` (`carry_held_object`
needs it as `held_x, held_y`). Inspect the newest head RGB and choose a graspable part of the actual object body
(a rim or edge for bowls and cups, the middle of a block). Use normalized 0..1000
coordinates with this image_id. Avoid support surfaces, empty handles and imagined points.
If unsure which arm reaches it, run `check_reach` on the click; the planner also returns
`recommended_arm`.

With the gripper open, run `plan_grasp_point_filter_rgbd_lite`, inspect its render and
`grasp_vol_cm3` (more volume inside the fingers = deeper, steadier grasp), then
`exec_plan_pose`. Then `close_gripper`:
- `error` (fingers closed on nothing): the grasp missed. Do not lift; capture again and
  re-plan on the object's current position.
- `holding: true`: lift a few cm (`adjust_*_eef_pose_in_head_frame` with `z`, or
  `carry_held_object`) and check in the new image that the object rose with the hand.

If planning fails, look again at whether the click is on the object (not the table or
the object's inside floor) before changing arms. Deactivate this skill once the object is
held in a useful pose or the attempt is abandoned.
