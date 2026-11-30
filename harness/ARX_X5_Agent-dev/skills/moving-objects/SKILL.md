---
name: moving-objects
description: Grasp objects that ride a moving surface (a conveyor), and combine two hands when one holds a container.
---

Time only passes while the robot acts. A motion of N steps carries everything on a moving
surface N x its speed, so a grasp planned on an image and executed with `exec_plan_pose` +
`close_gripper` arrives where the object was. For anything still moving, use
`grasp_moving_object`.

- Measure the motion before relying on it: click a sharp feature (a corner, an edge, a
  small object) on a head capture, `wait_steps` 10 or more, capture again, click the same
  feature, and pass the earlier click as `velocity_from` (or compute
  `velocity_m_per_step` yourself with `measure_points`). Re-measure if a result disagrees.
- Click the object's top (a container: its rim) on a head capture. The tool reads the depth
  around the click and chooses the jaw direction, the centre and how deep to grasp; check
  `grasp` in the result. If it reports the arm cannot reach the object along its path, use
  the other arm or a part of the object nearer the robot; nothing moved.
- An old capture stays usable: the tool predicts from the steps since that image. Open the
  gripper first.
- Aperture 0 after the lift means empty or slipped: capture, look where the object is now
  (a touch can tip it over or stand it up) and click again.
- An object you hold no longer rides the surface. Do not open a gripper that holds
  something you still need; a container the task wants lifted stays held to the end.
- To put a held object into a container the other hand holds: get a point on the
  container's inside floor from `top_down_map` (lowest region inside the rim; its
  `points_world` give heights) and call `place_into_held_container`, with `drop_height_m`
  enough for the held object to clear the walls. Then verify in a new capture.
- When a task asks for a height (lifted more than N cm), compare with where the object
  started, not with the hand.
