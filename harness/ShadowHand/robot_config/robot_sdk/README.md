# `robot_sdk` (ShadowHand)

Minimal zero-oracle interface to the episode evaluator:

- `RobotClient`: AF_UNIX JSON-RPC client (`get_task_instruction`, `get_robot_spec`,
  `get_obs`, `step`, `step_sequence`, `execute_trajectory`, `finish`).
- `pixel_to_world(cam_obs, u, v)` / `world_to_pixel(cam_obs, pw)` /
  `depth_to_world_grid(cam_obs)`: pure OpenCV pinhole depth projection.

No high-level skills, grasp planners, or scene ground-truth APIs are provided.
