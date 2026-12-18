# Tools (`ShadowHand`)

Minimal pure-I/O CLI tools (`--schema` works offline without a live evaluator).
No task-specific planners or high-level skills are preinstalled; write custom
kinematics, perception, and closed-loop control directly in `scripts/`.

| Tool | Purpose | Advances Physics? |
| --- | --- | --- |
| `capture_cameras.py` | Capture RGB-D frames and camera calibration (`K`, `T_wc`) | No |
| `read_proprioception.py` | Read measured joints, actuator `ctrl`, fingertip/palm sites, step budget | No |
| `measure_points.py` | Back-project `(u, v)` depth pixels to 3D world coordinates | No |
| `zoom_image.py` | Crop and upscale a pixel ROI for close-up inspection | No |
| `joint_command.py` | Send 1-step target position command via `RobotClient` | Yes |
| `execute_trajectory.py` | Send batched target position trajectory via `RobotClient` | Yes |
