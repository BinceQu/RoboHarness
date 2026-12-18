# ShadowHand workspace

Read `README.md`, `robot_config/body.json`, `robot_config/control.md`, then
`skills/baseline.md`. `workspace.json` lists this body's installed tools.

- Observe current RGB-D and measured joints before scene-directed motion. A JSON
  path is not an image: open the saved PNG with your image reader.
- Units: metres, radians, world coordinates `[x, y, z]`. Image coordinates are
  ORIGINAL integer pixels `(u=col, v=row)`.
- Use `.venv/bin/python` (or the active episode Python). You may read/edit tools
  or write control scripts in `scripts/`. Commands go through
  `robot_config.robot_sdk.RobotClient`; no task-solving service exists.
- Do not inspect evaluator internals, simulator source, object ground truth,
  rewards, or resets. Stay within this workspace for solving.
- Shadow Hand hardware facts: 20 actuators per hand (2 wrist `WRJ2/1`, 5 thumb
  `THJ5..1`, 4-DoF coupled `FF/MF/RF` where `J0` drives PIP+DIP via one tendon,
  and 5-DoF `LF` with `LFJ5`). Tasks with a moving wrist add 6 world-aligned
  base actuators (`*A_bx..brz`, 26 DoF single / 52 DoF bimanual).
- Compute FK/IK/Jacobians locally on `robot_config/robot_only.xml` using
  `mujoco` in your own `scripts/ctrl.py`; verify contacts visually after motion.
