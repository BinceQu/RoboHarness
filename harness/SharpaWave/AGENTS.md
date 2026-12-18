# SharpaWave workspace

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
- Sharpa Wave hardware facts: 22 fully independent finger actuators (5-DoF thumb
  `CMC_FE, CMC_AA, MCP_FE, MCP_AA, IP`; 4-DoF `index/middle/ring`; 5-DoF `pinky`
  with `pinky_CMC`). Fixed-wrist palm-up tasks expose 22 DoF; wrist-mounted tasks
  add 6 world-aligned base actuators (`*A_bx..brz`, 28 DoF total).
- **Critical fingertip geometry**: tactile fingertip collision capsules
  (`*_fingertip_collision`) are offset `14–22 mm` from `tip_*` site markers.
  When solving contact IK on `robot_config/robot_only.xml`, target the actual
  fingertip collision geom centres (`data.geom_xpos`) rather than raw `tip_*`
  sites to avoid penetrating or missing millimeter-scale surfaces.
