# Operate this robot

This is an independent RoboHarness workspace for HexaShell on RoboCasa.
Read `tools/README.md` and `robot_config/README.md` before moving. Read a
tool's Python file and run `--schema` before first use. All tool algorithms
are ordinary editable files here; changes apply to the next invocation.
Read `tools/OPERATING.md` for result checks and recovery. Motion feedback includes
actual budget, gripper evidence and a path to the complete typed result. Branch
on blocked/short motions and unstable holds before dependent actions.

Use the Python interpreter given in the task prompt. Run tools with Bash:
`python tools/drive.py '{"forward": 0.2}'`. For a task-specific scratch
script, import `from tools.runtime import connect` and use
`with connect() as robot:`. The 19 HexaShell methods are documented in
`hexashell/benches/robocasa/proxy.py`. They run locally and send individual
13 named joint actuator commands at each 2 ms physics substep to the backend.
The 12D Cartesian planning command exists only inside this workspace. Never
run tools concurrently. The default profile is `robocasa_joint_actuator`.

Coordinates are the fixed start frame: origin on the floor at the initial
base, x forward, y left, z up. Distances are metres, angles degrees. Pixels
are (x, y) = (column, row). Cameras: left, right, wrist, 512×512 RGB and depth.
Use `look` and read every returned `IMAGE:` file with the image-reading tool.
An unviewed path is not an observation. Sensing and thinking do not advance
physics; each group of 25 joint actuator substeps consumes one 0.05 s official
control step. The controller recomputes at every substep, as in upstream.

Planning/IK/geometry, grasp heuristics, SAM3 and RGB-D measurement are in
`tools/` and `hexashell/`. `robot_config/model.xml` contains only the robot's
kinematics and inertias. No kitchen state, objects, contacts, rewards or success oracle
are available. Inspect cameras and measured motion. Keep working from the
current state and try a different feasible move when an approach fails.
The simulator determines completion and may terminate during a motion.
Do not reset the episode.

An error can follow executed motion. Never replay an uncertain action. A
`.runtime/pending.json` fence requires operator inspection. Do not inspect
evaluator files, alter the binding, or manage simulator processes.
