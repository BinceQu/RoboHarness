# HexaShell in RoboHarness V2

This independent PandaOmron workspace exposes HexaShell's 19 RoboCasa
abilities as ordinary, editable Python tools used through native Bash/Read.
Read [AGENTS.md](AGENTS.md), [tools](tools/README.md) and the
[joint control contract](robot_config/README.md) before moving.

The default joint actuator profile sends one named 13-actuator command for
each 2 ms physics substep. The official OSC, nullspace, base, torso and
gripper algorithms run here, in `tools/joint_controller.py` and the vendored
`hexashell_control/`. The evaluator retains only the actual scene, physics,
robot measurements and private official checker. Sensing never steps physics.

Every episode gets a complete copy of these files and its own controller,
perception and history state. Generic numerical libraries are pinned in
`requirements.lock`; `HEXA_PYTHON=/path/to/python3.12 bash setup.sh` creates
the private environment. It uses uv when available and otherwise pip. Set
`HEXA_WHEELHOUSE` to the pinned NAS wheels for offline installation; each
environment remains a full copy. No installed HexaShell or robosuite is
imported by these tools.

```bash
.venv/bin/python tools/look.py '{"cams":"all","tile":true}'
.venv/bin/python tools/goto.py --schema
.venv/bin/python tools/state.py '{}'
```

Task-specific reasoning and scratch programs belong to the model. Upstream
task skills retain their source attribution and can be supplied equally in
paired model comparisons. The human monitor and private score are not inputs.
`UPSTREAM.json` records copied HexaShell file hashes and the pinned commit;
`hexashell_control/UPSTREAM.json` records robosuite controller provenance.
See the adjacent `hexashell_evaluator` for the private evaluator, protocol
tests and paired replay qualification. Replay agreement does not prove an
independent model rerun will have the same success rate.
