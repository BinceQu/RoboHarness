# Evaluation Side

Everything that runs an evaluation and scores it, independent of how the agent
sees and controls the robot (which lives under [`../harness/`](../harness/)).

| Directory | Purpose |
| --- | --- |
| [`behavior_r1pro/`](behavior_r1pro/) | Self-contained Pi + RoboHarness V2 (`R1_pro`, `statefix`) parity runner for `behavior-v2-statefix-230k-summary` (45 cases, `0.5533`) and `behavior-v2-ckpt317-xhigh-256k-301` (45 cases, `0.4808`). |
| [`fullmix317/`](fullmix317/) | Self-contained Pi + RoboDojo 42-task × 3-seed Finaltest runner and simulator bridge for `harness/ARX_X5_Agent-dev` (`0.3095`). |
| [`robocasa_hexashell/`](robocasa_hexashell/) | Self-contained Pi + HexaShell 50-task × 2-instance Target OOD 256K runner for `harness/Panda_HexaShell_port` (`46.94%`). |
| [`runner/`](runner/) | Shared BEHAVIOR robot asset preparation and workspace monitor helpers (`assets.py`, `head_video.py`, `workspace_monitor.py`). |
| [`behavior/`](behavior/) | BEHAVIOR simulator interface: RGB-D observations, robot control (`r1pro_8dof_hf250`), idle-tick gate, and official evaluator wrapper. |
| [`robodojo/`](robodojo/) | RoboDojo workspace bridge helpers. |
| [`viewer/`](viewer/) | Read-only trajectory viewers. |

External simulators are pinned as git submodules under [`../3rd_party/`](../3rd_party/) (`3rd_party/BEHAVIOR`, `3rd_party/RoboDojo`, `3rd_party/robocasa`).
