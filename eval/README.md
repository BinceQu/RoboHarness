# Evaluation

Self-contained benchmark evaluators and simulator interfaces paired with [`../harness/`](../harness/).

| Directory | Purpose |
| --- | --- |
| [`behavior_r1pro/`](behavior_r1pro/) | BEHAVIOR-1K evaluator for `harness/R1_pro` (9 tasks × 5 rollouts = 45 cases). |
| [`robodojo_arx/`](robodojo_arx/) | RoboDojo evaluator and simulator bridge for `harness/ARX_X5_Agent-dev` (42 tasks × 3 seeds = 126 cases). |
| [`robocasa_hexashell/`](robocasa_hexashell/) | RoboCasa365 Target OOD evaluator for `harness/Panda_HexaShell_port` (50 tasks × 2 instances = 100 cases). |
| [`dex/`](dex/) | Zero-oracle AF_UNIX MuJoCo evaluator bridge for `harness/ShadowHand` (3 tasks) and `harness/SharpaWave` (2 tasks). |
| [`runner/`](runner/) | Shared BEHAVIOR robot asset preparation and workspace monitor helpers. |
| [`behavior/`](behavior/) | BEHAVIOR simulator interface (`r1pro_8dof_hf250`), RGB-D observations, and official evaluator wrapper. |
| [`robodojo/`](robodojo/) | RoboDojo workspace bridge helpers. |
| [`viewer/`](viewer/) | Read-only trajectory viewers. |

External simulators are pinned as git submodules under [`../3rd_party/`](../3rd_party/).
