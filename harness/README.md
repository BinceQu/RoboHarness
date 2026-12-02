# RoboHarness Workspace Catalog

Each directory is a self-contained robot workspace template; episode-local runtime state,
interpreters, model weights, simulator assets, and caches are excluded from git.

| Workspace | Robot & Benchmark | Prompt Release | Evaluator & Launcher |
| --- | --- | --- | --- |
| [`R1_pro/`](R1_pro/) | R1 Pro · BEHAVIOR-1K | [`../prompt/R1_pro/`](../prompt/R1_pro/) | [`../eval/behavior_r1pro/`](../eval/behavior_r1pro/) · `scripts/run_qwen3.8-flashnext_behavior.sh`, `scripts/run_robocoder-27b_behavior.sh` |
| [`ARX_X5_Agent-dev/`](ARX_X5_Agent-dev/) | ARX X5 · RoboDojo | [`../prompt/ARX_X5_Agent-dev/`](../prompt/ARX_X5_Agent-dev/) | [`../eval/robodojo_arx/`](../eval/robodojo_arx/) · `scripts/run_robocoder-27b_robodojo.sh` |
| [`Panda_HexaShell_port/`](Panda_HexaShell_port/) | PandaOmron · RoboCasa365 | [`../prompt/Panda_HexaShell_port/`](../prompt/Panda_HexaShell_port/) | [`../eval/robocasa_hexashell/`](../eval/robocasa_hexashell/) · `scripts/run_robocoder-27b_robocasa.sh` |

Machine-specific paths belong in a gitignored `profile.local.json` copied from each evaluator's `profile.example.json`.
