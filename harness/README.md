# RoboHarness Workspace Catalog

The repository keeps the three paper evaluation workspace templates at this level.
Each directory is an initial source tree; episode-local runtime state, interpreters,
model weights, simulator assets, and caches are excluded from git and materialized at
run time by the corresponding evaluator launcher.

| Workspace | Robot & Benchmark | Prompt Release | Evaluator & Launcher |
| --- | --- | --- | --- |
| [`R1_pro/`](R1_pro/) | R1 Pro · BEHAVIOR-1K V2 (`statefix`, 256K `xhigh`) | [`../prompt/R1_pro/`](../prompt/R1_pro/) | [`../eval/behavior_r1pro/`](../eval/behavior_r1pro/) · `scripts/run_behavior_v2_*.sh` |
| [`ARX_X5_Agent-dev/`](ARX_X5_Agent-dev/) | ARX X5 · RoboDojo 42-task Finaltest (`0.3095`, 256K) | [`../prompt/ARX_X5_Agent-dev/`](../prompt/ARX_X5_Agent-dev/) | [`../eval/fullmix317/`](../eval/fullmix317/) · `scripts/run_robodojo_fullmix317_agentdev_pi256k_finaltest.sh` |
| [`Panda_HexaShell_port/`](Panda_HexaShell_port/) | PandaOmron · RoboCasa Target OOD 50-task (`256K`) | [`../prompt/Panda_HexaShell_port/`](../prompt/Panda_HexaShell_port/) | [`../eval/robocasa_hexashell/`](../eval/robocasa_hexashell/) · `scripts/run_robocasa_hexashell_fullmix5_ood_256k.sh` |

Every workspace has a `dependencies/` directory containing strictly relative symlinks
to the repository's submodules and evaluator packages. Machine-specific paths belong
in a gitignored `profile.local.json` copied from each evaluator's `profile.example.json`.
