# RoboDojo Evaluator (`eval/robodojo_arx`)

Self-contained evaluator and simulator bridge for `harness/ARX_X5_Agent-dev` on the 42-task × 3-seed RoboDojo benchmark (126 cases).

| Component | Path |
| --- | --- |
| Workspace template | `harness/ARX_X5_Agent-dev` |
| Task prompts (42 tasks) | `prompt/ARX_X5_Agent-dev` |
| Campaign orchestrator | `eval/robodojo_arx/campaign` |
| Agent sandbox & bridge runtime | `eval/robodojo_arx/runtime` |
| RoboDojo overlay patch & bridge | `eval/robodojo_arx/simulator_bridge` |
| Frozen 42-task × 3-seed cases | `eval/robodojo_arx/data/finaltest_cases.json` |
| Profile template | `eval/robodojo_arx/profile.example.json` |
| Launcher | `scripts/run_robocoder-27b_robodojo.sh` |

## Setup

```bash
git submodule update --init --recursive 3rd_party/RoboDojo
bash harness/ARX_X5_Agent-dev/setup.sh
cp eval/robodojo_arx/profile.example.json eval/robodojo_arx/profile.local.json
```

Fill in your RoboDojo path, Isaac Sim Python, GPUs, and OpenAI-compatible endpoint serving [`BinceQu/robocoder-27b`](https://huggingface.co/BinceQu/robocoder-27b).

## Run

```bash
# Dry-run single case check
bash scripts/run_robocoder-27b_robodojo.sh --task align_blocks --seed 0 --dry-run

# Build campaign directory and start workers
bash scripts/run_robocoder-27b_robodojo.sh build   --profile eval/robodojo_arx/profile.local.json   --label eval --tasks all --assign local=126
bash scripts/run_robocoder-27b_robodojo.sh workers <campaign-dir> local
```
