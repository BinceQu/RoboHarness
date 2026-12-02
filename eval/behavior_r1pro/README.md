# BEHAVIOR-1K Evaluator (`eval/behavior_r1pro`)

Self-contained evaluator for `harness/R1_pro` on the 9-task × 5-rollout BEHAVIOR-1K benchmark:

| Launcher | Model | Cases |
| --- | --- | --- |
| `scripts/run_qwen3.8-flashnext_behavior.sh` | `Qwen3.8-Flash-Next-FP8` | 9 tasks × 5 instances (`301/304/306/308/310`) = 45 |
| `scripts/run_robocoder-27b_behavior.sh` | [`BinceQu/robocoder-27b`](https://huggingface.co/BinceQu/robocoder-27b) | 9 tasks × `i301` × 5 repeats (`r0..r4`) = 45 |

## Setup & Run

1. Fetch the pinned R1 Pro binary robot assets:
   ```bash
   python3 scripts/fetch_assets.py --group v2-r1pro
   ```
2. Copy `eval/behavior_r1pro/profile.example.json` to `eval/behavior_r1pro/profile.local.json` and fill in your BEHAVIOR-1K path, OmniGibson data root, Python environment, and OpenAI-compatible model endpoints.
3. Dry-run or launch evaluation:
   ```bash
   bash scripts/run_qwen3.8-flashnext_behavior.sh --dry-run
   bash scripts/run_robocoder-27b_behavior.sh --dry-run
   bash scripts/run_robocoder-27b_behavior.sh --profile eval/behavior_r1pro/profile.local.json --tasks task00 task01 --gpus 0 1 --workers 2
   ```
