# R1 Pro BEHAVIOR-V2 Parity Evaluator (`eval/behavior_r1pro`)

Self-contained Pi + RoboHarness V2 (`harness/R1_pro`, `statefix` revision `96df50c9`) parity runner for reproducing both official 9-task 脳 5-rollout BEHAVIOR-1K benchmarks:

| Benchmark | Cases | Action Model | Summary Model | `summary_xhigh` | Official Mean Q |
| --- | --- | --- | --- | --- | --- |
| `behavior-v2-statefix-230k-summary` | 9 tasks 脳 5 instances (`301/304/306/308/310`) = 45 | `Qwen3.8-Flash-Next-FP8` | `Qwen3.8-Flash-Next-FP8` | `true` | `0.5533` |
| `behavior-v2-ckpt317-xhigh-256k-301` | 9 tasks 脳 `i301` 脳 5 repeats (`r0..r4`) = 45 | `Qwen3.8-27B-FullMix5-ep1` | `Qwen3.8-Flash-Next-FP8` | `false` | `0.4808` |

## Shared Frozen Protocol

- **Workspace template**: [`../../harness/R1_pro/`](../../harness/R1_pro/) (`statefix` `96df50c9`: 8 skills, text-only `track_object_distance`, `proprioception/robot_state.json`, post-action obstacle warnings in motion receipts).
- **Prompts**: [`../../prompt/R1_pro/manifest.json`](../../prompt/R1_pro/manifest.json) (45 frozen human prompts, SHA-256 verified before and after rendering).
- **Evaluator**: BEHAVIOR-1K v3.9.3 (`6cbf70b0`), `r1pro_8dof_hf250`, CPU RGBD annotator, Challenge 2025 脳2 integer `max_ticks`.
- **Agent / Compaction**: Pi 1.3.0 in allow-listed network-less `bwrap` sandbox (action/summary via Unix-socket relays to host `trace_proxy`), `thinking=xhigh` (`enable_thinking=true`, `preserve_thinking=true`, `reasoning_effort=xhigh`), `context_window=262144`, `max_tokens=32000`, `reserve_tokens=32144` (230K compaction trigger), `keep_recent_tokens=4000`, verbatim Claude Code 2.1.259 compaction prompt, `no_early_handin=true` (ends only on full score or tick exhaustion).

## Quick Start

1. Fetch the 45 SHA-256-pinned R1 Pro binary meshes/CuRobo assets (excluded from git):
   ```bash
   python3 scripts/fetch_assets.py --group v2-r1pro
   ```
2. Copy `profile.example.json` to `profile.local.json` and fill in your local BEHAVIOR v3.9.3 path, OmniGibson data root, R1_pro Python env, and model endpoints.
3. Dry-run or launch either benchmark:
   ```bash
   bash scripts/run_behavior_v2_statefix_230k_summary.sh --dry-run
   bash scripts/run_behavior_v2_ckpt317_xhigh_256k_301.sh --dry-run
   bash scripts/run_behavior_v2_statefix_230k_summary.sh --profile eval/behavior_r1pro/profile.local.json --tasks task00 task01 --gpus 0 1 --workers 2
   ```
