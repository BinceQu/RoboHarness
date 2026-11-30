# R1 Pro BEHAVIOR Prompt Release

Human prompts for the 9-task BEHAVIOR-1K R1 Pro evaluation suite (`task00`鈥揱task03`, `task05`鈥揱task09`) paired with [`../../harness/R1_pro/`](../../harness/R1_pro/) (`statefix` revision `96df50c9`).

## Benchmarks Covered (`manifest.json`)

| Benchmark | Cases | Action Model | Summary Model | `summary_xhigh` | Official Mean Q |
| --- | --- | --- | --- | --- | --- |
| `behavior-v2-statefix-230k-summary` | 9 tasks 脳 5 instances (`301/304/306/308/310`) = 45 | `Qwen3.8-Flash-Next-FP8` | `Qwen3.8-Flash-Next-FP8` | `true` | `0.5533` |
| `behavior-v2-ckpt317-xhigh-256k-301` | 9 tasks 脳 `i301` 脳 5 repeats (`r0..r4`) = 45 | `Qwen3.8-27B-FullMix5-ep1` | `Qwen3.8-Flash-Next-FP8` | `false` | `0.4808` |

Every case entry in [`manifest.json`](manifest.json) pins its relative `prompt_file`, `source_sha256`, `rendered_user_message_sha256` (after prepending `workspace_instructions` and substituting the frozen monitor port), `max_ticks` (Challenge 2025 脳2), `scene`, and `public_test_slot`.
