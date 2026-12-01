# Setup & Environment Guide

RoboHarness organizes each robot embodiment as a self-contained workspace under
[`harness/`](../harness/), paired with frozen prompts under [`prompt/`](../prompt/),
self-contained evaluators under [`eval/`](../eval/), and pinned external simulators
under [`3rd_party/`](../3rd_party/).

## 1. Clone with Submodules

```bash
git clone --recurse-submodules https://github.com/BinceQu/RoboHarness.git
cd RoboHarness
```

Or initialize only the simulator needed for a specific benchmark:

```bash
git submodule update --init --recursive 3rd_party/BEHAVIOR   # R1_pro (BEHAVIOR-1K)
git submodule update --init --recursive 3rd_party/RoboDojo   # ARX_X5_Agent-dev (RoboDojo)
git submodule update --init --recursive 3rd_party/robocasa   # Panda_HexaShell_port (RoboCasa365)
```

## 2. Fetch Pinned Binary Robot Assets

Large binary meshes and prebuilt wheels are pinned by SHA-256 in
[`assets.lock.json`](../assets.lock.json) and fetched from Hugging Face:

```bash
python3 scripts/fetch_assets.py --group v2-r1pro --group v2-x5
```

## 3. Per-Benchmark Environment & Launchers

Each evaluator includes a `profile.example.json` template (copy to gitignored
`profile.local.json`) and dry-run checks:

| Benchmark | Guide | Launcher |
| --- | --- | --- |
| **BEHAVIOR-1K (`R1_pro`)** | [`eval/behavior_r1pro/README.md`](../eval/behavior_r1pro/README.md) | `scripts/run_behavior_v2_statefix_230k_summary.sh`<br>`scripts/run_behavior_v2_ckpt317_xhigh_256k_301.sh` |
| **RoboDojo (`ARX_X5_Agent-dev`)** | [`eval/fullmix317/README.md`](../eval/fullmix317/README.md) | `eval/fullmix317/build_campaign.py` + `eval/fullmix317/campaign/worker.py` |
| **RoboCasa365 (`Panda_HexaShell_port`)** | [`eval/robocasa_hexashell/README.md`](../eval/robocasa_hexashell/README.md) | `scripts/run_robocasa_hexashell_fullmix5_ood_256k.sh` |

## 4. Shared Runtime Requirements

- **Linux x86-64 + NVIDIA GPU** (CUDA 12.4+ for BEHAVIOR/RoboDojo Isaac Sim; EGL GPU rendering for RoboCasa MuJoCo 3.3.1).
- **Coding agent runtime**: `@earendil-works/pi-coding-agent` (`1.3.0`) on Node.js 22 with `bubblewrap` (`bwrap`) for isolated agent execution.
- **Model serving**: an OpenAI-compatible `/v1/chat/completions` endpoint (e.g., vLLM serving `Qwen3.8-Flash-Next` or `RoboCoder-27B`) plus an optional summary endpoint for 256K compaction.
- **Perception (BEHAVIOR & RoboCasa)**: local SAM3 segmentation server (default `http://127.0.0.1:18300`).

## 5. V1 Technical Report Archive

For the archived V1 Technical Report setup (`Claude Code 2.1.259` / `Codex` plugins and `./run.sh`), switch to the [`v1` branch](https://github.com/BinceQu/RoboHarness/tree/v1) or download the plugin archives from the [`v1.0-paper` release](https://github.com/BinceQu/RoboHarness/releases/tag/v1.0-paper).
