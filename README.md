<div align="center">

<img src="docs/assets/roboharness-wordmark.png" alt="RoboHarness" width="500">

## Minimal Coding Harness, General Robot Agents

**[Project Page](https://roboharness-lab.github.io/) · [Full Paper (arXiv)](https://arxiv.org/abs/2610.14018) · [Paper Summary](https://roboharness-lab.github.io/paper/) · [Model (HF)](https://huggingface.co/BinceQu/robocoder-27b) · [V1 Technical Report](https://roboharness-lab.github.io/v1/) · [Reproduce Benchmarks](#reproducing-paper-benchmarks) · [Documentation](docs/setup.md) · [中文](README.zh-CN.md)**

[![License: MIT](https://img.shields.io/badge/License-MIT-263c78?style=flat-square)](LICENSE) [![Benchmarks](https://img.shields.io/badge/Benchmarks-BEHAVIOR_·_RoboDojo_·_RoboCasa365-d56045?style=flat-square)](#reproducing-paper-benchmarks) [![arXiv](https://img.shields.io/badge/arXiv-2610.14018-b31b1b?style=flat-square)](https://arxiv.org/abs/2610.14018) [![Model](https://img.shields.io/badge/HuggingFace-RoboCoder--27B-ffb000?style=flat-square)](https://huggingface.co/BinceQu/robocoder-27b)

<img src="docs/assets/paper/fig1-overview.png" alt="Figure 1: RoboHarness overview, RoboCoder-27B benchmark scores, IK rollouts, and ~200M-token data mixture" width="100%">

<sub><b>Figure 1.</b> RoboHarness is a minimal robot harness design contract enabling diverse embodiments to be trained in one agent. <b>Left:</b> each robot is a workspace (<code>skills/</code>, <code>perception/</code>, <code>tools/</code>, <code>robot_config/</code>); trajectories from all embodiments train one model (<b>RoboCoder</b>), co-trained with its harness. <b>Top:</b> RoboCoder-27B scores under RoboHarness vs. reference systems on BEHAVIOR (<code>43.27</code>), RoboDojo (<code>31.64</code>), and RoboCasa365 (<code>46.0</code>). <b>Middle:</b> R1 Pro and ARX X5 rollouts where the agent writes and runs its own IK scripts. <b>Bottom:</b> the ~200M-token cross-embodiment data mixture.</sub>

</div>

## News

- **2026-12-18** · **Minimal Dexterous Hand Harnesses (`ShadowHand` & `SharpaWave`)** — Added two embodiment-dedicated minimal coding workspaces for direct joint-level dexterous manipulation: [`harness/ShadowHand/`](harness/ShadowHand/) (88-key concert piano *Für Elise*, vertical calligraphy 「永」, table-edge EMV bank card slide-pinch) and [`harness/SharpaWave/`](harness/SharpaWave/) (single-hand threaded bottle cap unscrewing, palm-up Baoding walnuts), paired with the zero-oracle AF_UNIX evaluator [`eval/dex/`](eval/dex/) ([▶ Watch full HD 3×2 demo MP4](https://github.com/BinceQu/RoboHarness/raw/main/docs/assets/dex/flagship-dex-3x2.mp4)).

  <p align="center">
    <a href="https://github.com/BinceQu/RoboHarness/raw/main/docs/assets/dex/flagship-dex-3x2.mp4" title="Watch full HD 3×2 dexterous manipulation demo (MP4)">
      <img src="docs/assets/dex/flagship-dex-3x2.webp" alt="RoboHarness Dexterous Manipulation 3×2 Flagship Demos (click for full HD MP4)" width="92%">
    </a>
  </p>

- **2026-11-29** · **Full paper release** — *[RoboHarness: Minimal Coding Harness, General Robot Agents](https://arxiv.org/abs/2610.14018)* ([web summary](https://roboharness-lab.github.io/paper/)). Repository reorganized into flat workspaces (`harness/R1_pro`, `harness/ARX_X5_Agent-dev`, `harness/Panda_HexaShell_port`), self-contained evaluators (`eval/behavior_r1pro`, `eval/robodojo_arx`, `eval/robocasa_hexashell`), open-weight model [`BinceQu/robocoder-27b`](https://huggingface.co/BinceQu/robocoder-27b), and unified simulator submodules under [`3rd_party/`](3rd_party/).
- **2026-11-05** · [GPT-6 Astra zero-shot performance on 100 BEHAVIOR tasks](https://roboharness-lab.github.io/astra/) (`45.7%` mean Q) with RoboHarness V2. All rollout trajectories, prompts and agent settings are [open-sourced on Hugging Face](https://huggingface.co/datasets/BinceQu/RoboHarness-assets/tree/main/astra-v2-behavior).
- **2026-10-25** · **RoboHarness V2 open-sourced** — [Workspaces as Robot Harness](https://roboharness-lab.github.io/v2/) ([`harness/`](harness/) · [▶ Watch V2 video (MP4)](https://huggingface.co/datasets/BinceQu/RoboHarness-assets/resolve/6ef20797d4d7d03120a2d3c69bcba8d120451992/v2/site/video-roboharness-v2-film-superres.mp4)).

  <p align="center">
    <a href="https://huggingface.co/datasets/BinceQu/RoboHarness-assets/resolve/6ef20797d4d7d03120a2d3c69bcba8d120451992/v2/site/video-roboharness-v2-film-superres.mp4" title="Watch RoboHarness V2 demo video (MP4)">
      <img src="docs/assets/news/v2-video-card.jpg" alt="RoboHarness V2: Workspaces as Robot Harness (click to watch video)" width="68%">
    </a>
  </p>

- **2026-10-07** · Code open-sourced on GitHub.
- **2026-09-29** · **V1 Technical Report** released — [A Simple Harness Outperforms VLA and World Action Models](https://roboharness-lab.github.io/v1/) (archived on the [`v1` branch](https://github.com/BinceQu/RoboHarness/tree/v1) · [▶ Watch V1 video (MP4)](https://huggingface.co/datasets/BinceQu/RoboHarness-assets/resolve/7e73016ce196802ffa89673b04905c605cbbf951/v1/docs/assets/method/roboharness-method.mp4)).

  <p align="center">
    <a href="https://huggingface.co/datasets/BinceQu/RoboHarness-assets/resolve/7e73016ce196802ffa89673b04905c605cbbf951/v1/docs/assets/method/roboharness-method.mp4" title="Watch RoboHarness V1 demo video (MP4)">
      <img src="docs/assets/news/v1-video-card.jpg" alt="RoboHarness V1: A Simple Harness Outperforms VLA and World Action Models (click to watch video)" width="68%">
    </a>
  </p>

---

## Paper Highlights: Minimal Coding Harness, General Robot Agents

Current robot harnesses face two fundamental bottlenecks: (1) **human-defined opaque action tools constrain the learning space**, capping reachable motions and achievable return; and (2) **embodiment-specific APIs fragment trajectory data**, blocking cross-embodiment pooling and scaling.

**RoboHarness** replaces fixed agent-side APIs with a **minimal workspace design contract** that moves the harness onto the task side: **`Task = task + harness`**.

<div align="center">
<img src="docs/assets/paper/fig2-task-def.png" alt="Figure 2: Robot Coding Agent: Task = task + harness" width="76%">

<sub><b>Figure 2.</b> <b>Robot Coding Agent (<code>Task = task + harness</code>).</b> A robot is a coding project: each task pairs a physical robot task with a readable, editable workspace harness operated directly by a general coding agent (e.g., Pi / Claude Code + RoboCoder).</sub>
</div>

### Core Design Principles

1. **A robot is a coding project:** every episode starts in a workspace with `robot_config/` (URDF, joint indices & motion visuals), `perception/` (archived RGB-D & state streams), readable `tools/*.py`, and `skills/`. Switching embodiments simply means entering another project.
2. **Minimal joint-level hardware contract:** each robot exposes only its low-level joint command interface (e.g., 27 values for R1 Pro, 14 scalars for dual-arm ARX X5, joint-actuator interface for Panda), maximizing reachable motions while keeping upper-layer tools readable and shared across toolsets.
3. **Tools are a ladder, not a fence:** agents can invoke provided tools, read and patch buggy helpers on the fly, or drop down to custom IK / joint-level control scripts when high-level primitives get stuck.
4. **Sensor streams live on disk:** RGB, depth, tracked keypoints, and measured robot state are archived under `perception/` with a `latest.json` manifest so agents read only the views they need or write custom perceptor scripts without diluting context.
5. **Background actions & closed-loop servo scripts:** long-running actions execute asynchronously in the shell, and agents can wire perceptors directly to controllers in closed-loop servo programs.

### Comparison with Robot Harnesses (Table 1)

*`✓` supported; `✗` not supported; `✓†` supported with conditions or caveats (following released-code audit in the paper).*

| Harness for robot agent | OpenRUA | RAX | HexaShell | Auriga | uni-robot-agent | PyRUA-Lean | ASPIRE | TinyAstral | RoboRSI | ReKep | CoPa | **Ours** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ***By design, the harness can:*** | | | | | | | | | | | | |
| Support any coding agent | ✓ | ✓ | ✗ | ✗ | ✓ | ✓ | ✓ | ✗ | ✓ | ✗ | ✗ | **✓** |
| Support any robot embodiment | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✗ | **✓** |
| ***At run time, the agent is able to:*** | | | | | | | | | | | | |
| Learn a new robot from its description | ✓ | ✗ | ✗ | ✓ | ✓ | ✗ | ✓† | ✗ | ✗ | ✗ | ✗ | **✓** |
| Read, edit and create its own tools | ✓† | ✗ | ✗ | ✗ | ✓† | ✗ | ✓† | ✗ | ✗ | ✗ | ✗ | **✓** |
| Offload sensor streams to save context | ✓ | ✓† | ✓ | ✗ | ✓† | ✓† | ✓† | ✗ | ✗ | ✗ | ✗ | **✓** |
| Deploy on-demand sensor trackers | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓† | ✗ | ✗ | ✗ | ✗ | **✓** |
| Build fallback joint-level controllers | ✓ | ✓† | ✗ | ✗ | ✗ | ✗ | ✓ | ✗ | ✓† | ✗ | ✗ | **✓** |
| ***In training, the framework can:*** | | | | | | | | | | | | |
| Support harness–model co-training | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✓† | ✗ | ✗ | **✓** |
| Support cross-embodiment training | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✓† | ✗ | ✗ | ✗ | **✓** |

### Key Results: Expressiveness, Multi-Embodiment Scaling & Co-Training (Figure 9)

<div align="center">
<img src="docs/assets/paper/fig9-train-ablation.png" alt="Figure 9: Benchmark comparisons, training mixture, multi-domain scaling, and cross-toolset/cross-embodiment transfer" width="100%">

<sub><b>Figure 9.</b> <b>(a)</b> Final held-out benchmark comparison of <b>RoboCoder-27B</b> against reference VLA/WAM/agent systems on BEHAVIOR (<code>43.27%</code>), RoboDojo (<code>31.64%</code>), and RoboCasa365 (<code>46.0%</code>). <b>(b)</b> ~200M-token 5-domain cross-embodiment / cross-harness SFT mixture. <b>(c–d)</b> Multi-domain SFT consistently beats single-domain SFT on both RoboDojo (<code>0.151 → 0.226</code>) and RoboCasa365 (<code>0.20 → 0.34</code>). <b>(e–f)</b> Zero-shot transfer lowers validation loss by <code>8.8%</code> on an unseen toolset (URA) and <code>8.9%</code> on an unseen embodiment (Panda).</sub>
</div>

- **Zero-shot expressiveness across heterogeneous embodiments & third-party toolsets:** porting third-party harnesses into the RoboHarness contract preserves or improves performance — `uni-robot-agent` on RoboDojo ARX X5 (`31.39%` native vs. `30.78%` in RoboHarness), `HexaShell` on RoboCasa365 Panda (`42%` native vs. `48%` turn-matched / `62%` uncapped in RoboHarness), and R1 Pro on BEHAVIOR (`45.7%` GPT-6 Astra across 100 tasks; `44.5%` Qwen3.8-Flash-Next subset).
- **Conflict-free cross-embodiment & cross-harness scaling:** unifying all 5 splits (~200M tokens: `R1 Pro`, `ARX X5 Agent-dev`, `ARX X5 URA`, `Panda Agent-dev`, `Panda HexaShell`) lifts held-out SFT score over single-domain SFT by **`+7.5` pts** on RoboDojo (`0.151 → 0.226`, base `0.100`) and **`+14.0` pts** on RoboCasa365 (`0.20 → 0.34`, base `0.15`), while training only on ARX X5 Agent-dev already reduces validation loss by **`8.8%`** on an unseen toolset (URA) and **`8.9%`** on an unseen robot (Panda).
- **Harness–model co-training from an empty harness:** starting from `Qwen3.8-27B` and an empty task workspace, a meta-agent synthesizes and refines tools/skills with mistake masking and harness pruning, alternating with model training while reusing historical trajectories across harness versions without data invalidation (`0.2012` on RoboDojo).

See the full illustrated summary at **[roboharness-lab.github.io/paper/](https://roboharness-lab.github.io/paper/)**.

---

## Repository Structure

```text
RoboHarness/
├── 3rd_party/               # Pinned external simulator submodules
│   ├── BEHAVIOR/            # StanfordVL/BEHAVIOR-1K
│   ├── RoboDojo/            # RoboDojo-Benchmark/RoboDojo
│   └── robocasa/            # robocasa/robocasa
├── harness/                 # Five flat agent workspace templates (one embodiment per workspace)
│   ├── R1_pro/              # Humanoid mobile manipulation (BEHAVIOR-1K)
│   ├── ARX_X5_Agent-dev/    # Dual-arm tabletop manipulation (RoboDojo)
│   ├── Panda_HexaShell_port/# Single-arm mobile manipulation (RoboCasa365)
│   ├── ShadowHand/          # Minimal Shadow Dexterous Hand workspace (26 / 52 DoF)
│   └── SharpaWave/          # Minimal Sharpa Wave 22-DoF Hand workspace (22 / 28 DoF)
├── prompt/                  # Frozen task prompts & SHA-256 manifests per workspace
│   ├── R1_pro/
│   ├── ARX_X5_Agent-dev/
│   ├── Panda_HexaShell_port/
│   ├── ShadowHand/
│   └── SharpaWave/
├── eval/                    # Self-contained benchmark evaluators & simulator interfaces
│   ├── behavior_r1pro/      # BEHAVIOR-1K evaluator (R1 Pro)
│   ├── robodojo_arx/        # RoboDojo evaluator & simulator bridge (ARX X5)
│   ├── robocasa_hexashell/  # RoboCasa365 OOD evaluator (Panda)
│   ├── dex/                 # Zero-oracle AF_UNIX MuJoCo evaluator (ShadowHand & SharpaWave)
│   ├── behavior/            # BEHAVIOR RGB-D interface & official evaluator wrapper
│   └── viewer/              # Read-only trajectory viewers
├── configs/                 # Frozen benchmark manifests & example session configs
├── scripts/                 # Benchmark launchers, asset fetcher, setup & site build scripts
├── docs/ tests/ website/    # Documentation, automated hygiene/contract tests, project site
```

---

## Reproducing Paper Benchmarks

Clone the repository with simulator submodules:

```bash
git clone --recurse-submodules https://github.com/BinceQu/RoboHarness.git
cd RoboHarness
```

Each paper benchmark ships with a frozen workspace template, SHA-256-verified prompts/cases, a `profile.example.json` template (copy to `profile.local.json`, gitignored), and a self-contained launcher:

| Benchmark | Model | Workspace & Prompt | Simulator (`3rd_party/`) | Evaluator & Launcher |
| :--- | :--- | :--- | :--- | :--- |
| **BEHAVIOR-1K** (9×5 = 45 cases) | `Qwen3.8-Flash-Next` | [`harness/R1_pro`](harness/R1_pro/) · [`prompt/R1_pro`](prompt/R1_pro/) | [`3rd_party/BEHAVIOR`](3rd_party/) | [`eval/behavior_r1pro/`](eval/behavior_r1pro/README.md)<br>`scripts/run_qwen3.8-flashnext_behavior.sh` |
| **BEHAVIOR-1K** (9×5 = 45 cases) | [`RoboCoder-27B`](https://huggingface.co/BinceQu/robocoder-27b) | [`harness/R1_pro`](harness/R1_pro/) · [`prompt/R1_pro`](prompt/R1_pro/) | [`3rd_party/BEHAVIOR`](3rd_party/) | [`eval/behavior_r1pro/`](eval/behavior_r1pro/README.md)<br>`scripts/run_robocoder-27b_behavior.sh` |
| **RoboDojo** (42×3 = 126 cases) | [`RoboCoder-27B`](https://huggingface.co/BinceQu/robocoder-27b) | [`harness/ARX_X5_Agent-dev`](harness/ARX_X5_Agent-dev/) · [`prompt/ARX_X5_Agent-dev`](prompt/ARX_X5_Agent-dev/) | [`3rd_party/RoboDojo`](3rd_party/) | [`eval/robodojo_arx/`](eval/robodojo_arx/README.md)<br>`scripts/run_robocoder-27b_robodojo.sh` |
| **RoboCasa365** (50×2 = 100 OOD cases) | [`RoboCoder-27B`](https://huggingface.co/BinceQu/robocoder-27b) | [`harness/Panda_HexaShell_port`](harness/Panda_HexaShell_port/) · [`prompt/Panda_HexaShell_port`](prompt/Panda_HexaShell_port/) | [`3rd_party/robocasa`](3rd_party/) | [`eval/robocasa_hexashell/`](eval/robocasa_hexashell/README.md)<br>`scripts/run_robocoder-27b_robocasa.sh` |

### Quick Start Commands

```bash
# 1. Fetch pinned binary robot meshes / CuRobo wheels (SHA-256 verified via assets.lock.json)
python3 scripts/fetch_assets.py --group v2-r1pro --group v2-x5

# 2. Dry-run verification across all benchmarks (no GPUs or model servers needed)
bash scripts/run_qwen3.8-flashnext_behavior.sh --dry-run
bash scripts/run_robocoder-27b_behavior.sh --dry-run
bash scripts/run_robocoder-27b_robodojo.sh --task align_blocks --seed 0 --dry-run
bash scripts/run_robocoder-27b_robocasa.sh --tasks CloseBlenderLid CloseFridge --dry-run
```

For per-benchmark environment setup (Isaac Sim / OmniGibson, RoboDojo, RoboCasa + robosuite + MuJoCo, SAM3, Pi, and OpenAI-compatible serving of [`BinceQu/robocoder-27b`](https://huggingface.co/BinceQu/robocoder-27b)), see:
- **BEHAVIOR-1K (`R1_pro`)**: [`eval/behavior_r1pro/README.md`](eval/behavior_r1pro/README.md)
- **RoboDojo (`ARX_X5_Agent-dev`)**: [`eval/robodojo_arx/README.md`](eval/robodojo_arx/README.md)
- **RoboCasa365 (`Panda_HexaShell_port`)**: [`eval/robocasa_hexashell/README.md`](eval/robocasa_hexashell/README.md)

---

## V1 Technical Report Archive (`v1` branch)

The **V1 Technical Report** codebase (`Claude Code 2.1.259` & `Codex` plugins, `./run.sh`, and original V1 README) lives on the dedicated **[`v1` branch](https://github.com/BinceQu/RoboHarness/tree/v1)** and is packaged in the **[`v1.0-paper` release](https://github.com/BinceQu/RoboHarness/releases/tag/v1.0-paper)** so `main` stays focused on the full paper workspaces and benchmarks.

---

## Citation

If you use RoboHarness in your research, please cite our paper:

```bibtex
@misc{qu2026roboharness,
  title         = {RoboHarness: Minimal Coding Harness, General Robot Agents},
  author        = {Bince Qu and Xiyan Jiang and Zheng Liu and Wei Chen and Bo Zhang},
  year          = {2026},
  eprint        = {2610.14018},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  doi           = {10.48550/arXiv.2610.14018},
  url           = {https://arxiv.org/abs/2610.14018}
}
```

GitHub's **Cite this repository** button provides the same reference in APA and BibTeX formats from [`CITATION.cff`](CITATION.cff).

## Development and License

Run workspace catalog, provenance, and hygiene checks with `pytest tests/test_workspace_catalog.py tests/test_setup_sources.py tests/test_runtime_storage_proc.py`, or run `./scripts/check.sh` for full CPU checks. See [`CONTRIBUTING.md`](CONTRIBUTING.md) for guidelines.

Repository code is released under the [MIT License](LICENSE), subject to component-specific [third-party notices](THIRD_PARTY_NOTICES.md). BEHAVIOR data, RoboDojo / RoboCasa assets, NVIDIA Isaac Sim, and model weights remain subject to their respective licenses.
