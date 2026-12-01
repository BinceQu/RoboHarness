<div align="center">

<img src="docs/assets/roboharness-wordmark.png" alt="RoboHarness" width="500">

## Minimal Coding Harness, General Robot Agents

**[Project Page](https://roboharness-lab.github.io/) · [Full Paper Summary](https://roboharness-lab.github.io/paper/) · [V1 Technical Report](https://arxiv.org/abs/2610.14018) · [Reproduce Benchmarks](#reproducing-paper-benchmarks) · [Documentation](docs/setup.md) · [中文](README.zh-CN.md)**

[![License: MIT](https://img.shields.io/badge/License-MIT-263c78?style=flat-square)](LICENSE) [![Benchmarks](https://img.shields.io/badge/Benchmarks-BEHAVIOR_·_RoboDojo_·_RoboCasa365-d56045?style=flat-square)](#reproducing-paper-benchmarks) [![V1 Tech Report](https://img.shields.io/badge/arXiv-V1_Technical_Report-b31b1b?style=flat-square)](https://arxiv.org/abs/2610.14018)

<img src="docs/assets/paper/fig1-overview.png" alt="Figure 1: RoboHarness overview, RoboCoder-27B benchmark scores, IK rollouts, and ~200M-token data mixture" width="100%">

<sub><b>Figure 1.</b> RoboHarness is a minimal robot harness design contract enabling diverse embodiments to be trained in one agent. <b>Left:</b> each robot is a workspace (<code>skills/</code>, <code>perception/</code>, <code>tools/</code>, <code>robot_config/</code>); trajectories from all embodiments train one model (<b>RoboCoder</b>), co-trained with its harness. <b>Top:</b> RoboCoder-27B scores under RoboHarness vs. reference systems on BEHAVIOR (<code>43.27</code>), RoboDojo (<code>31.64</code>), and RoboCasa365 (<code>46.0</code>). <b>Middle:</b> R1 Pro and ARX X5 rollouts where the agent writes and runs its own IK scripts. <b>Bottom:</b> the ~200M-token cross-embodiment data mixture.</sub>

</div>

## News

- **2026-12-01** · **Full paper & benchmark release** — *[RoboHarness: Minimal Coding Harness, General Robot Agents](https://roboharness-lab.github.io/paper/)*. Repository reorganized into three flat workspaces (`harness/R1_pro`, `harness/ARX_X5_Agent-dev`, `harness/Panda_HexaShell_port`), self-contained evaluators (`eval/behavior_r1pro`, `eval/fullmix317`, `eval/robocasa_hexashell`), and unified simulator submodules under [`3rd_party/`](3rd_party/).
- **2026-11-05** · [GPT-6 Astra zero-shot performance on 100 BEHAVIOR tasks](https://roboharness-lab.github.io/astra/) (`45.7%` mean Q) with RoboHarness V2. All rollout trajectories, prompts and agent settings are [open-sourced on Hugging Face](https://huggingface.co/datasets/BinceQu/RoboHarness-assets/tree/main/astra-v2-behavior).
- **2026-10-25** · RoboHarness V2 open-sourced: [Workspaces as Robot Harness](https://roboharness-lab.github.io/v2/) ([`harness/`](harness/)).
- **2026-10-07** · Code open-sourced on GitHub.
- **2026-09-29** · **V1 Technical Report** available on arXiv: [RoboHarness: A Simple Harness Outperforms VLA and World Action Models](https://arxiv.org/abs/2610.14018).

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
├── harness/                 # Three flat agent workspace templates (no legacy v1/v2 nesting)
│   ├── R1_pro/              # Humanoid mobile manipulation (BEHAVIOR-1K, statefix)
│   ├── ARX_X5_Agent-dev/    # Dual-arm tabletop manipulation (RoboDojo)
│   └── Panda_HexaShell_port/# Single-arm mobile manipulation (RoboCasa365 Target OOD)
├── prompt/                  # Frozen task prompts & SHA-256 manifests per workspace
│   ├── R1_pro/
│   ├── ARX_X5_Agent-dev/
│   └── Panda_HexaShell_port/
├── eval/                    # Self-contained benchmark evaluators & simulator interfaces
│   ├── behavior_r1pro/      # BEHAVIOR-1K V2 256K xhigh parity runner
│   ├── fullmix317/          # RoboDojo 42-task × 3-seed Finaltest runner & simulator bridge
│   ├── robocasa_hexashell/  # RoboCasa365 50-task × 2-OOD 256K runner (self-contained bridge)
│   ├── behavior/            # BEHAVIOR RGB-D interface & official evaluator wrapper
│   ├── runner/              # Legacy V1 BEHAVIOR task runner behind ./run.sh
│   └── viewer/              # Read-only trajectory viewers
├── configs/                 # Frozen benchmark manifests & example session configs
├── scripts/                 # Benchmark launchers, asset fetcher, setup & site build scripts
├── legacy/                  # Archived V1 Claude Code & Codex plugins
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

| Benchmark | Workspace & Prompt | Simulator (`3rd_party/`) | Evaluator & Launcher |
| :--- | :--- | :--- | :--- |
| **BEHAVIOR-1K** (`statefix-230k-summary`, 9×5 = 45 cases, `Qwen3.8-Flash-Next`) | [`harness/R1_pro`](harness/R1_pro/) · [`prompt/R1_pro`](prompt/R1_pro/) | [`3rd_party/BEHAVIOR`](3rd_party/) | [`eval/behavior_r1pro/`](eval/behavior_r1pro/README.md)<br>`scripts/run_behavior_v2_statefix_230k_summary.sh` |
| **BEHAVIOR-1K** (`ckpt317-xhigh-256k-301`, 9×5 = 45 cases, `RoboCoder-27B`) | [`harness/R1_pro`](harness/R1_pro/) · [`prompt/R1_pro`](prompt/R1_pro/) | [`3rd_party/BEHAVIOR`](3rd_party/) | [`eval/behavior_r1pro/`](eval/behavior_r1pro/README.md)<br>`scripts/run_behavior_v2_ckpt317_xhigh_256k_301.sh` |
| **RoboDojo** (`fullmix317-agentdev-pi-256k-finaltest`, 42×3 = 126 cases) | [`harness/ARX_X5_Agent-dev`](harness/ARX_X5_Agent-dev/) · [`prompt/ARX_X5_Agent-dev`](prompt/ARX_X5_Agent-dev/) | [`3rd_party/RoboDojo`](3rd_party/) | [`eval/fullmix317/`](eval/fullmix317/README.md)<br>`eval/fullmix317/build_campaign.py` + `campaign/worker.py` |
| **RoboCasa365** (`robocasa-hexashell-fullmix5-matched-ood-256k`, 50×2 = 100 OOD cases) | [`harness/Panda_HexaShell_port`](harness/Panda_HexaShell_port/) · [`prompt/Panda_HexaShell_port`](prompt/Panda_HexaShell_port/) | [`3rd_party/robocasa`](3rd_party/) | [`eval/robocasa_hexashell/`](eval/robocasa_hexashell/README.md)<br>`scripts/run_robocasa_hexashell_fullmix5_ood_256k.sh` |

### Quick Start Commands

```bash
# 1. Fetch pinned binary robot meshes / CuRobo wheels (SHA-256 verified via assets.lock.json)
python3 scripts/fetch_assets.py --group v2-r1pro --group v2-x5

# 2. Dry-run verification across all benchmarks (no GPUs or model servers needed)
bash scripts/run_behavior_v2_statefix_230k_summary.sh --dry-run
bash scripts/run_behavior_v2_ckpt317_xhigh_256k_301.sh --dry-run
bash scripts/run_robodojo_fullmix317_agentdev_pi256k_finaltest.sh --task align_blocks --seed 0 --dry-run
bash scripts/run_robocasa_hexashell_fullmix5_ood_256k.sh run --tasks CloseBlenderLid CloseFridge --dry-run
```

For full per-benchmark environment setup (Isaac Sim / OmniGibson, RoboDojo conda env, RoboCasa + robosuite `5ce6643f` + MuJoCo `3.3.1`, SAM3 server, Pi 1.3.0, and OpenAI-compatible model serving), see:
- **BEHAVIOR-1K (`R1_pro`)**: [`eval/behavior_r1pro/README.md`](eval/behavior_r1pro/README.md)
- **RoboDojo (`ARX_X5_Agent-dev`)**: [`eval/fullmix317/README.md`](eval/fullmix317/README.md)
- **RoboCasa365 (`Panda_HexaShell_port`)**: [`eval/robocasa_hexashell/README.md`](eval/robocasa_hexashell/README.md)

---

## Legacy V1 BEHAVIOR Runner (`./run.sh`)

The archived **V1 Technical Report** runner (`Claude Code 2.1.259` + `Qwen3.8-Flash-Next-FP8` on BEHAVIOR Challenge 2025, [`v1.0-paper`](https://github.com/BinceQu/RoboHarness/releases/tag/v1.0-paper)) remains available via `./scripts/setup.sh`, `./run.sh`, and [`docs/setup.md`](docs/setup.md):

```bash
./scripts/setup.sh
cp configs/example.json configs/local.json
./run.sh --list
./scripts/reproduce_task.sh task01 --gpu 0 --dry-run
```

Reference scores and validation reports for V1 are hosted in [RoboHarness-assets](https://huggingface.co/datasets/BinceQu/RoboHarness-assets) and fetched via `python3 scripts/fetch_assets.py --group reference`.

---

## Citation

If you use RoboHarness in your research, please cite our **V1 Technical Report** (and watch the [project page](https://roboharness-lab.github.io/paper/) for the full-paper arXiv entry):

```bibtex
@misc{qu2026roboharness,
  title         = {RoboHarness: A Simple Harness Outperforms VLA and World Action Models},
  author        = {Bince Qu and Wei Chen and Bo Zhang},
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
