# FullMix317 Agent-dev Pi 256K: reproducible launcher

Self-contained launcher for the RoboDojo ARX X5 Agent-dev evaluation
(`robodojo-fullmix317-agentdev-pi-256k-finaltest`, `0.3095` release).

| Component | Path |
| --- | --- |
| Workspace template (tools, skills, docs) | `harness/ARX_X5_Agent-dev` |
| Task prompts (42 tasks, manifest-hashed) | `prompt/ARX_X5_Agent-dev` |
| Campaign orchestrator (worker, supervisor, driver, Pi launcher, score check) | `eval/fullmix317/campaign` |
| Pi sandbox & evaluator bridge runtime | `eval/fullmix317/runtime` |
| Upstream RoboDojo overlay patch & `shared_live` bridge | `eval/fullmix317/simulator_bridge` |
| Frozen 42-task x 3-seed case list (official layout hashes) | `eval/fullmix317/data/finaltest_cases.json` |
| Deployment profile template | `eval/fullmix317/profile.example.json` |

The workspace tool/skill fingerprint (`README.md`, `AGENTS.md`, `tools/**`, `skills/**`)
matches the evaluated Harness-V2 snapshot (`7e22ee72...`), verified by `build_campaign.py`.

## Setup

1. Initialize the `3rd_party/RoboDojo` submodule (and download official RoboDojo assets + install its Isaac Sim conda environment per upstream RoboDojo docs):

```bash
git submodule update --init --recursive 3rd_party/RoboDojo
```

2. Build the ARX X5 workspace Python environment:

```bash
bash harness/ARX_X5_Agent-dev/setup.sh
```

3. Copy the example profile and configure your RoboDojo path, Isaac Sim Python, GPUs, and OpenAI-compatible model endpoint:

```bash
cp eval/fullmix317/profile.example.json eval/fullmix317/profile.local.json
```

## Run

```bash
# Materialize an immutable campaign directory (automatically overlays RoboDojo if profile sets "robodojo")
scripts/run_robodojo_fullmix317_agentdev_pi256k_finaltest.sh build     --profile eval/fullmix317/profile.local.json     --label mytest     --tasks align_blocks cover_blocks     --assign local=6

# Start per-host worker(s)
scripts/run_robodojo_fullmix317_agentdev_pi256k_finaltest.sh workers <campaign-dir> local
```

`build` copies campaign code, runtime, prompts, workspace template, and simulator overlay into
`runs/fullmix317-<label>-<stamp>/`, verifies every prompt and official layout SHA-256, and writes
`PLAN.json`, `assignments/`, `MODEL_BINDING.json`, and `RELEASE.json`.
Scores are written by the official evaluator to `campaigns/<host>/batches/<id>/results/slot-0.json`.
