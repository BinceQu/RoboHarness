# RoboCasa HexaShell Port (FullMix5 Matched-OOD 256K)

Self-contained evaluator and campaign runner reproducing
`robocasa-hexashell-fullmix5-matched-ood-256k` (50 RoboCasa Target OOD tasks,
100 frozen `(layout_id, style_id)` instances, 256K context, `max_summaries=5`,
simulator-terminated).

| Component | Path |
| --- | --- |
| Agent workspace template | `harness/Panda_HexaShell_port` |
| Task notes & prompt manifest (50 tasks + `OPERATING.md`) | `prompt/Panda_HexaShell_port` |
| Isolated MuJoCo joint-actuator evaluator & Pi extensions | `eval/robocasa_hexashell/hexashell_evaluator` |
| Bundled Pi agent launcher & workspace hooks | `eval/robocasa_hexashell/pi_agent` |
| Frozen 100 Target OOD cases (with verified `initial_state_sha256`) | `eval/robocasa_hexashell/data/ood_cases_100.json` |
| Deployment profile template | `eval/robocasa_hexashell/profile.example.json` |
| Shell launcher | `scripts/run_robocasa_hexashell_fullmix5_ood_256k.sh` |

## Setup

1. Initialize the `3rd_party/robocasa` submodule and install the pinned RoboCasa/robosuite (`5ce6643f`) + MuJoCo 3.3.1 simulator environment and RoboCasa assets (no external `HexaShell` submodule is needed; the minimal Apache-2.0 simulator bridge is bundled in `hexashell_evaluator/native_vendor/`):

```bash
git submodule update --init --recursive 3rd_party/robocasa
```

2. Start a local SAM3 segmentation server (default `http://127.0.0.1:18300`) and an OpenAI-compatible model server (plus optional FlashNext summary server).

3. Copy `eval/robocasa_hexashell/profile.example.json` to `eval/robocasa_hexashell/profile.local.json` and fill in your paths and endpoints.

## Run

```bash
# Dry-run selection check
scripts/run_robocasa_hexashell_fullmix5_ood_256k.sh run --tasks CloseBlenderLid CloseFridge --dry-run

# Run selected tasks in parallel across GPUs
scripts/run_robocasa_hexashell_fullmix5_ood_256k.sh run     --profile eval/robocasa_hexashell/profile.local.json     --label sample     --tasks CloseBlenderLid CloseFridge OpenDrawer NavigateKitchen     --gpus 0 1 2 3 --workers 4
```

Every episode verifies all 22 pinned simulator/robosuite source hashes (`native_sources.json`),
verifies bit-for-bit MuJoCo physics initialization (`initial_state_sha256`), freezes a
private workspace copy, runs Pi inside a bubblewrap allowlist sandbox, and records
official scores under `<run-dir>/episodes/<case_id>/result.json`.

## RoboCasa Target OOD Assets

Set `robocasa_assets_dir` in `profile.local.json` (or pass `--robocasa-assets` / export `HEXA_ROBOCASA_ASSETS`) pointing to the downloaded RoboCasa assets root (`models/assets`) containing `fixtures/`, `objects/`, `objaverse/`, `aigen_objs/`, `textures/`, and `generative_textures/`.
