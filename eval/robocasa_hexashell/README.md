# RoboCasa365 Evaluator (`eval/robocasa_hexashell`)

Self-contained evaluator for `harness/Panda_HexaShell_port` on the 50-task × 2-instance RoboCasa365 Target OOD benchmark (100 cases).

| Component | Path |
| --- | --- |
| Workspace template | `harness/Panda_HexaShell_port` |
| Task notes & prompt manifest (50 tasks) | `prompt/Panda_HexaShell_port` |
| MuJoCo evaluator & Pi runtime | `eval/robocasa_hexashell/hexashell_evaluator`, `eval/robocasa_hexashell/pi_agent` |
| Frozen 100 Target OOD cases | `eval/robocasa_hexashell/data/ood_cases_100.json` |
| Profile template | `eval/robocasa_hexashell/profile.example.json` |
| Launcher | `scripts/run_robocoder-27b_robocasa.sh` |

## Setup

```bash
git submodule update --init --recursive 3rd_party/robocasa
cp eval/robocasa_hexashell/profile.example.json eval/robocasa_hexashell/profile.local.json
```

Start a local SAM3 server (default `http://127.0.0.1:18300`) and an OpenAI-compatible endpoint serving [`BinceQu/robocoder-27b`](https://huggingface.co/BinceQu/robocoder-27b), then configure `profile.local.json` (including `robocasa_assets_dir`).

## Run

```bash
# Dry-run selection check
bash scripts/run_robocoder-27b_robocasa.sh --tasks CloseBlenderLid CloseFridge --dry-run

# Run tasks in parallel across GPUs
bash scripts/run_robocoder-27b_robocasa.sh   --profile eval/robocasa_hexashell/profile.local.json   --tasks all --gpus 0 1 2 3 --workers 4
```
