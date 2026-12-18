# SharpaWave — Minimal Dexterous Coding Workspace

Editable, minimal-encapsulation RoboHarness workspace for the **Sharpa Wave
22-DoF Dexterous Hand** (fixed-wrist 22-DoF or wrist-mounted 28-DoF). No
high-level manipulation primitives, task planners, or oracle object states are
preinstalled.

The evaluator exports only pure robot kinematics (`robot_config/robot_only.xml`),
active joint/actuator specs (`robot_config/body.json`), proprioception, calibrated
RGB-D cameras, and low-level joint/trajectory execution via AF_UNIX RPC.

## Flagship tasks in this harness

| Task ID | Configuration | DoF | Prompt |
| --- | --- | --- | --- |
| `single_hand_bottle_unscrew` | Single Right Sharpa Wave (6-DoF wrist + 22 fingers) | 28 | [`../../prompt/SharpaWave/single_hand_bottle_unscrew.txt`](../../prompt/SharpaWave/single_hand_bottle_unscrew.txt) |
| `inhand_baoding_walnuts` | Single Right Sharpa Wave (fixed palm-up wrist) | 22 | [`../../prompt/SharpaWave/inhand_baoding_walnuts.txt`](../../prompt/SharpaWave/inhand_baoding_walnuts.txt) |

## Quickstart

```bash
bash setup.sh
.venv/bin/python tools/read_proprioception.py
.venv/bin/python tools/capture_cameras.py '{}'
.venv/bin/python tools/joint_command.py --schema
```

To stage or serve a live episode from the repository root:

```bash
python3 -m eval.dex.server stage --task single_hand_bottle_unscrew --workspace /tmp/ws_bottle
python3 -m eval.dex.server serve --task single_hand_bottle_unscrew --workspace /tmp/ws_bottle
```

## Layout

| Path | Purpose |
| --- | --- |
| `AGENTS.md` | Sharpa Wave workspace contract and zero-oracle boundary |
| `TASK.md` | Natural-language task instruction and step budget (staged per episode) |
| `robot_config/` | `body.json`, `control.md`, episode `robot_only.xml`, and `robot_sdk/` (`client.py`, `geometry.py`) |
| `tools/` | 6 minimal pure-I/O CLI tools (`--schema` works offline) |
| `skills/baseline.md` | Concise Sharpa Wave hardware & operating notes |
| `scripts/` | Agent-authored kinematics, perception, and closed-loop control (`ctrl.py`) |
| `perception/` | Sequence-bound RGB-D frames, `cameras.json`, and `state.json` |
| `tool_call_history/` | Per-call CLI receipts |
