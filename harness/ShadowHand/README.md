# ShadowHand — Minimal Dexterous Coding Workspace

Editable, minimal-encapsulation RoboHarness workspace for the **Shadow Dexterous
Hand** (single-hand 26-DoF or bimanual 52-DoF). No high-level manipulation
primitives, task planners, or oracle object states are preinstalled.

The evaluator exports only pure robot kinematics (`robot_config/robot_only.xml`),
active joint/actuator specs (`robot_config/body.json`), proprioception, calibrated
RGB-D cameras, and low-level joint/trajectory execution via AF_UNIX RPC.

## Flagship tasks in this harness

| Task ID | Configuration | DoF | Prompt |
| --- | --- | --- | --- |
| `robopianist_fur_elise` | Dual Shadow Hand (Left + Right) | 52 | [`../../prompt/ShadowHand/robopianist_fur_elise.txt`](../../prompt/ShadowHand/robopianist_fur_elise.txt) |
| `calligraphy_brush_yong` | Single Right Shadow Hand | 26 | [`../../prompt/ShadowHand/calligraphy_brush_yong.txt`](../../prompt/ShadowHand/calligraphy_brush_yong.txt) |
| `table_edge_card_slide_pinch` | Single Right Shadow Hand | 26 | [`../../prompt/ShadowHand/table_edge_card_slide_pinch.txt`](../../prompt/ShadowHand/table_edge_card_slide_pinch.txt) |

## Quickstart

```bash
bash setup.sh
.venv/bin/python tools/read_proprioception.py
.venv/bin/python tools/capture_cameras.py '{}'
.venv/bin/python tools/joint_command.py --schema
```

To stage or serve a live episode from the repository root:

```bash
python3 -m eval.dex.server stage --task calligraphy_brush_yong --workspace /tmp/ws_yong
python3 -m eval.dex.server serve --task calligraphy_brush_yong --workspace /tmp/ws_yong
```

## Layout

| Path | Purpose |
| --- | --- |
| `AGENTS.md` | Shadow Hand workspace contract and zero-oracle boundary |
| `TASK.md` | Natural-language task instruction and step budget (staged per episode) |
| `robot_config/` | `body.json`, `control.md`, episode `robot_only.xml`, and `robot_sdk/` (`client.py`, `geometry.py`) |
| `tools/` | 6 minimal pure-I/O CLI tools (`--schema` works offline) |
| `skills/baseline.md` | Concise Shadow Hand hardware & operating notes |
| `scripts/` | Agent-authored kinematics, perception, and closed-loop control (`ctrl.py`) |
| `perception/` | Sequence-bound RGB-D frames, `cameras.json`, and `state.json` |
| `tool_call_history/` | Per-call CLI receipts |
