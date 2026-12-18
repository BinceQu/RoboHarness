# Dexterous Evaluator Bridge (`eval/dex`)

Lightweight zero-oracle MuJoCo evaluator bridge for the 5 flagship dexterous
manipulation tasks split strictly by robot embodiment:

| Task ID | Harness | Embodiment & DoF |
| --- | --- | --- |
| `robopianist_fur_elise` | [`harness/ShadowHand`](../../harness/ShadowHand) | Dual Shadow Hand (52 DoF) |
| `calligraphy_brush_yong` | [`harness/ShadowHand`](../../harness/ShadowHand) | Single Right Shadow Hand (26 DoF) |
| `table_edge_card_slide_pinch` | [`harness/ShadowHand`](../../harness/ShadowHand) | Single Right Shadow Hand (26 DoF) |
| `single_hand_bottle_unscrew` | [`harness/SharpaWave`](../../harness/SharpaWave) | Single Right Sharpa Wave (28 DoF) |
| `inhand_baoding_walnuts` | [`harness/SharpaWave`](../../harness/SharpaWave) | Single Right Sharpa Wave, fixed wrist (22 DoF) |

## Configuration

Set `ROBOCODER_ROOT` to your local simulation asset checkout (defaults to a
sibling `../RoboCoder` directory if present):

```bash
export ROBOCODER_ROOT=/path/to/RoboCoder
export MUJOCO_GL=egl
```

## CLI Usage

```bash
# List all 5 flagship tasks
python3 -m eval.dex.server list

# Stage an isolated zero-oracle episode workspace (clones ShadowHand or SharpaWave)
python3 -m eval.dex.server stage --task calligraphy_brush_yong --workspace /tmp/ws_yong

# Serve a live AF_UNIX episode for any Coding Agent
python3 -m eval.dex.server serve --task calligraphy_brush_yong --workspace /tmp/ws_yong

# Evaluate an agent-authored control script against the strict physics verifier
python3 -m eval.dex.server eval --task calligraphy_brush_yong --script /path/to/ctrl.py
```
