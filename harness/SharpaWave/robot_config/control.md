# SharpaWave Control & Transport Contract

## Action vector

Every control step accepts an absolute position vector of length `action_dim`
matching `robot_config/body.json` (`action_names` order):

- **Fixed Palm-Up Right Sharpa Wave (`22 DoF`, e.g. `inhand_baoding_walnuts`)**:
  - `[0..21]`: 22 independent finger joint targets in radians (zero wrist motion).
- **Wrist-Mounted Right Sharpa Wave (`28 DoF`, e.g. `single_hand_bottle_unscrew`)**:
  - `[0..5]`: 6-DoF world-aligned wrist servo (`R_A_bx, R_A_by, R_A_bz` in metres;
    `R_A_brx, R_A_bry, R_A_brz` in radians).
  - `[6..27]`: 22 independent finger joint targets in radians.

## Important hardware geometry

- All 22 finger DoFs (including `PIP` and `DIP` on every finger and `pinky_CMC`)
  are independently controlled.
- Tactile distal contact occurs on `*_fingertip_collision` capsules, which sit
  `14–22 mm` offset from `tip_*` site frames. Query `data.geom_xpos` for
  `*_fingertip_collision` on `robot_config/robot_only.xml` when computing contact
  poses to avoid penetration or air-pinching.
- Interpolate trajectories smoothly over `10–50` steps when approaching,
  ratcheting, or gaiting objects so friction contacts remain stable.

## Transport

`robot_config/robot_sdk/client.py` speaks JSON-RPC over the episode-local
`AF_UNIX` socket recorded in `.runtime/session.json`. Read-only calls do not
advance physics; `step` and `step_sequence` advance the episode budget; `finish`
ends the episode and triggers the external physics verifier.
