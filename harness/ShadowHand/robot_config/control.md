# ShadowHand Control & Transport Contract

## Action vector

Every control step accepts an absolute position vector of length `action_dim`
matching `robot_config/body.json` (`action_names` order):

- **Single Right Shadow Hand (`26 DoF`)**:
  - `[0..5]`: 6-DoF world-aligned wrist servo (`R_A_bx, R_A_by, R_A_bz` in metres;
    `R_A_brx, R_A_bry, R_A_brz` in radians).
  - `[6..25]`: 20 Shadow Hand actuators (`WRJ2, WRJ1, THJ5..1, FFJ4/3/0, MFJ4/3/0,
    RFJ4/3/0, LFJ5/4/3/0`) in radians (clamped to `action_low..action_high`).
- **Bimanual Shadow Hand (`52 DoF`, e.g. `robopianist_fur_elise`)**:
  - Left hand (`L_`) 26 DoF followed by Right hand (`R_`) 26 DoF.

## Important mechanical coupling

- `FFJ0`, `MFJ0`, `RFJ0`, and `LFJ0` actuate coupled tendons that bend PIP (`J2`)
  and DIP (`J1`) together (range `0.0 .. 3.14 rad`).
- `THJ5..1` give full 5-DoF thumb opposition; verify fingertip locations using
  forward kinematics on `robot_config/robot_only.xml` rather than guessing joint signs.
- Always interpolate smoothly between waypoints via `execute_trajectory` or
  `RobotClient.step_sequence()` to avoid violent contact impulses.

## Transport

`robot_config/robot_sdk/client.py` speaks JSON-RPC over the episode-local
`AF_UNIX` socket recorded in `.runtime/session.json`. Read-only calls
(`get_robot_spec`, `get_obs`) do not advance simulation steps; `step` and
`step_sequence` advance the physics budget; `finish` concludes the episode and
triggers the external physics verifier.
