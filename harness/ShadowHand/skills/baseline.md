# ShadowHand Baseline Operating Notes

1. **Inspect before moving**: run `tools/read_proprioception.py` and
   `tools/capture_cameras.py '{}'` first, then visually inspect the saved RGB PNGs.
2. **Use local kinematics (`robot_only.xml`)**: load `robot_config/robot_only.xml`
   with `mujoco` inside your own `scripts/ctrl.py` to verify fingertip site
   positions (`*tip_TH`, `*tip_FF`, `*tip_MF`, `*tip_RF`, `*tip_LF`), wrist pose,
   and numerical Jacobians before commanding contact.
3. **Respect coupled tendons**: `FFJ0/MFJ0/RFJ0/LFJ0` bend both PIP and DIP
   together. Use smooth cosine or cubic interpolation across `10–60` control steps
   to prevent elastic rebound or table clipping.
4. **Closed-loop visual checks**: after each phase (pre-grasp, contact, stroke,
   key strike, lift), re-capture cameras or zoom in (`tools/zoom_image.py`) and
   verify physical contact rather than assuming open-loop success.
5. **Conclude cleanly**: call `robot.finish(summary)` when the goal is verified.
