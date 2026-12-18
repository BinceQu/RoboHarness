# SharpaWave Baseline Operating Notes

1. **Inspect before moving**: run `tools/read_proprioception.py` and
   `tools/capture_cameras.py '{}'` first, then visually inspect the saved RGB PNGs.
2. **Use `*_fingertip_collision` for contact kinematics**: load
   `robot_config/robot_only.xml` with `mujoco` inside your own `scripts/ctrl.py`
   and compute FK/Jacobians on the actual `*_fingertip_collision` geoms rather
   than raw `tip_*` sites (`14–22 mm` offset).
3. **Separate support from actuation**: for single-hand bottle unscrewing, keep
   palm + `middle/ring/pinky` braced steadily against the bottle body while
   `thumb + index` perform flush opposing tangential ratcheting without clipping.
4. **Maintain palm cradle during in-hand gaiting**: on fixed-wrist palm-up tasks,
   keep outer fingers cupped as safety rails while alternating tangential pushes
   with smooth phase transitions so neither object escapes the palm.
5. **Closed-loop visual checks & clean finish**: re-capture or zoom in
   (`tools/zoom_image.py`) between phases and call `robot.finish(summary)` once
   verified.
