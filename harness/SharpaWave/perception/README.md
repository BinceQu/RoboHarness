# Perception snapshots

Updated at episode launch and after each observation/control step:
- `exteroception/<cam>_rgb.png`: raw RGB frames
- `exteroception/<cam>_depth.npy`: float32 metric depth (metres)
- `exteroception/cameras.json`: OpenCV `K` (3x3) and `T_wc` (4x4)
- `proprioception/state.json`: measured robot joints, actuator `ctrl`, and fingertip/palm sites
