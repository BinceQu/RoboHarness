"""Pure projective-geometry helpers (zero simulator access)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def pixel_to_world(cam_obs: Dict[str, Any], u: float, v: float) -> Optional[List[float]]:
    """Back-project raw pixel (u=col, v=row) using metric depth + OpenCV K + T_wc."""
    depth = np.asarray(cam_obs["depth"], dtype=np.float64)
    K = np.asarray(cam_obs["K"], dtype=np.float64)
    T_wc = np.asarray(cam_obs["T_wc"], dtype=np.float64)
    H, W = depth.shape
    ui = int(np.clip(round(u), 0, W - 1))
    vi = int(np.clip(round(v), 0, H - 1))
    z = float(depth[vi, ui])
    if not np.isfinite(z) or z <= 0.02 or z > 15.0:
        return None
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    pc = np.array([(ui - cx) * z / fx, (vi - cy) * z / fy, z, 1.0], dtype=np.float64)
    pw = (T_wc @ pc)[:3]
    return [float(x) for x in pw]


def world_to_pixel(cam_obs: Dict[str, Any], pw: Sequence[float]) -> Optional[Tuple[float, float, float]]:
    """Project a 3D world point (x, y, z) into camera pixel (u, v, depth_m)."""
    K = np.asarray(cam_obs["K"], dtype=np.float64)
    T_wc = np.asarray(cam_obs["T_wc"], dtype=np.float64)
    T_cw = np.linalg.inv(T_wc)
    p4 = np.array([float(pw[0]), float(pw[1]), float(pw[2]), 1.0], dtype=np.float64)
    pc = (T_cw @ p4)[:3]
    if pc[2] <= 1e-4:
        return None
    u = K[0, 0] * (pc[0] / pc[2]) + K[0, 2]
    v = K[1, 1] * (pc[1] / pc[2]) + K[1, 2]
    return float(u), float(v), float(pc[2])


def depth_to_world_grid(cam_obs: Dict[str, Any]) -> np.ndarray:
    """Convert an HxW metric depth map to an HxWx3 world XYZ array."""
    depth = np.asarray(cam_obs["depth"], dtype=np.float64)
    K = np.asarray(cam_obs["K"], dtype=np.float64)
    T_wc = np.asarray(cam_obs["T_wc"], dtype=np.float64)
    H, W = depth.shape
    us, vs = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    pts_c = np.stack([(us - cx) * depth / fx, (vs - cy) * depth / fy, depth], axis=-1)
    return pts_c @ T_wc[:3, :3].T + T_wc[:3, 3]
