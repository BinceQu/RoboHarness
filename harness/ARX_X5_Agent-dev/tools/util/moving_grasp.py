"""Grasp geometry from one head RGB-D capture around a click: jaw direction, centre, depth.

Used by grasp_moving_object so a click on an object's top (or a container's rim) does not
need hand-tuned yaw and depth: a 2 cm grasp on a basket rim landed on its outer lip and a
3 cm one on a 6 cm cup would put the fingertips into the belt (11-07 live runs).
"""

from __future__ import annotations

import math

import numpy as np

from tools.util.geometry import OPTICAL_TO_USD_AXES

PATCH_M = 0.06            # object top considered within this radius of the click
ABOVE_CLICK_M = 0.02      # a click lands up to this far below the top it is on
TOP_BAND_M = 0.012        # points this close to the local top belong to the top surface / ridge
SUPPORT_RING_M = (0.05, 0.09)
GRASP_DEPTH_M = 0.035     # grasp centre below the top when the object is tall enough
FINGERTIP_BELOW_M = 0.038 # fingertips below the grasp centre (fingers down)
FINGERTIP_CLEAR_M = 0.007 # fingertips stay this far above the support around the object
JAW_OPEN_M = 0.085


def world_cloud(snapshot, stride: int = 1) -> np.ndarray:
    depth = np.asarray(snapshot.depth, dtype=np.float64)
    if depth.ndim == 3:
        depth = depth[..., 0]
    depth = depth[::stride, ::stride]
    k = np.asarray(snapshot.intrinsic_matrix, dtype=np.float64).reshape(3, 3)
    transform = np.asarray(snapshot.extrinsic_matrix, dtype=np.float64).reshape(4, 4)
    rows, cols = np.indices(depth.shape) * stride
    valid = np.isfinite(depth) & (depth > 0)
    d = depth[valid]
    optical = np.stack([(cols[valid] - k[0, 2]) * d / k[0, 0], (rows[valid] - k[1, 2]) * d / k[1, 1], d], axis=1)
    return (optical * OPTICAL_TO_USD_AXES) @ transform[:3, :3].T + transform[:3, 3]


def grasp_from_cloud(cloud: np.ndarray, click: np.ndarray, yaw_deg: float | None = None,
                     depth_m: float | None = None) -> dict:
    """Jaw yaw (deg, 0 = jaws along world y), grasp centre and diagnostics for a fingers-down grasp."""
    click = np.asarray(click, dtype=np.float64)
    horizontal = np.hypot(cloud[:, 0] - click[0], cloud[:, 1] - click[1])
    # The click is on the object's top: anything well above it (an arm, a handle arching over) is not.
    patch = cloud[(horizontal <= PATCH_M) & (cloud[:, 2] > click[2] - 0.25) & (cloud[:, 2] <= click[2] + ABOVE_CLICK_M)]
    ring = cloud[(horizontal >= SUPPORT_RING_M[0]) & (horizontal <= SUPPORT_RING_M[1])]
    if len(patch) < 30:
        raise ValueError("too few depth points around the click (hidden or off the object)")
    top = float(np.percentile(patch[np.hypot(patch[:, 0] - click[0], patch[:, 1] - click[1]) <= 0.02, 2], 95))
    # Only the part of the top band connected to the click: a neighbour's top must not pull the centre.
    band = patch[patch[:, 2] >= top - TOP_BAND_M]
    near = band[np.hypot(band[:, 0] - click[0], band[:, 1] - click[1]) <= 0.035]
    if len(near) < 10:
        near = band
    support = float(np.percentile(ring[:, 2], 5)) if len(ring) >= 30 else float(np.min(patch[:, 2]))
    if yaw_deg is None:
        # Jaws across the narrow side of the top surface (a rim's ridge runs along its wall).
        xy = band[:, :2] - band[:, :2].mean(axis=0)
        if len(xy) >= 10 and np.ptp(xy[:, 0]) + np.ptp(xy[:, 1]) > 0.01:
            values, vectors = np.linalg.eigh(np.cov(xy.T))
            minor = vectors[:, int(np.argmin(values))]
        else:
            minor = np.array([0.0, 1.0])
        # yaw rotates the jaw axis (world y at yaw 0) to minor: jaw = (-sin yaw, cos yaw).
        yaw_deg = math.degrees(math.atan2(-minor[0], minor[1]))
        yaw_deg = (yaw_deg + 90.0) % 180.0 - 90.0
    jaw = np.array([-math.sin(math.radians(yaw_deg)), math.cos(math.radians(yaw_deg))])
    along = np.array([jaw[1], -jaw[0]])
    rel = near[:, :2] - click[:2]
    strip = near[np.abs(rel @ along) <= 0.015]
    if len(strip) < 5:
        strip = near
    across = (strip[:, :2] - click[:2]) @ jaw
    width = float(np.ptp(across)) if len(across) else 0.0
    centre_shift = float((across.max() + across.min()) / 2.0) if len(across) else 0.0
    centre_xy = click[:2] + jaw * centre_shift
    if depth_m is None:
        # Fingertips stay above the support; on a low object the lower part of the pads still pinches it
        # (the grasp centre may then sit at or above the object's top).
        lowest_centre = support + FINGERTIP_BELOW_M + FINGERTIP_CLEAR_M
        centre_z = max(top - GRASP_DEPTH_M, lowest_centre)
        depth_m = top - centre_z
    else:
        centre_z = top - float(depth_m)
    return {"yaw_deg": round(float(yaw_deg), 1), "centre": np.array([centre_xy[0], centre_xy[1], centre_z]),
            "top_z": round(top, 4), "support_z": round(support, 4), "depth_m": round(float(depth_m), 4),
            "width_across_jaws_m": round(width, 4), "centre_shift_m": round(centre_shift, 4),
            "fits_jaws": bool(width <= JAW_OPEN_M)}
