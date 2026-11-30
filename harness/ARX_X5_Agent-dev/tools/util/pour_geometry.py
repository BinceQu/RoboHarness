"""Geometry of a wrist-roll pour: a container gripped with horizontal fingers turns about the finger axis.

Joint 6 of the X5 turns the hand about its finger axis, which passes through the point between the finger
pads (the pinch). A container gripped across its body therefore tips sideways about a horizontal line
through itself; lip_fixed_schedule moves that line during the roll so the pouring lip stays put over the
target. All points are robodojo_env world metres.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

RING_POINTS = 24


def rotate_about(axis: Any, angle_deg: float, vector: Any) -> np.ndarray:
    """Rodrigues rotation of `vector` about the unit `axis` by a right-handed angle."""
    k = np.asarray(axis, dtype=np.float64)
    k = k / np.linalg.norm(k)
    v = np.asarray(vector, dtype=np.float64)
    a = math.radians(float(angle_deg))
    return v * math.cos(a) + np.cross(k, v) * math.sin(a) + k * float(np.dot(k, v)) * (1.0 - math.cos(a))


def container_rings(mouth: np.ndarray, bottom: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray]:
    """Points on the mouth rim and on the bottom edge of a cylinder from bottom to mouth."""
    up = mouth - bottom
    up = up / np.linalg.norm(up)
    a = np.cross(up, [1.0, 0.0, 0.0])
    if np.linalg.norm(a) < 0.1:
        a = np.cross(up, [0.0, 1.0, 0.0])
    a /= np.linalg.norm(a)
    b = np.cross(up, a)
    t = np.linspace(0.0, 2 * math.pi, RING_POINTS, endpoint=False)
    ring = radius * (np.outer(np.cos(t), a) + np.outer(np.sin(t), b))
    return mouth + ring, bottom + ring


def lip_fixed_schedule(pinch: Any, finger_axis: Any, mouth: Any, bottom: Any, target_xy: Any, target_rim_z: float, *,
                       radius_m: float, tilt_deg: float, direction: int, clearance_m: float, lead_m: float = 0.01,
                       step_deg: float = 2.5, slow_from_deg: float | None = None,
                       slow_step_deg: float = 1.0, body_radius_m: float | None = None,
                       body_height_m: float | None = None) -> dict[str, Any]:
    """Pinch positions for a roll that keeps the pouring lip over the target the whole time.

    The lip is the mouth-rim point on the tipping side. Its xy stays at target_xy moved lead_m back against
    the tipping direction (contents leave the lip moving forward); its height follows the lowest container
    point, which is kept clearance_m above target_rim_z at every angle, so the container comes down onto the
    rim as it tips (11-07: with the pinch fixed the lip swept 3 cm across a 6 cm vase mouth while balls
    left it, and 2 of 7 bounced off the rim). Returns [(roll_deg, pinch_xyz), ...] from 0 to the final roll,
    step_deg apart up to slow_from_deg and slow_step_deg apart after it (contents that start sliding from
    rest leave the lip slower).
    """
    p = np.asarray(pinch, dtype=np.float64)
    f = np.asarray(finger_axis, dtype=np.float64)
    f = f / np.linalg.norm(f)
    m = np.asarray(mouth, dtype=np.float64)
    b = np.asarray(bottom, dtype=np.float64)
    sign = 1.0 if direction > 0 else -1.0
    tip = np.cross(f, [0.0, 0.0, 1.0]) * sign
    tip[2] = 0.0
    tip /= np.linalg.norm(tip)
    rim, base = container_rings(m, b, float(radius_m))
    rings = [rim, base]
    if body_radius_m is not None:
        # A bottle: a wide body (body_radius_m, up to body_height_m above the bottom) under a narrow neck.
        # 11-08 pour_by_language: modelling it with the mouth radius let the body scrape and push low bowls.
        axis = (m - b) / np.linalg.norm(m - b)
        height = float(np.linalg.norm(m - b)) if body_height_m is None else min(float(body_height_m),
                                                                                  float(np.linalg.norm(m - b)))
        shoulder, base = container_rings(b + axis * height, b, float(body_radius_m))
        rings = [rim, shoulder, base]
    points = np.vstack(rings) - p
    lip0 = m + float(radius_m) * tip - p
    goal = np.asarray(target_xy, dtype=np.float64)[:2] - float(lead_m) * tip[:2]
    total = float(tilt_deg)
    knee = total if slow_from_deg is None else min(max(float(slow_from_deg), 0.0), total)
    n_fast = int(math.ceil(knee / float(step_deg))) if knee > 0 else 0
    n_slow = int(math.ceil((total - knee) / float(slow_step_deg))) if total > knee else 0
    angles = [knee * i / n_fast for i in range(n_fast + 1)] if n_fast else [0.0]
    angles += [knee + (total - knee) * i / n_slow for i in range(1, n_slow + 1)]
    schedule = []
    for unsigned in angles:
        angle = sign * unsigned
        lip = rotate_about(f, angle, lip0)
        low = min(rotate_about(f, angle, q)[2] for q in points)
        schedule.append((angle, np.array([goal[0] - lip[0], goal[1] - lip[1],
                                          float(target_rim_z) + float(clearance_m) - low])))
    return {"schedule": schedule, "tip_direction_world": tip, "lip_goal_xy": goal,
            "lip_heights_above_rim_m": [float(s[1][2] + rotate_about(f, s[0], lip0)[2] - float(target_rim_z))
                                        for s in schedule]}
