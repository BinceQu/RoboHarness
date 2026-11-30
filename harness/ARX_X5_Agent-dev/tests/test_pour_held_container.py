"""Plan-mode checks of the wrist-roll pour (geometry + real X5 IK; no simulator).

The joint/pose pair is a measured right-arm state from a pour_balls_into_vase episode (2026-11-07): a
side-gripped cup held upright with horizontal fingers pointing +y.
"""
import math
import unittest

import numpy as np

from tools.pour_held_container import pour_held_container
from tools.util.pour_geometry import lip_fixed_schedule, rotate_about

Q = [0.49973, 1.68257, 0.65335, 1.02688, 0.50010, -0.00206]
POSE = [0.16069, -0.16502, 0.94656, 0.70713, -0.00185, -0.00040, 0.70708]
PINCH = np.array(POSE[:3]) + [0.0, 0.12, 0.0]
MOUTH = PINCH + [0.001, 0.0, 0.031]
BOTTOM = PINCH + [0.001, 0.0, -0.034]


class _World:
    def __init__(self):
        self.actions = []

    def eef_pose_list(self, arm):
        return list(POSE)

    def arm_qpos_list(self, arm):
        return list(Q)

    def gripper_qpos_list(self, arm):
        return [0.54]

    def gripper_command_latch(self, arm):
        return 0.0

    def hold_action(self):
        return {"hold": True}

    def make_joint_action(self, **kw):
        self.actions.append(kw)
        return kw


class _Ctx:
    def __init__(self):
        self.world = _World()
        self.result = None

    def set_result(self, result):
        self.result = result


def _run(**kw):
    ctx = _Ctx()
    args = dict(arm="right", target_xy=[0.218, -0.045], target_rim_z=0.911, target_radius_m=0.030,
                mouth_world=MOUTH.tolist(), bottom_world=BOTTOM.tolist(), session_id="s")
    args.update(kw)
    list(pour_held_container(ctx, **args))
    return ctx.result


class LipFixedScheduleTest(unittest.TestCase):
    def test_lip_stays_on_goal_and_container_clears_rim(self):
        plan = lip_fixed_schedule(PINCH, [0, 1, 0], MOUTH, BOTTOM, [0.218, -0.045], 0.911, radius_m=0.032,
                                  tilt_deg=125, direction=1, clearance_m=0.005, lead_m=0.022, slow_from_deg=75)
        lip0 = MOUTH + [0.032, 0, 0] - PINCH
        for angle, pinch in plan["schedule"]:
            lip = pinch + rotate_about([0, 1, 0], angle, lip0)
            self.assertAlmostEqual(lip[0], 0.196, places=4)
            self.assertAlmostEqual(lip[1], -0.045, places=4)
        self.assertGreaterEqual(min(plan["lip_heights_above_rim_m"]), 0.005 - 1e-6)
        self.assertAlmostEqual(plan["lip_heights_above_rim_m"][-1], 0.005, places=3)
        angles = [a for a, _ in plan["schedule"]]
        self.assertAlmostEqual(angles[-1], 125.0)
        self.assertTrue(all(b - a <= 1.0 + 1e-9 for a, b in zip(angles, angles[1:]) if a >= 75))

    def test_negative_direction_mirrors(self):
        plan = lip_fixed_schedule(PINCH, [0, 1, 0], MOUTH, BOTTOM, [0.218, -0.045], 0.911, radius_m=0.032,
                                  tilt_deg=120, direction=-1, clearance_m=0.005, lead_m=0.02)
        self.assertEqual(plan["tip_direction_world"].round(6).tolist(), [-1.0, 0.0, 0.0])
        self.assertAlmostEqual(plan["lip_goal_xy"][0], 0.238)


class PourToolPlanTest(unittest.TestCase):
    def test_plan_is_reachable_and_moves_nothing(self):
        result = _run(direction=1)
        self.assertIsNone(result["error"], result)
        self.assertEqual(result["action_steps"], 0)
        plan = result["plan"]
        self.assertEqual(plan["lip_goal_xy"], [0.196, -0.045])
        self.assertEqual(plan["tip_direction_world"], [1.0, 0.0, 0.0])
        self.assertGreater(plan["roll_steps"], 60)

    def test_refuses_fingers_down(self):
        global POSE
        saved = POSE
        half = math.radians(90) / 2
        POSE = POSE[:3] + [math.cos(half), 0.0, math.sin(half), 0.0]   # fingers turned to point down
        try:
            result = _run()
        finally:
            POSE = saved
        self.assertIn("side grasp", result["error"])

    def test_rejects_mouth_below_pinch(self):
        result = _run(mouth_world=(PINCH - [0, 0, 0.02]).tolist())
        self.assertIn("not above the pinch", result["error"])


if __name__ == "__main__":
    unittest.main()
