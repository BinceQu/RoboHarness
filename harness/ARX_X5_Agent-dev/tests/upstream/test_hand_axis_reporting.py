"""Hand-frame reporting checks without a simulator."""

from copy import deepcopy
from math import sqrt
from types import SimpleNamespace
import unittest

from tools.util.compact import compact
from tools.util.motion_common import _save_pose_plan, hand_axes_world, turned_pose


HOME = [0.3, -0.35, 0.92, sqrt(0.5), 0.0, 0.0, sqrt(0.5)]
DOWN = [0.34, -0.10, 0.92, 0.707, -0.0142, 0.7069, 0.0145]


class HandAxisReportingTest(unittest.TestCase):
    def save_plan(self, waypoints):
        records = []

        def save(session_id, record):
            records.append(deepcopy(record))
            return {**record, "plan_id": "plan_1", "plan_record_path": "plan.json",
                    "integrity": {"digest": "signed"}}

        world = SimpleNamespace(
            episode_id=lambda: "ep", motion_epoch=lambda: 0,
            eef_pose_list=lambda side: list(HOME),
            arm_qpos_list=lambda side: [0.0] * 6,
        )
        snapshot = SimpleNamespace(
            image_id="img_1", episode_id="ep", integrity_digest="capture",
            sequence=0, session_id="session",
        )
        result = _save_pose_plan(
            SimpleNamespace(world=world, plans=SimpleNamespace(save=save)),
            tool_name="plan_grasp_point_filter_rgbd_lite", snapshot=snapshot,
            arm="right", waypoints=waypoints, parameters={},
        )
        return result, records[0]

    def test_home_fingers_are_horizontal_not_local_z(self):
        self.assertEqual(hand_axes_world(HOME),
                         {"fingers": [0.0, 1.0, 0.0], "jaw": [-1.0, 0.0, 0.0]})

    def test_reviewed_grasp_pose_has_downward_local_x(self):
        self.assertEqual(hand_axes_world(DOWN),
                         {"fingers": [0.0, 0.0, -1.0], "jaw": [-0.04, 1.0, 0.0]})

    def test_forward_tilt_is_incremental_not_an_absolute_direction(self):
        for angle, expected in [(90, [0.0, 0.0, 1.0]), (-90, [0.0, 0.0, -1.0])]:
            with self.subTest(angle=angle):
                result = turned_pose(HOME, tilt_deg=angle, tilt_toward="forward")
                self.assertEqual(hand_axes_world(result)["fingers"], expected)
                self.assertEqual(list(result[:3]), HOME[:3])

    def test_positive_tilt_from_down_uses_world_direction_for_both_input_forms(self):
        down = turned_pose(HOME, tilt_deg=-90, tilt_toward="forward")
        for name, vector in [("forward", [0, 1]), ("back", [0, -1]),
                             ("left", [-1, 0]), ("right", [1, 0])]:
            for direction in (name, [v * 2 for v in vector]):
                with self.subTest(direction=direction):
                    result = turned_pose(down, tilt_deg=90, tilt_toward=direction)
                    self.assertEqual(hand_axes_world(result)["fingers"], vector + [0.0])

    def test_plan_reports_signed_endpoint_not_start_or_ideal_pose(self):
        waypoints = [{"pose": list(HOME)}, {"pose": list(DOWN), "ideal_pose": list(HOME)}]
        original = deepcopy(waypoints)
        result, record = self.save_plan(waypoints)
        self.assertEqual(result["planned_eef_pose"], DOWN)
        self.assertEqual(result["planned_hand_axes_world"], hand_axes_world(DOWN))
        self.assertNotIn("hand_axes_world", result)
        self.assertEqual(record["waypoints"], original)
        self.assertEqual(waypoints, original)

    def test_compact_keeps_planned_and_observed_directions_distinct(self):
        plan, _ = self.save_plan([{"pose": list(DOWN)}])
        printed = compact(plan)
        self.assertEqual(printed["planned_hand_axes_world"], hand_axes_world(DOWN))
        self.assertEqual(printed["planned_eef_pose"], DOWN)
        observed = compact({
            "tool": "exec_plan_pose", "error": "blocked",
            "observed_eef_pose": list(HOME), "hand_axes_world": hand_axes_world(HOME),
            "segments_executed": [{"target_pose": list(DOWN)}],
        })
        self.assertEqual(observed["observed_eef_pose"], [round(v, 4) for v in HOME])
        self.assertEqual(observed["hand_axes_world"], hand_axes_world(HOME))
        self.assertEqual(observed["error"], "blocked")
        self.assertNotIn("segments_executed", observed)

    def test_empty_plan_does_not_invent_a_direction(self):
        result, _ = self.save_plan([])
        printed = compact(result)
        self.assertNotIn("planned_eef_pose", printed)
        self.assertNotIn("planned_hand_axes_world", printed)

    def test_plan_receipt_names_execution_step_without_mutating_signed_plan(self):
        result, record = self.save_plan([{"pose": list(DOWN)}])
        printed = compact(result)
        self.assertEqual(printed["plan_status"], "ready_not_executed")
        self.assertIn("tools/exec_plan_pose.py", printed["next_step"])
        self.assertIn("plan_1", printed["next_step"])
        self.assertIn("has not moved", printed["next_step"])
        self.assertNotIn("plan_status", record)
        self.assertNotIn("next_step", record)


if __name__ == "__main__":
    unittest.main()
