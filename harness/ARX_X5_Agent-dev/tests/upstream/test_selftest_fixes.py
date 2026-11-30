"""Unit checks for the 11-01 self-test fixes (no simulator needed)."""
import types
import unittest

from tools.plan_grasp_point_filter_rgbd_lite import _failure_advice
from tools.util import perception


class _World:
    def __init__(self, latches, episode="ep"):
        self.latches, self.episode = latches, episode

    def gripper_command_latch(self, arm):
        return self.latches.get(arm)

    def episode_id(self):
        return self.episode


class FailureAdviceTest(unittest.TestCase):
    def test_table_click_named_first_and_holding_hand_kept_closed(self):
        ctx = types.SimpleNamespace(world=_World({"right": 0.0}))
        advice = _failure_advice(ctx, "geometry=no_collision_free_candidate", "left", click_z=0.7655)
        self.assertTrue(advice.startswith("The click hits the table"))
        self.assertNotIn("open it first", advice)  # the right hand holds the pen holder

    def test_planned_arm_closed_must_open(self):
        ctx = types.SimpleNamespace(world=_World({"left": 0.0}))
        self.assertIn("left gripper is closed; planning assumes an open gripper",
                      _failure_advice(ctx, "surface_missing", "left", click_z=0.82))

    def test_any_arm_suggests_the_free_hand(self):
        ctx = types.SimpleNamespace(world=_World({"right": 0.0}))
        self.assertIn("plan_arm=left", _failure_advice(ctx, "final_ik", "any", click_z=0.82))


class TiltOptionTest(unittest.TestCase):
    def test_out_of_range_tilt_is_refused(self):
        from tools.util.x5_grasp_planner import plan_x5_grasp_point_filter_rgbd_lite
        with self.assertRaises(ValueError):
            plan_x5_grasp_point_filter_rgbd_lite(snapshot=None, u=500, v=500, max_tilt_deg=60)

    def test_reach_failure_mentions_tilt(self):
        ctx = types.SimpleNamespace(world=_World({}))
        self.assertIn("tilted approach was tried", _failure_advice(ctx, "failures={'safe_ik': 75}", "any", click_z=0.85))


class UnchangedCaptureTest(unittest.TestCase):
    def _runtime(self, snap_sequence, episode="ep"):
        snap = types.SimpleNamespace(image_id="img_000004", sequence=snap_sequence, episode_id="ep")
        snapshots = types.SimpleNamespace(latest=lambda role, session_id: snap)
        return types.SimpleNamespace(snapshots=snapshots, session_id="s", world=_World({}, episode))

    def test_reuses_capture_when_no_step_happened(self):
        self.assertEqual(perception._unchanged_capture(self._runtime(7), "head", 7), {"image_id": "img_000004"})

    def test_new_capture_after_a_step_or_new_episode(self):
        self.assertIsNone(perception._unchanged_capture(self._runtime(6), "head", 7))
        self.assertIsNone(perception._unchanged_capture(self._runtime(7, episode="other"), "head", 7))


if __name__ == "__main__":
    unittest.main()


class WristImageErrorTest(unittest.TestCase):
    def test_names_the_role_and_the_newest_head_capture(self):
        from tools.util.motion_common import not_head_capture_error

        class Snapshots:
            def latest(self, role):
                return types.SimpleNamespace(image_id="img_000230")

        ctx = types.SimpleNamespace(snapshots=Snapshots())
        error = str(not_head_capture_error(ctx, types.SimpleNamespace(role="left_wrist"), "img_000226"))
        self.assertIn("left_wrist capture", error)
        self.assertIn("img_000230", error)


class JointCommandFormTest(unittest.TestCase):
    def test_missing_fields_are_named(self):
        from tools.joint_command import validate_command
        with self.assertRaises(ValueError) as caught:
            validate_command({"left_arm_joint_state": [0.0] * 6, "left_ee_joint_state": [1.0]})
        self.assertIn("missing ['right_arm_joint_state', 'right_ee_joint_state']", str(caught.exception))

    def test_top_level_fields_are_accepted(self):
        from tools.joint_command import joint_command
        sent = {}

        class World:
            def make_joint_action(self, **kw):
                sent.update(kw)
                return "joint"
            _official_adapter = types.SimpleNamespace(status=lambda: {"sequence": 1})

        ctx = types.SimpleNamespace(world=World(), set_result=lambda r: sent.update(result=r))
        list(joint_command(ctx, left_arm_joint_state=[0.0] * 6, left_ee_joint_state=[1.0],
                           right_arm_joint_state=[0.0] * 6, right_ee_joint_state=[0.0]))
        self.assertTrue(sent["result"]["ok"])
        self.assertEqual(sent["left_gripper"], 1.0)


class NearestRaisedClickTest(unittest.TestCase):
    def test_table_click_beside_a_thin_object_names_the_nearest_raised_click(self):
        from tools import plan_grasp_point_filter_rgbd_lite as plan

        class Snapshots:
            def load(self, session, image):
                return "snap"
        ctx = types.SimpleNamespace(snapshots=Snapshots(), world=_World({}))
        # A 1 cm wide object at u in [510, 516]; the click at u=500 hits the table.
        point = lambda snap, u, v: ([0.0, 0.0, 0.80 if 510 <= u <= 516 else 0.7655],)
        saved = plan._point
        plan._point = point
        try:
            near = plan._nearest_raised(ctx, "s", "img", 500, 500)
        finally:
            plan._point = saved
        self.assertIsNotNone(near)
        self.assertTrue(510 <= near[1] <= 516, near)
        advice = plan._failure_advice(ctx, "geometry=no_collision_free_candidate", "left",
                                      click_z=0.7655, nearest=near)
        self.assertIn(f"[{near[1]}, {near[2]}]", advice)


class EvaluatorSilenceTest(unittest.TestCase):
    """An action-free tool keeps the evaluator idle: silence must not end the episode (pick_from_conveyor-1)."""

    def run_wait(self, tool_name):
        import threading
        from tools.util import scheduler as sched

        class Done:
            def __init__(self):
                self.calls = 0

            def wait(self, timeout=None):
                self.calls += 1
                return self.calls > 3

            def is_set(self):
                return self.calls > 3

        s = sched.ToolScheduler.__new__(sched.ToolScheduler)
        s._lock = threading.RLock()
        s.action_lease = None
        s.adapter = types.SimpleNamespace(connected=lambda: False)
        resets = []
        s.reset = lambda: resets.append(1)
        job = sched.ToolJob(request_id="r", tool_name=tool_name, arguments={})
        job.done = Done()
        job.result = {"ok": True}
        s._jobs = {"r": job}
        saved = sched.EVALUATOR_GONE_S
        sched.EVALUATOR_GONE_S = -1.0
        try:
            s.wait("r", timeout_s=60)
        finally:
            sched.EVALUATOR_GONE_S = saved
        return resets

    def test_action_free_tool_is_not_ended_by_silence(self):
        self.assertEqual(self.run_wait("check_reach"), [])

    def test_stepping_tool_is_ended_when_the_evaluator_is_gone(self):
        self.assertTrue(self.run_wait("wait_steps"))


class StageReportTest(unittest.TestCase):
    def test_arrived_stage_is_not_reported_as_ik_failure(self):
        import numpy as np
        from tools.util.v2_macros import stage_report
        ctx = types.SimpleNamespace(world=types.SimpleNamespace(eef_pose_list=lambda arm: [0.1, 0.0, 0.9, 1, 0, 0, 0]))
        arrived = stage_report("push", {"action_steps": 5, "stop_reason": "ik_failed: x", "position_error_m": 0.0},
                               np.zeros(3), ctx, "left")
        short = stage_report("push", {"action_steps": 5, "stop_reason": "ik_failed: x", "position_error_m": 0.05},
                             np.zeros(3), ctx, "left")
        self.assertEqual(arrived["stop_reason"], "target_reached")
        self.assertTrue(short["stop_reason"].startswith("ik_failed"))


class CompactCheckReachTest(unittest.TestCase):
    def test_unreachable_row_keeps_fingers_horizontal_and_held_rows_keep_targets(self):
        from tools.util.compact import compact
        side = {"reachable": True, "fingers_toward": "forward", "hand_target_m": [-0.15, -0.165, 1.11],
                "how": "turn the hand with adjust_* tilt_deg 90 tilt_toward forward", "max_joint_change_rad": 1.2}
        out = compact({"tool": "check_reach", "ok": True, "points": [
            {"point_world_m": [-0.15, 0.04, 1.03], "recommended_arm": None,
             "right": {"reachable": False, "position_error_m": 0.08, "fingers_horizontal": side}}]})
        row = out["points"][0]["right"]
        self.assertFalse(row["reachable"])
        self.assertEqual(row["fingers_horizontal"]["hand_target_m"], [-0.15, -0.165, 1.11])
        self.assertTrue(row["fingers_horizontal"]["reachable"])
        held = compact({"tool": "check_reach", "ok": True, "points": [
            {"held_point_target_m": [0.1, 0.0, 1.0], "hand_target_m": [0.1, -0.1, 1.1], "reachable": False,
             "at_target": {"position_error_m": 0.05}, "above_target": {"position_error_m": 0.07}}]})
        self.assertEqual(held["points"][0]["hand_target_m"], [0.1, -0.1, 1.1])
        self.assertEqual(held["points"][0]["ik_error_m"], 0.05)


class CliStdinTest(unittest.TestCase):
    PROBE = ("import sys\nimport tools.util.cli as cli\nimport tools.util.compact as c\n"
             "cli.request = lambda p: {'echo': p['arguments']}\nc.compact = lambda r, *a: r\n"
             "cli.settings = lambda: {'workspace': '.'}\ncli.run_cli('zoom_image', lambda ctx: None)\n")

    def run_probe(self, args, stdin):
        import json
        import pathlib
        import subprocess
        import sys
        root = pathlib.Path(__file__).resolve().parents[2]
        out = subprocess.run([sys.executable, "-c", self.PROBE, *args], input=stdin, capture_output=True,
                             text=True, cwd=root, timeout=20)
        return json.loads(out.stdout)["echo"]

    def test_piped_json_is_read_and_argument_wins(self):
        self.assertEqual(self.run_probe([], '{"box": [1, 2, 3, 4]}'), {"box": [1, 2, 3, 4]})
        self.assertEqual(self.run_probe(['{"a": 1}'], ""), {"a": 1})
        self.assertEqual(self.run_probe([], ""), {})
