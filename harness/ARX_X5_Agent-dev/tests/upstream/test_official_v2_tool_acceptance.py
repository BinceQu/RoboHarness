from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from .runtime_fixture import InterfaceRuntime
from tools.util.x5_kinematics import (
    calibrated_pose_for_joints,
)
from tools.util.capabilities import PUBLIC_TOOLS

from .helpers import (
    apply_action,
    apply_action_fraction,
    drive_job,
    fake_observation,
    top_down_grasp_observation,
)


class OfficialV2ToolAcceptanceTest(unittest.TestCase):
    """One independently reported acceptance test for every public v2 tool."""

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.runtime = InterfaceRuntime(
            task_name="acceptance_task",
            runs_root=self.temporary.name,
        )
        self.observation = fake_observation()
        self.runtime.update_observation(self.observation)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def run_tool(self, name: str, arguments: dict):
        result, self.observation, actions = drive_job(
            self.runtime,
            self.observation,
            name,
            arguments,
        )
        self.assertEqual(result["tool"], name)
        self.assertEqual(result["tool_version"], "official_v2")
        self.assertEqual(result["backend"], "robodojo")
        self.assertFalse(result["direct_simulator_access"])
        self.assertTrue(result["exit_capture_attempted"])
        observation = result.get("observation")
        self.assertIsInstance(observation, dict, result)
        self.assertTrue(observation["ok"], observation)
        self.assertTrue(observation["image_id"])
        self.assertTrue(observation["rgb_main"].startswith("data:image/png;base64,"))
        self.assertEqual(result["image_id"], observation["image_id"])

        if name == "capture_left_wrist_camera":
            expected_feed = "left_wrist"
        elif name == "capture_right_wrist_camera":
            expected_feed = "right_wrist"
        elif name == "adjust_left_eef_pose_in_wrist_frame":
            expected_feed = "left_wrist"
        elif name == "adjust_right_eef_pose_in_wrist_frame":
            expected_feed = "right_wrist"
        elif name in ("open_gripper", "close_gripper"):
            expected_feed = f"{arguments.get('arm', 'right')}_wrist"
        elif name == "exec_plan_pose":
            expected_arm = result.get("arm") or arguments.get("arm") or "right"
            expected_feed = f"{expected_arm}_wrist"
        else:
            expected_feed = "head"
        self.assertEqual(observation["feed"], expected_feed, result)
        self.assertEqual(result["feed"], expected_feed, result)
        if expected_feed.endswith("_wrist"):
            overlay = observation["grasp_zone_overlay"]
            self.assertTrue(overlay["ok"], result)
            self.assertTrue(
                overlay["robot_mask_used"], result
            )
            self.assertIn(
                "self_rejected_pixel_count", overlay
            )
            registration = overlay["gripper_depth_registration"]
            self.assertEqual(
                registration["source"],
                "evaluator_wrist_depth_registered_official_x5_finger_mesh",
            )
            self.assertFalse(registration["segmentation_used"])
            self.assertFalse(registration["simulator_state_used"])
            self.assertNotEqual(
                observation["rgb_main_path"], observation["rgb_path"]
            )
            self.assertIn("red_grasp_volume_mask", observation["modalities"])
            self.assertTrue(Path(observation["red_mask_path"]).is_file())
            self.assertTrue(
                Path(observation["grasp_volume_three_views_path"]).is_file()
            )
            self.assertEqual(
                [
                    view["name"]
                    for view in observation["grasp_volume_three_views_metadata"][
                        "views"
                    ]
                ],
                ["top", "side", "front"],
            )
            self.assertEqual(
                observation["grasp_volume_three_views_metadata"][
                    "gripper_geometry_qpos_normalized"
                ],
                overlay["gripper_geometry_qpos_normalized"],
            )
            self.assertEqual(
                observation["grasp_volume_three_views_metadata"][
                    "gripper_qpos_normalized"
                ],
                overlay["gripper_qpos_normalized"],
            )
            self.assertEqual(
                result["grasp_volume_three_views_path"],
                observation["grasp_volume_three_views_path"],
            )
        return result, actions

    def capture_head(self, session_id: str = "acceptance"):
        result, actions = self.run_tool(
            "capture_head_camera", {"session_id": session_id}
        )
        self.assertTrue(result["ok"], result)
        self.assertEqual(actions, [])
        return result

    def common_click(self, session_id: str = "acceptance"):
        capture = self.capture_head(session_id)
        return {
            "session_id": session_id,
            "image_id": capture["image_id"],
            "u": 500,
            "v": 500,
        }

    def assert_motion(self, result: dict, actions: list[str]) -> None:
        self.assertTrue(result["ok"], result)
        self.assertGreater(result["action_steps"], 0)
        self.assertEqual(result["action_steps"], len(actions))
        self.assertEqual(set(actions), {"joint"})

    def assert_unsupported(self, name: str, arguments: dict) -> None:
        result, actions = self.run_tool(name, arguments)
        self.assertFalse(result["ok"])
        self.assertEqual(result["code"], "unsupported_embodiment")
        self.assertFalse(result["action_emitted"])
        self.assertEqual(actions, [])

    def test_01_capture_head_camera(self) -> None:
        result = self.capture_head("head")
        self.assertEqual(result["feed"], "head")
        self.assertIn("depth", result["modalities"])

    def test_02_capture_left_wrist_camera(self) -> None:
        result, actions = self.run_tool(
            "capture_left_wrist_camera", {"session_id": "left_wrist"}
        )
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["feed"], "left_wrist")
        self.assertEqual(actions, [])
        self.assertTrue(result["grasp_zone_overlay"]["ok"], result)
        self.assertIn("red_grasp_volume_mask", result["modalities"])
        self.assertNotEqual(result["rgb_main_path"], result["rgb_path"])
        self.assertTrue(Path(result["red_mask_path"]).is_file())
        self.assertTrue(Path(result["grasp_volume_three_views_path"]).is_file())

    def test_03_capture_right_wrist_camera(self) -> None:
        result, actions = self.run_tool(
            "capture_right_wrist_camera", {"session_id": "right_wrist"}
        )
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["feed"], "right_wrist")
        self.assertEqual(actions, [])
        self.assertTrue(result["grasp_zone_overlay"]["ok"], result)
        self.assertIn("red_grasp_volume_mask", result["modalities"])
        self.assertNotEqual(result["rgb_main_path"], result["rgb_path"])
        self.assertTrue(Path(result["red_mask_path"]).is_file())
        self.assertTrue(Path(result["grasp_volume_three_views_path"]).is_file())

    def test_04_read_depth(self) -> None:
        click = self.common_click("depth")
        result, actions = self.run_tool("read_depth", click)
        self.assertTrue(result["ok"], result)
        self.assertAlmostEqual(result["depth_m"], 1.0)
        self.assertEqual(result["unit"], "m")
        self.assertEqual(actions, [])

    def test_05_track_object_distance(self) -> None:
        click = self.common_click("track")
        result, actions = self.run_tool(
            "track_object_distance",
            {
                "session_id": click["session_id"],
                "image_id": click["image_id"],
                "points": [{"name": "agent_point", "u": 500, "v": 500}],
            },
        )
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["identity_source"], "model_annotation")
        self.assertFalse(result["identity_verified"])
        self.assertEqual(
            result["frame_alignment"],
            "required_session_id_image_id_and_tracker_frame_sha256",
        )
        self.assertEqual(result["replacement_policy"], "complete_named_set_on_success")
        self.assertEqual(result["cleared_names"], [])
        self.assertEqual(actions, [])

    def test_07_move_chassis_to_floor_point(self) -> None:
        self.assert_unsupported(
            "move_chassis_to_floor_point",
            {"session_id": "fixed", "image_id": "image", "u": 500, "v": 500},
        )

    def test_08_adjust_chassis(self) -> None:
        self.assert_unsupported("adjust_chassis", {"forward": 0.1})

    def test_09_adjust_pitch(self) -> None:
        self.assert_unsupported("adjust_pitch", {"degree": 5.0})

    def test_10_adjust_height(self) -> None:
        self.assert_unsupported("adjust_height", {"upward": 0.05})

    def test_11_spin_to_facing_point(self) -> None:
        self.assert_unsupported("spin_to_facing_point", {"u": 600, "v": 500})

    def test_12_open_gripper(self) -> None:
        result, actions = self.run_tool("open_gripper", {"arm": "left"})
        self.assert_motion(result, actions)
        self.assertLessEqual(result["tracking_error"], result["tracking_tolerance"])

    def test_13_close_gripper(self) -> None:
        # The fixture gripper closes on nothing (aperture 0.0): V2 reports the missed
        # grasp as an error, after a short (5-step) confirmation.
        result, actions = self.run_tool("close_gripper", {"arm": "right"})
        self.assertFalse(result["ok"], result)
        self.assertIn("not proof of an empty hand", result["error"])
        self.assertEqual(result["holding_status"], "unconfirmed")
        self.assertIn("Cloth", result["error"])
        self.assertFalse(result["holding"])
        self.assertEqual(result["aperture"], 0.0)
        self.assertGreater(result["action_steps"], 0)
        self.assertLessEqual(result["action_steps"], 12)
        self.assertEqual(result["action_steps"], len(actions))
        self.assertNotIn("grasp_detected", result)

    def test_32_measure_points(self) -> None:
        capture = self.capture_head("measure")
        result, actions = self.run_tool("measure_points", {
            "session_id": "measure", "image_id": capture["image_id"],
            "points": [[500, 500], [400, 600]]})
        self.assertTrue(result["ok"], result)
        self.assertEqual(actions, [])
        self.assertEqual(len(result["points"]), 2)
        for point in result["points"]:  # fixture depth is 1.0-1.1 m around the center
            self.assertGreater(point["depth_m"], 0.5)
            self.assertLess(point["depth_m"], 2.0)
            self.assertEqual(len(point["world_m"]), 3)
            self.assertTrue(all(np.isfinite(point["world_m"])))
        self.assertEqual(len(result["pairwise_distance_m"]), 1)

    def test_measure_points_rejects_malformed_clicks_without_motion(self) -> None:
        capture = self.capture_head("measure-invalid")
        for point in ({"name": "A", "pixel": [500, 500]}, 500, [500],
                      [500, 500, 0], [None, 500], ["bad", 500],
                      [float("nan"), 500], [500, float("inf")], [-1, 500]):
            with self.subTest(point=point):
                result, actions = self.run_tool("measure_points", {
                    "session_id": "measure-invalid", "image_id": capture["image_id"],
                    "points": [[500, 500], point]})
                self.assertFalse(result["ok"], result)
                self.assertIn("points[1]", result["error"])
                self.assertIn("[u, v]", result["error"])
                self.assertEqual(actions, [])

    def test_grasp_tilt_above_limit_is_clamped(self) -> None:
        capture = self.capture_head("tilt")
        result, actions = self.run_tool("plan_grasp_point_filter_rgbd_lite", {
            "session_id": "tilt", "image_id": capture["image_id"], "u": 500, "v": 500, "max_tilt_deg": 40})
        self.assertNotIn("must be in", str(result.get("error")), result)
        self.assertEqual(result.get("max_tilt_deg_used"), 30.0, result)
        low, _ = self.run_tool("plan_grasp_point_filter_rgbd_lite", {
            "session_id": "tilt", "image_id": capture["image_id"], "u": 500, "v": 500, "max_tilt_deg": 0})
        self.assertNotIn("must be in", str(low.get("error")), low)
        self.assertEqual(low.get("max_tilt_deg_used"), 5.0, low)

    def test_open_gripper_warns_when_released_tilted(self) -> None:
        from tools.util.motion_common import _tilt_from_vertical_deg
        pose = self.runtime.world.eef_pose_list("left")
        # Grasped 30 deg closer to vertical than the hand is now: releasing tips a standing object.
        self.runtime.world.grasp_tilt_deg = {"left": _tilt_from_vertical_deg(pose) - 30.0}
        result, _ = self.run_tool("open_gripper", {"arm": "left"})
        self.assertAlmostEqual(result["release_tilt_deg"], 30.0, places=0)
        self.assertIn("tipped", result["warning"])
        self.assertNotIn("left", self.runtime.world.grasp_tilt_deg)
        level, _ = self.run_tool("open_gripper", {"arm": "left"})
        self.assertNotIn("release_tilt_deg", level)

    def test_open_gripper_partly(self) -> None:
        result, actions = self.run_tool("open_gripper", {"arm": "right", "aperture": 0.3})
        self.assertEqual(result["aperture_target"], 0.3, result)
        self.assertGreaterEqual(len(actions), 1)
        bad, none = self.run_tool("open_gripper", {"arm": "right", "aperture": 0.01})
        self.assertFalse(bad["ok"])

    def test_held_object_turns_about_the_pinch_point(self) -> None:
        """Holding something, a tilt keeps the point between the finger pads in place (pour_balls-1)."""
        from unittest import mock
        from tools.util.motion_common import _finger_axis, PINCH_FROM_HAND_M
        world = self.runtime.world
        with mock.patch.object(world, "gripper_command_latch", lambda arm: 0.0), \
                mock.patch.object(world, "gripper_qpos_list", lambda arm: [0.5]):
            held, _ = self.run_tool("adjust_right_eef_pose_in_head_frame", {"tilt_deg": 30, "tilt_toward": "left"})
        self.assertEqual(held.get("rotated_about"), "pinch point", held)
        start, target = np.asarray(held["start_eef_pose"]), np.asarray(held["target_eef_pose"])
        pinch = lambda pose: pose[:3] + _finger_axis(pose) * PINCH_FROM_HAND_M
        self.assertLess(float(np.linalg.norm(pinch(target) - pinch(start))), 1e-6, held)
        with mock.patch.object(world, "gripper_command_latch", lambda arm: 0.0), \
                mock.patch.object(world, "gripper_qpos_list", lambda arm: [0.02]):  # a thin key (insert_key-0)
            thin, _ = self.run_tool("adjust_right_eef_pose_in_head_frame", {"tilt_deg": 10, "tilt_toward": "left"})
        self.assertEqual(thin.get("rotated_about"), "pinch point", thin)
        empty, _ = self.run_tool("adjust_right_eef_pose_in_head_frame", {"tilt_deg": 10, "tilt_toward": "left"})
        self.assertEqual(empty.get("rotated_about"), "hand", empty)

    def test_adjust_new_arguments_pass_the_boundary(self) -> None:
        small, _ = self.run_tool("adjust_right_eef_pose_in_head_frame", {"z": -0.01})
        self.assertLess(small["position_tolerance_m"], 0.012, small)
        turned, _ = self.run_tool("adjust_right_eef_pose_in_head_frame", {"yaw_world": 10})
        self.assertNotIn("unsupported", str(turned.get("error")), turned)
        tilted, _ = self.run_tool("adjust_right_eef_pose_in_head_frame",
                                  {"tilt_deg": 10, "tilt_toward": "forward"})
        self.assertNotIn("unsupported", str(tilted.get("error")), tilted)
        self.assertIn("hand_axes_world", tilted)
        rolled, _ = self.run_tool("adjust_right_eef_pose_in_head_frame", {"roll": 90})
        self.assertLessEqual(rolled["coarse_action_steps"], 12, rolled)  # wrist joint, not the servo

    def test_39_wait_steps(self) -> None:
        hand = np.asarray(self.observation["state"]["right_ee_pose"][:3], dtype=float)
        result, actions = self.run_tool("wait_steps", {"steps": 3})
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["action_steps"], 3)
        self.assertEqual(len(actions), 3)
        np.testing.assert_allclose(result["hands_m"]["right"], hand, atol=1e-3)
        sheet, _ = self.run_tool("wait_steps", {"steps": 4, "frames_every": 2})
        self.assertTrue(sheet["ok"], sheet)
        self.assertIn("frames_sheet_path", sheet)
        bad, none = self.run_tool("wait_steps", {"steps": 0})
        self.assertFalse(bad["ok"])
        self.assertEqual(none, [])

    def test_41_grasp_moving_object(self) -> None:
        capture = self.capture_head("moving")
        missing, none = self.run_tool("grasp_moving_object", {
            "session_id": "moving", "image_id": capture["image_id"], "u": 500, "v": 500, "arm": "right"})
        self.assertFalse(missing["ok"], missing)
        self.assertIn("velocity_m_per_step", missing["error"])
        self.assertEqual(none, [])
        fast, none = self.run_tool("grasp_moving_object", {
            "session_id": "moving", "image_id": capture["image_id"], "u": 500, "v": 500, "arm": "right",
            "velocity_m_per_step": [0.5, 0.0, 0.0]})
        self.assertIn("faster than the arm", fast["error"])
        self.assertEqual(none, [])

    def test_42_place_into_held_container(self) -> None:
        same, none = self.run_tool("place_into_held_container", {
            "arm": "right", "container_arm": "right", "container_x": 0.0, "container_y": 0.0,
            "container_floor_z": 0.9})
        self.assertFalse(same["ok"], same)
        self.assertEqual(none, [])
        far, none = self.run_tool("place_into_held_container", {
            "arm": "left", "container_arm": "right", "container_x": 3.0, "container_y": 3.0,
            "container_floor_z": 0.9})
        self.assertFalse(far["ok"], far)
        self.assertIn("no reachable pair", far["error"])
        self.assertEqual(none, [])

    def test_40_top_down_map(self) -> None:
        capture = self.capture_head("topdown")
        # Fixture head camera: world = optical frame, depth 1.0-1.1 m, x within +-0.10 m.
        result, actions = self.run_tool("top_down_map", {
            "session_id": "topdown", "image_id": capture["image_id"], "x_range": [-0.08, 0.08],
            "y_range": [-0.06, 0.06], "resolution_m": 0.01, "points_world": [[0.0, 0.0], [0.05, 0.03]]})
        self.assertTrue(result["ok"], result)
        self.assertEqual(actions, [])
        self.assertEqual(result["input_image_id"], capture["image_id"])
        self.assertEqual(result["grid_size_cells"], [16, 12])
        for key in ("top_down_rgb_path", "top_down_height_path"):
            self.assertTrue(Path(result[key]).is_file(), result)
        self.assertNotEqual(result["top_down_rgb_path"], result["top_down_height_path"])
        self.assertEqual(len(result["points"]), 2)
        for point in result["points"]:
            for key in ("top_z", "lowest_z_2cm", "highest_z_2cm"):
                self.assertTrue(np.isfinite(point[key]), point)
            self.assertLessEqual(point["lowest_z_2cm"], point["top_z"])
            self.assertLessEqual(point["top_z"], point["highest_z_2cm"])
        self.assertGreaterEqual(result["heights_m"]["min"], 0.99)
        self.assertLessEqual(result["heights_m"]["max"], 1.11)
        from tools.util.perception import diagnostic_images
        history = type("History", (), {"image": staticmethod(lambda path, label: {"path": path, "label": label})})
        attached = diagnostic_images(result, history)
        self.assertEqual({image["path"] for image in attached},
                         {result["top_down_rgb_path"], result["top_down_height_path"]})
        bad, none = self.run_tool("top_down_map", {"session_id": "topdown", "x_range": [0.1, 0.0]})
        self.assertFalse(bad["ok"])
        self.assertEqual(none, [])

    def test_top_down_map_puts_a_raised_box_at_its_world_xy(self) -> None:
        """Synthetic camera 1.5 m above the table looking straight down (head-image up = +y):
        a 10 cm box at x 0.05..0.12, y 0.03..0.09 must appear upper-right in both images."""
        from tools.top_down_map import build_top_down, cell_of, query_points, render_top_down

        height, width, focal = 120, 160, 200.0
        cx, cy = (width - 1) / 2, (height - 1) / 2
        rows, cols = np.indices((height, width))
        table_depth, box_depth = 1.5 - 0.765, 1.5 - 0.865
        bx, by = (cols - cx) * box_depth / focal, -(rows - cy) * box_depth / focal
        on_box = (bx >= 0.05) & (bx <= 0.12) & (by >= 0.03) & (by <= 0.09)
        depth = np.where(on_box, box_depth, table_depth)
        rgb = np.full((height, width, 3), 128, dtype=np.uint8)
        rgb[on_box] = (255, 0, 0)
        intrinsic = np.array([[focal, 0, cx], [0, focal, cy], [0, 0, 1]])
        extrinsic = np.eye(4)
        extrinsic[2, 3] = 1.5  # optical z forward = world -z: identity rotation in the USD convention
        grid = build_top_down(depth, rgb, intrinsic, extrinsic, [-0.2, 0.2], [-0.15, 0.15], 0.005)
        self.assertEqual((grid["nx"], grid["ny"]), (80, 60))
        row, col = cell_of(grid, 0.085, 0.06)
        self.assertLess(row, grid["ny"] // 2)  # +y is up (row 0 = largest y)
        self.assertGreater(col, grid["nx"] // 2)  # +x is right
        self.assertAlmostEqual(grid["height"][row, col], 0.865, places=3)
        self.assertEqual(tuple(grid["color"][row, col]), (255, 0, 0))
        for x, y in ((-0.085, 0.06), (0.085, -0.06), (-0.085, -0.06)):  # mirrored positions: table
            self.assertAlmostEqual(grid["height"][cell_of(grid, x, y)], 0.765, places=3)
        top, edge, outside = query_points(grid, [[0.085, 0.06], [0.05, 0.06], [0.5, 0.0]])
        self.assertAlmostEqual(top["top_z"], 0.865, places=3)
        self.assertAlmostEqual(top["lowest_z_2cm"], 0.865, places=3)
        self.assertAlmostEqual(edge["lowest_z_2cm"], 0.765, places=3)
        self.assertAlmostEqual(edge["highest_z_2cm"], 0.865, places=3)
        self.assertIn("error", outside)
        with tempfile.TemporaryDirectory() as folder:
            for kind in ("rgb", "height"):
                view = render_top_down(grid, Path(folder) / f"{kind}.png", kind, "synthetic")
                image = np.asarray(Image.open(view["path"]).convert("RGB")).astype(int)
                # Map area: left margin 64 px, top 30 px, 8 px per cell = 640 x 480 px for 0.4 x 0.3 m.
                def pixel(x, y):
                    return image[int(30 + (0.15 - y) / 0.3 * 480), int(64 + (x + 0.2) / 0.4 * 640)]
                box, table = pixel(0.085, 0.07), pixel(-0.085, 0.07)
                if kind == "rgb":
                    self.assertEqual(tuple(box), (255, 0, 0))
                    self.assertEqual(tuple(table), (128, 128, 128))
                else:  # high = yellow end of the colour map, table = dark end
                    self.assertGreater(box[0] + box[1], 400)
                    self.assertLess(table[0] + table[1], 200)

    def test_37_zoom_image(self) -> None:
        capture = self.capture_head("zoom")
        result, actions = self.run_tool("zoom_image", {
            "session_id": "zoom", "image_id": capture["image_id"], "box": [400, 400, 600, 550]})
        self.assertTrue(result["ok"], result)
        self.assertEqual(actions, [])
        self.assertEqual(max(Image.open(result["zoom_image_path"]).size), 896)
        bad, _ = self.run_tool("zoom_image", {
            "session_id": "zoom", "image_id": capture["image_id"], "box": [400, 400, 405, 550]})
        self.assertFalse(bad["ok"])

    def test_33_check_reach(self) -> None:
        hand = self.observation["state"]["right_ee_pose"][:3]
        point = [float(hand[0]), float(hand[1]), float(hand[2]) - 0.15]
        result, actions = self.run_tool("check_reach", {"points_world": [point]})
        self.assertTrue(result["ok"], result)
        self.assertEqual(actions, [])
        row = result["points"][0]
        for side in ("left", "right"):
            self.assertIn("reachable", row[side])
            self.assertIn("shoulder_distance_m", row[side])
        self.assertIn(row["recommended_arm"], ("left", "right", None))

    def test_34_carry_held_object(self) -> None:
        hand = np.asarray(self.observation["state"]["right_ee_pose"][:3], dtype=float)
        result, actions = self.run_tool("carry_held_object", {
            "arm": "right", "x": float(hand[0]) + 0.03, "y": float(hand[1]),
            "z": float(hand[2]), "clearance_m": 0.03})
        self.assertTrue(result["ok"], result)
        self.assertEqual([s["stage"] for s in result["stages"]], ["lift", "move", "lower"])
        self.assertEqual(result["action_steps"], len(actions))
        self.assertEqual(set(actions), {"joint"})
        self.assertIn("HAND target", result["target_is_hand"])

    def test_carry_into_container_releases_inside_the_walls(self) -> None:
        from unittest import mock
        import tools.carry_held_object as carry
        hand = np.asarray(self.observation["state"]["right_ee_pose"][:3], dtype=float)
        self.runtime.world.grasp_hand_z = {"right": float(hand[2])}
        # Walls of a box reach 0.86 around the goal; its floor (goal center) is at 0.775.
        tops = lambda ctx, session, x, y, radius, newest=12, min_sequence=None: (0.775 if radius <= 0.02 else 0.86, "img_x")
        with mock.patch.object(carry, "goal_top_z", tops):
            result, _ = self.run_tool("carry_held_object", {
                "arm": "right", "x": float(hand[0]) + 0.03, "y": float(hand[1]), "clearance_m": 0.03})
        self.runtime.world.grasp_hand_z = {}
        placement = result.get("placement") or {}
        if result["ok"] or placement:
            self.assertTrue(placement.get("container"), result)
            self.assertAlmostEqual(placement["floor_z"], 0.775, places=3)
        else:  # unreachable in the fixture pose: the error must name the failing pose
            self.assertIn("hand", result["error"])

    def test_carry_rejects_an_obscured_current_goal_instead_of_old_rim(self) -> None:
        """A previously visible rim/stack is not evidence of its current height."""
        from unittest import mock
        import tools.carry_held_object as carry
        hand = np.asarray(self.observation["state"]["right_ee_pose"][:3], dtype=float)
        self.runtime.world.grasp_hand_z = {"right": float(hand[2])}
        self.runtime.world.grasp_sequence = {"right": 10**9}  # every capture predates the grasp

        def tops(ctx, session, x, y, radius, newest=12, min_sequence=None):
            if min_sequence is not None:
                return None, None
            return (0.775 if radius <= 0.02 else 0.86), "img_old"
        with mock.patch.object(carry, "goal_top_z", tops):
            result, _ = self.run_tool("carry_held_object", {
                "arm": "right", "x": float(hand[0]) + 0.03, "y": float(hand[1]), "clearance_m": 0.03})
        self.runtime.world.grasp_hand_z = {}
        self.runtime.world.grasp_sequence = {}
        self.assertFalse(result["ok"], result)
        self.assertIsNone(result.get("placement"))
        self.assertIn("historical images", result["error"])
        self.assertEqual(result.get("action_steps", 0), 0)

    def test_carry_refuses_a_hand_z_below_the_grasp_height(self) -> None:
        hand = np.asarray(self.observation["state"]["right_ee_pose"][:3], dtype=float)
        self.runtime.world.grasp_hand_z = {"right": float(hand[2])}
        result, actions = self.run_tool("carry_held_object", {
            "arm": "right", "x": float(hand[0]) + 0.03, "y": float(hand[1]), "z": float(hand[2]) - 0.1})
        self.runtime.world.grasp_hand_z = {}
        self.assertFalse(result["ok"])
        self.assertIn("HAND height", result["error"])
        self.assertEqual(actions, [])

    def test_carry_travels_above_objects_on_the_path(self) -> None:
        """A tall object between start and goal raises the travel height by the hanging length."""
        from unittest import mock
        import tools.carry_held_object as carry
        hand = np.asarray(self.observation["state"]["right_ee_pose"][:3], dtype=float)
        self.runtime.world.grasp_hand_z = {"right": float(hand[2])}
        goal_x = float(hand[0]) - 0.20

        def tops(ctx, session, x, y, radius, newest=12, min_sequence=None):
            if goal_x + 0.05 < x < float(hand[0]) - 0.05:
                return 0.80, "img_path"  # 3.5 cm tall object mid-way
            return None, None
        with mock.patch.object(carry, "goal_top_z", tops):
            result, _ = self.run_tool("carry_held_object", {
                "arm": "right", "x": goal_x, "y": float(hand[1]), "z": float(hand[2]), "clearance_m": 0.02})
        self.runtime.world.grasp_hand_z = {}
        self.assertIn("path_obstacle", result, result)
        self.assertAlmostEqual(result["path_obstacle"]["top_z"], 0.80, places=3)
        if result["ok"] and "path_warning" not in result:
            lift = next(s for s in result["stages"] if s["stage"] == "lift")
            hang = float(hand[2]) - 0.765
            self.assertGreaterEqual(lift["hand_world_m"][2], 0.80 + hang - 0.02, result)

    def test_carry_stops_as_soon_as_the_object_drops(self) -> None:
        hand = np.asarray(self.observation["state"]["right_ee_pose"][:3], dtype=float)
        self.observation["state"]["right_ee_joint_state"] = np.asarray([0.3], dtype=np.float32)
        self.runtime.update_observation(self.observation)
        count = {"n": 0}

        def drop_after_three(observation, action):
            updated = apply_action(observation, action)
            count["n"] += 1
            grip = 0.3 if count["n"] < 3 else 0.0
            updated["state"]["right_ee_joint_state"] = np.asarray([grip], dtype=np.float32)
            return updated
        result, self.observation, actions = drive_job(
            self.runtime, self.observation, "carry_held_object",
            {"arm": "right", "x": float(hand[0]) - 0.30, "y": float(hand[1]), "z": float(hand[2]), "clearance_m": 0.03},
            action_updater=drop_after_three)
        self.assertFalse(result["ok"], result)
        self.assertIn("fully closed after the", result["error"])
        self.assertIn("loss may have happened earlier", result["error"])
        self.assertEqual(result["stages"][-1]["gripper_qpos_after"], [0.0])
        self.assertLessEqual(len(actions), 6)

    def test_carry_stall_is_reported_as_contact_not_reach(self) -> None:
        hand = np.asarray(self.observation["state"]["right_ee_pose"][:3], dtype=float)

        def frozen(observation, action):
            updated = deepcopy(observation)
            for key, value in action.items():
                updated["action"][key] = np.asarray(value).copy()
            return updated
        result, self.observation, _ = drive_job(
            self.runtime, self.observation, "carry_held_object",
            {"arm": "right", "x": float(hand[0]) + 0.05, "y": float(hand[1]), "z": float(hand[2]), "clearance_m": 0.03},
            action_updater=frozen)
        self.assertFalse(result["ok"], result)
        self.assertNotIn("kinematic limit", result["error"])
        self.assertIn("pressing on", result["error"])

    def test_carry_refuses_a_path_it_cannot_clear(self) -> None:
        """An obstacle far too tall for the reachable travel height: refuse, move nothing (classify_by_language-5)."""
        from unittest import mock
        import tools.carry_held_object as carry
        hand = np.asarray(self.observation["state"]["right_ee_pose"][:3], dtype=float)
        self.runtime.world.grasp_hand_z = {"right": float(hand[2])}
        goal_x = float(hand[0]) - 0.20

        def tops(ctx, session, x, y, radius, newest=12, min_sequence=None):
            if goal_x + 0.05 < x < float(hand[0]) - 0.05:
                return 1.60, "img_path"  # nothing can travel above this
            return None, None
        with mock.patch.object(carry, "goal_top_z", tops):
            result, actions = self.run_tool("carry_held_object", {
                "arm": "right", "x": goal_x, "y": float(hand[1]), "z": float(hand[2]), "clearance_m": 0.02})
        self.runtime.world.grasp_hand_z = {}
        self.assertFalse(result["ok"], result)
        self.assertIn("must travel at z", result["error"])
        self.assertEqual(actions, [])

    def test_carry_from_a_raised_hand_travels_from_the_grasp_height(self) -> None:
        """The hand was lifted after the grasp: the carry no longer needs start + clearance (fill_egg_holder-2)."""
        hand = np.asarray(self.observation["state"]["right_ee_pose"][:3], dtype=float)
        self.runtime.world.grasp_hand_z = {"right": float(hand[2]) - 0.10}
        result, _ = self.run_tool("carry_held_object", {
            "arm": "right", "x": float(hand[0]) + 0.03, "y": float(hand[1]), "z": float(hand[2]) - 0.08,
            "clearance_m": 0.03})
        self.runtime.world.grasp_hand_z = {}
        self.assertNotIn("travel height", str(result.get("error")), result)  # no longer refused
        lift = result["stages"][0]
        self.assertEqual(lift["stage"], "lift")
        self.assertLess(lift["hand_world_m"][2], float(hand[2]) - 0.02)  # comes down instead of rising

    def test_carry_held_object_offsets_by_the_held_point(self) -> None:
        hand = np.asarray(self.observation["state"]["right_ee_pose"][:3], dtype=float)
        # The held object's center is 6 cm right of the hand; put that center 3 cm further right.
        result, _ = self.run_tool("carry_held_object", {
            "arm": "right", "held_x": float(hand[0]) + 0.06, "held_y": float(hand[1]),
            "x": float(hand[0]) + 0.09, "y": float(hand[1]), "z": float(hand[2]), "clearance_m": 0.03})
        self.assertTrue(result["ok"], result)
        self.assertAlmostEqual(result["grasp_offset_xy_m"][0], -0.06, places=3)
        self.assertNotIn("target_is_hand", result)
        self.assertAlmostEqual(result["hand_target_xy_m"][0], float(hand[0]) + 0.03, places=3)
        self.assertGreaterEqual(result["clearance_used_m"], 0.02)
        far, _ = self.run_tool("carry_held_object", {
            "arm": "right", "held_x": float(hand[0]) + 0.5, "held_y": float(hand[1]),
            "x": 0.0, "y": 0.0})
        self.assertFalse(far["ok"])
        self.assertIn("held object's center", far["error"])

    def test_carry_turns_the_wrist_high_above_the_start(self) -> None:
        """Only a turned wrist reaches the goal and the clearance over the goal is small, but the hand
        rises far above its start: lift straight up, turn, travel (Qwen classify_objects 11-02)."""
        from unittest import mock
        import tools.carry_held_object as carry
        state = self.observation["state"]["right_ee_pose"]
        hand, quat = np.asarray(state[:3], dtype=float), np.asarray(state[3:7], dtype=float)
        goal = hand + [0.05, 0.0, 0.0]
        real = carry.ik_reach

        def reach(ctx, arm, pose, *a, **k):
            pose = np.asarray(pose, dtype=float)
            at_goal = np.linalg.norm(pose[:2] - goal[:2]) < 0.03
            turned = abs(abs(float(np.dot(pose[3:7], quat))) - 1.0) > 1e-3
            if at_goal and not turned:
                return {"reachable": False, "position_error_m": 0.05}
            if at_goal and pose[2] > hand[2] + 0.07:  # only 2 cm clearance over the goal
                return {"reachable": False, "position_error_m": 0.05}
            return real(ctx, arm, pose, *a, **k)
        with mock.patch.object(carry, "ik_reach", reach):
            result, _ = self.run_tool("carry_held_object", {
                "arm": "right", "x": float(goal[0]), "y": float(goal[1]), "z": float(hand[2]) + 0.05,
                "clearance_m": 0.06})
        if result["ok"]:
            self.assertNotEqual(result["wrist_yaw_change_deg"], 0.0, result)
            self.assertEqual([s["stage"] for s in result["stages"]][:2], ["lift", "turn"], result)
        else:  # the fixture arm cannot follow the mocked plan; it must not be the swing refusal
            self.assertNotIn("swing", result["error"], result)

    def test_carry_held_object_descends_in_segments_without_z(self) -> None:
        hand = np.asarray(self.observation["state"]["right_ee_pose"][:3], dtype=float)
        result, actions = self.run_tool("carry_held_object", {
            "arm": "right", "x": float(hand[0]), "y": float(hand[1]), "clearance_m": 0.02})
        self.assertTrue(result["ok"], result)
        lower = result["stages"][-1]
        self.assertEqual(lower["stage"], "lower")
        self.assertIn(lower["stop_reason"], ("target_reached", "contact"))
        self.assertEqual(result["action_steps"], len(actions))

    def test_check_reach_for_a_held_point_after_a_turn(self) -> None:
        from tools.util.motion_common import _finger_axis, PINCH_FROM_HAND_M
        pose = np.asarray(self.observation["state"]["right_ee_pose"][:7], dtype=float)
        held = pose[:3] + _finger_axis(pose) * PINCH_FROM_HAND_M + [0.0, 0.0, -0.03]
        same, actions = self.run_tool("check_reach", {"arm": "right", "held_point": held.tolist(),
                                                      "points_world": [held.tolist()]})
        self.assertEqual(actions, [])
        row = same["points"][0]
        self.assertTrue(np.allclose(row["hand_target_m"], pose[:3], atol=1e-3), same)
        turned, _ = self.run_tool("check_reach", {"arm": "right", "held_point": held.tolist(),
                                                  "points_world": [held.tolist()], "turn": {"pitch": -30},
                                                  "height_above_m": 0.05})
        self.assertIn("reachable", turned["points"][0], turned)
        self.assertFalse(np.allclose(turned["points"][0]["hand_target_m"], pose[:3], atol=1e-3), turned)
        bad, _ = self.run_tool("check_reach", {"held_point": held.tolist(), "points_world": [held.tolist()]})
        self.assertFalse(bad["ok"])

    def test_unknown_argument_is_a_short_error(self) -> None:
        result, actions = self.run_tool("check_reach", {"points_world": [[0.0, -0.1, 0.8]], "bogus": 1})
        self.assertFalse(result["ok"])
        self.assertIn("has no argument 'bogus'", result["error"])
        self.assertNotIn("traceback", result)
        self.assertEqual(actions, [])

    def test_help_argument_does_not_run_the_tool(self) -> None:
        with self.assertRaises(ValueError) as caught:
            self.runtime.submit("set_arm_to_grasp_position", {"help": 1})
        self.assertIn("nothing was done", str(caught.exception))
        self.assertFalse(self.runtime.get_action())

    def test_argument_less_motion_calls_do_not_move(self) -> None:
        for name, args in (("adjust_left_eef_pose_in_head_frame", {}), ("adjust_right_eef_pose_in_wrist_frame", {"x": 0}),
                           ("set_arm_to_grasp_position", {})):
            with self.assertRaises(ValueError) as caught:
                self.runtime.submit(name, args)
            self.assertIn("othing was done", str(caught.exception))
        self.assertFalse(self.runtime.get_action())

    def test_missing_argument_is_a_short_error(self) -> None:
        capture = self.capture_head("zoom_missing")
        result, actions = self.run_tool("zoom_image", {"session_id": "zoom_missing", "image_id": capture["image_id"]})
        self.assertFalse(result["ok"])
        self.assertIn("zoom_image needs argument(s) 'box'", result["error"])
        self.assertEqual(actions, [])
        # Unknown names on a **kwargs tool are refused before running (put_bottles-4: point_world was swallowed).
        with self.assertRaises(ValueError) as caught:
            self.runtime.submit("set_arm_to_grasp_position", {"arm": "left", "point_world": [0.0, 0.0, 1.0]})
        self.assertIn("has no argument(s) ['point_world']", str(caught.exception))
        with self.assertRaises(ValueError):
            self.runtime.submit("zoom_image", {"image_id": capture["image_id"], "u0": 1, "v0": 1, "u1": 300, "v1": 300})

    def test_check_reach_rejects_two_coordinate_points(self) -> None:
        result, actions = self.run_tool("check_reach", {"points_world": [[0.0, -0.1]]})
        self.assertFalse(result["ok"])
        self.assertIn("[x, y, z]", result["error"])
        self.assertEqual(actions, [])

    def test_adjust_refuses_fingertips_into_the_table(self) -> None:
        hand = np.asarray(self.observation["state"]["right_ee_pose"][:3], dtype=float)
        result, actions = self.run_tool("adjust_right_eef_pose_in_head_frame", {"z": 0.60 - hand[2]})
        self.assertFalse(result["ok"], result)
        self.assertIn("into the table", result["error"])
        self.assertEqual(actions, [])

    def test_diverged_simulation_is_named(self) -> None:
        def blow_up(observation, action):
            updated = apply_action(observation, action)
            q = np.asarray(updated["state"]["right_arm_joint_state"], dtype=np.float32)
            q[3] = np.float32(-58954.0)
            updated["state"]["right_arm_joint_state"] = q
            return updated
        result, self.observation, _ = drive_job(
            self.runtime, self.observation, "adjust_right_eef_pose_in_head_frame", {"x": 0.01},
            action_updater=blow_up)
        self.assertFalse(result["ok"], result)
        self.assertIn("SIMULATION DIVERGED", result["error"])

    def test_turn_into_a_joint_limit_is_named(self) -> None:
        from tools.util.motion_common import X5_JOINT_UPPER
        q = np.asarray(self.observation["state"]["right_arm_joint_state"], dtype=np.float32)
        q[5] = np.float32(X5_JOINT_UPPER[5] - 0.02)
        self.observation["state"]["right_arm_joint_state"] = q
        self.runtime.update_observation(self.observation)
        result, self.observation, _ = drive_job(
            self.runtime, self.observation, "adjust_right_eef_pose_in_head_frame", {"yaw": 5},
            action_updater=lambda observation, action: apply_action(observation, action))
        self.assertIn("joint limit", str(result.get("warning")) + str(result.get("error")), result)

    def test_slow_action_free_tool_does_not_block_the_evaluator_poll(self) -> None:
        import time as _time
        from unittest import mock
        import tools.check_reach as reach_tool
        slow = lambda *a, **k: (_time.sleep(4.0), {"reachable": True, "yaw_deg": 0.0, "max_joint_change_rad": 0.1})[1]
        with mock.patch.object(reach_tool, "best_reach", slow):
            request_id = self.runtime.submit("check_reach", {"points_world": [[0.0, -0.1, 0.8]], "arm": "right"})
            started = _time.monotonic()
            self.assertEqual(self.runtime.get_action(), [])
            self.assertLess(_time.monotonic() - started, 3.5)  # answered before the 4 s computation ended
            while not self.runtime.scheduler.job_status(request_id)["done"] and _time.monotonic() - started < 30:
                self.assertEqual(self.runtime.get_action(), [])  # the evaluator keeps polling; no action
            result = self.runtime.wait(request_id, 1.0)
        self.assertTrue(result["ok"], result)

    def test_check_reach_stops_at_its_time_budget(self) -> None:
        from unittest import mock
        import tools.check_reach as reach_tool
        with mock.patch.object(reach_tool, "TIME_BUDGET_S", -1.0):
            result, actions = self.run_tool("check_reach", {"points_world": [[0.0, -0.1, 0.8], [0.1, -0.1, 0.8]]})
        self.assertTrue(result["ok"], result)
        self.assertTrue(all("not_checked" in row for row in result["points"]), result)
        self.assertEqual(actions, [])

    def test_check_reach_one_arm(self) -> None:
        hand = self.observation["state"]["right_ee_pose"][:3]
        result, _ = self.run_tool("check_reach", {"points_world": [[float(hand[0]), float(hand[1]), float(hand[2]) - 0.15]],
                                                  "arm": "right"})
        self.assertTrue(result["ok"], result)
        self.assertIn("right", result["points"][0])
        self.assertNotIn("left", result["points"][0])

    def test_check_reach_tries_horizontal_fingers_where_fingers_down_fails(self) -> None:
        from unittest import mock
        import tools.check_reach as reach_tool
        unreachable = {"reachable": False, "yaw_deg": 0.0, "tilt_deg": 35.0, "position_error_m": 0.08,
                       "max_joint_change_rad": 1.0}
        with mock.patch.object(reach_tool, "best_reach", return_value=dict(unreachable)), \
                mock.patch.object(reach_tool, "ik_reach", side_effect=lambda ctx, arm, pose: {
                    "reachable": bool(pose[1] < 0.0), "position_error_m": 0.0 if pose[1] < 0.0 else 0.05,
                    "max_joint_change_rad": 0.5}):
            result, actions = self.run_tool("check_reach", {"points_world": [[-0.3, 0.05, 1.03]], "arm": "left"})
        self.assertTrue(result["ok"], result)
        self.assertEqual(actions, [])
        side = result["points"][0]["left"]["fingers_horizontal"]
        self.assertTrue(side["reachable"], side)
        self.assertEqual(side["fingers_toward"], "forward")  # hand behind the point: fingers point +y
        self.assertAlmostEqual(side["hand_target_m"][1], 0.05 - 0.12, places=3)
        self.assertIn("tilt_deg 90", side["how"])

    def test_35_push_straight(self) -> None:
        hand = np.asarray(self.observation["state"]["right_ee_pose"][:3], dtype=float)
        tip = hand - np.array([0.0, 0.0, 0.12 + 0.038])
        result, actions = self.run_tool("push_straight", {
            "arm": "right", "start": tip.tolist(), "end": (tip + [0.0, 0.03, 0.0]).tolist(),
            "approach_m": 0.03})
        if result["ok"]:
            self.assertEqual([s["stage"] for s in result["stages"]],
                             ["close_gripper", "approach", "lower", "push", "lift"])
            self.assertEqual(result["action_steps"], len(actions))
        else:  # out of reach for a fingers-down hand in the fixture pose: refused, no motion
            self.assertIn("cannot reach", result["error"])
            self.assertLessEqual(len(actions), 1)

    def test_36_return_arm_to_start(self) -> None:
        result, actions = self.run_tool("return_arm_to_start", {"arm": "right"})
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["tool"], "return_arm_to_start")

    def assert_nonzero_eef_adjust(self, name: str, arguments: dict) -> None:
        result, actions = self.run_tool(name, arguments)
        self.assert_motion(result, actions)
        start = np.asarray(result["start_eef_pose"][:3])
        target = np.asarray(result["target_eef_pose"][:3])
        self.assertGreater(float(np.linalg.norm(target - start)), 0.005)
        self.assertLessEqual(
            result["position_error_m"], result["position_tolerance_m"]
        )
        self.assertIn("observed_joint_position", result["tracking_trace"][0])

    def test_14_adjust_left_eef_pose_in_head_frame(self) -> None:
        self.assert_nonzero_eef_adjust(
            "adjust_left_eef_pose_in_head_frame", {"y": 0.015}
        )

    def test_15_adjust_right_eef_pose_in_head_frame(self) -> None:
        self.assert_nonzero_eef_adjust(
            "adjust_right_eef_pose_in_head_frame", {"y": 0.015}
        )

    def test_16_adjust_left_eef_pose_in_wrist_frame(self) -> None:
        self.assert_nonzero_eef_adjust(
            "adjust_left_eef_pose_in_wrist_frame", {"leftward": 0.015}
        )

    def test_17_adjust_right_eef_pose_in_wrist_frame(self) -> None:
        self.assert_nonzero_eef_adjust(
            "adjust_right_eef_pose_in_wrist_frame", {"leftward": 0.015}
        )

    def test_18_move_point_to_point(self) -> None:
        capture = self.capture_head("point_to_point")
        result, actions = self.run_tool(
            "move_point_to_point",
            {
                "session_id": "point_to_point",
                "image_id": capture["image_id"],
                "points": [{"u": 400, "v": 500}, {"u": 600, "v": 500}],
            },
        )
        self.assert_motion(result, actions)
        self.assertGreater(
            float(np.linalg.norm(result["delta_robodojo_env_m"])), 0.005
        )

    def test_19_move_tracked_point(self) -> None:
        capture = self.capture_head("move_tracked")
        tracked, track_actions = self.run_tool(
            "track_object_distance",
            {
                "session_id": "move_tracked",
                "image_id": capture["image_id"],
                "points": [{"name": "move_marker", "u": 500, "v": 500}],
            },
        )
        self.assertTrue(tracked["ok"], tracked)
        self.assertEqual(track_actions, [])
        result, actions = self.run_tool(
            "move_tracked_point",
            {
                "points": [
                    {
                        "name": "move_marker",
                        "target_xyz_m": ["?", "?", "?"],
                    }
                ],
                "max_steps": 40,
                "timeout_s": 15.0,
            },
        )
        self.assertTrue(result["ok"], result)
        self.assertGreater(len(actions), 0)
        self.assertEqual(set(actions), {"joint"})
        self.assertGreater(result["motion"]["action_steps"], 0)
        self.assertTrue(result["start_state_validation"]["ok"], result)
        self.assertTrue(result["motion"]["ok"], result)
        self.assertTrue(result["stability"]["ok"], result)
        self.assertTrue(result["final_constraints"]["ok"], result)
        self.assertTrue(result["post_execution_track_validation"]["ok"], result)
        self.assertTrue(result["final_anchor_ok"], result)
        self.assertTrue(Path(result["plan_record_path"]).is_file())

    def test_20_plan_eef_translation_to_uvd_point(self) -> None:
        result, actions = self.run_tool(
            "plan_eef_translation_to_uvd_point", self.common_click("translation")
        )
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["trajectory_waypoint_count"], 1)
        self.assertEqual(actions, [])

    def test_22_move_to_reach_point(self) -> None:
        result, actions = self.run_tool(
            "move_to_reach_point", self.common_click("reach")
        )
        self.assertEqual(result["ok"], result["already_reachable"])
        self.assertFalse(result["action_emitted"])
        self.assertEqual(actions, [])

    def test_23_measure_shoulder_distance(self) -> None:
        result, actions = self.run_tool(
            "measure_shoulder_distance", self.common_click("distance")
        )
        self.assertTrue(result["ok"], result)
        self.assertGreater(result["left_shoulder_to_object_m"], 0.0)
        self.assertIn(result["recommended_arm"], ("left", "right"))
        self.assertEqual(actions, [])

    def test_24_plan_grasp_point_filter_rgbd_lite(self) -> None:
        self.observation = top_down_grasp_observation()
        self.runtime.update_observation(self.observation)
        result, actions = self.run_tool(
            "plan_grasp_point_filter_rgbd_lite", self.common_click("grasp_lite")
        )
        self.assertTrue(result["ok"], result)
        self.assertEqual(
            result["planner_variant"],
            "rgbd_lite_1120_volume_paired_x5_ik",
        )
        self.assertEqual(result["candidate_count"], 1120)
        surface_anchor = result["plan_audit"]["surface_anchor"]
        self.assertEqual(
            surface_anchor["selection"],
            "original_visible_depth_click_for_vertical_pinch",
        )
        self.assertAlmostEqual(surface_anchor["diameter_m"], 0.030)
        self.assertGreater(surface_anchor["sphere_surface_point_count"], 0)
        self.assertEqual(result["input_pixel_uv"], [16, 12])
        self.assertEqual(result["pixel_uv"], surface_anchor["selected_pixel_uv"])
        self.assertGreater(result["grasp_vol_cm3"], 0.0)
        self.assertLessEqual(result["overlap_vol_cm3"], 0.30)
        self.assertLess(result["inflated_overlap_vol_cm3"], 1.6)
        validation = result["ik_solution"]["volume_validation"]
        self.assertTrue(validation["ok"], validation)
        self.assertTrue(validation["ideal_ok"], validation)
        self.assertTrue(validation["final_q_fk_ok"], validation)
        self.assertEqual(
            result["execution_pose_source"],
            "capture_calibrated_fk_of_signed_final_q",
        )
        np.testing.assert_allclose(
            [*result["eef_pose"]["pos"], *result["eef_pose"]["quat"]],
            result["ik_solution"]["final_q_fk_pose"],
            atol=1e-10,
        )
        self.assertAlmostEqual(
            result["grasp_vol_cm3"],
            validation["final_q_fk"]["grasp_vol_cm3"],
        )
        self.assertAlmostEqual(
            result["robust_grasp_vol_cm3"],
            min(
                validation["ideal"]["grasp_vol_cm3"],
                validation["final_q_fk"]["grasp_vol_cm3"],
            ),
        )
        self.assertTrue(result["gripper_visualization"]["ok"], result)
        self.assertEqual(result["gripper_visualization"]["color"], "red")
        self.assertGreater(
            result["gripper_visualization"]["visible_pixel_count"], 0
        )
        self.assertTrue(result["render_image"].startswith("data:image/png;base64,"))
        three_views = result["grasp_plan_three_views_metadata"]
        self.assertTrue(three_views["ok"], three_views)
        self.assertEqual(
            [view["name"] for view in three_views["views"]],
            ["front", "side", "top"],
        )
        self.assertTrue(three_views["metrics_match_planner"], three_views)
        self.assertEqual(three_views["opening_query_version"],
                         result["grip_fit"]["opening_query_version"])
        self.assertEqual(three_views["surface_query_radius_cells"], 0)
        self.assertTrue(result["grip_fit"]["raw_surface_evidence"]["ok"])
        self.assertFalse(result["grip_fit"]["raw_surface_evidence"]["raw_voxel_proxy_is_material_volume"])
        self.assertFalse(three_views["segmentation_used"])
        self.assertFalse(three_views["simulator_geometry_used"])
        self.assertTrue(Path(result["render_image_3d_path"]).is_file())
        self.assertEqual(
            result["render_image_3d"], result["render_image_3d_path"]
        )
        self.assertEqual(
            result["3d_point_render"], result["render_image_3d_path"]
        )
        self.assertEqual(
            result["debug_images"]["rgbd_mesh_three_views"],
            result["render_image_3d_path"],
        )
        self.assertTrue(
            result["grasp_volume_three_views"].startswith(
                "data:image/png;base64,"
            )
        )
        self.assertEqual(actions, [])

    def test_25_plan_press_point(self) -> None:
        result, actions = self.run_tool(
            "plan_press_point", self.common_click("press")
        )
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["trajectory_waypoint_count"], 2)
        self.assertEqual(actions, [])

    def test_26_exec_plan_pose(self) -> None:
        self.observation = top_down_grasp_observation()
        self.runtime.update_observation(self.observation)
        click = self.common_click("execute")
        plan, _actions = self.run_tool(
            "plan_grasp_point_filter_rgbd_lite", click
        )
        gripper_before = self.observation["state"][
            f"{plan['arm']}_ee_joint_state"
        ].copy()
        result, actions = self.run_tool(
            "exec_plan_pose",
            {"session_id": "execute", "plan_id": plan["plan_id"]},
        )
        self.assert_motion(result, actions)
        self.assertEqual(result["trajectory_digest"], plan["trajectory_digest"])
        self.assertEqual(len(result["segments_executed"]), 2)
        from tools.util.motion_common import hand_axes_world
        from tools.util.compact import compact
        observed_pose = self.runtime.world.eef_pose_list(plan["arm"])
        np.testing.assert_allclose(result["observed_eef_pose"], observed_pose)
        self.assertEqual(result["hand_axes_world"], hand_axes_world(observed_pose))
        self.assertEqual(compact(result)["hand_axes_world"], hand_axes_world(observed_pose))
        self.assertEqual(plan["planned_hand_axes_world"], hand_axes_world(plan["planned_eef_pose"]))
        self.assertEqual(result["position_tolerance_m"], 0.012)
        self.assertEqual(
            result["execution_controller"],
            "immutable_joint_target_replay",
        )
        self.assertEqual(result["exec_sequence"], "move_only")
        self.assertEqual(result["compat_gripper_transition"], "preserve")
        self.assertFalse(result["gripper_transition_handled"])
        self.assertEqual(result["gripper_transitions"], [])
        np.testing.assert_allclose(result["gripper_qpos_before"], gripper_before)
        np.testing.assert_allclose(result["gripper_qpos_after"], gripper_before)
        np.testing.assert_allclose(
            self.observation["state"][f"{plan['arm']}_ee_joint_state"],
            gripper_before,
        )
        self.assertTrue(
            all(
                segment["position_error_m"]
                <= result["position_tolerance_m"]
                for segment in result["segments_executed"]
            ),
            result,
        )
        self.assertTrue(
            all(
                segment["joint_target_source"]
                == "signed_planned_joint_target"
                for segment in result["segments_executed"]
            ),
            result,
        )
        self.assertEqual(
            result["segments_executed"][-1]["target_pose_source"],
            "capture_calibrated_fk_of_signed_final_q",
        )
        self.assertEqual(
            result["segments_executed"][-1][
                "control_tracking_position_error_m"
            ],
            result["segments_executed"][-1]["position_error_m"],
        )
        np.testing.assert_allclose(
            result["segments_executed"][-1]["target_pose"],
            [*plan["eef_pose"]["pos"], *plan["eef_pose"]["quat"]],
            atol=1e-10,
        )

    def test_exec_replays_signed_targets_with_slow_joint_tracking(self) -> None:
        self.observation = top_down_grasp_observation()
        self.runtime.update_observation(self.observation)
        plan, _actions = self.run_tool(
            "plan_grasp_point_filter_rgbd_lite",
            self.common_click("execute_slow_tracking"),
        )
        # Exercise slow servo tracking from a nearby, measured starting state.
        # The downward fixture requires a much longer wrist rotation than the
        # old upward-looking scene; its full 0.4-gain transit exceeds the hard
        # 50-action budget before the second waypoint. Keep that budget intact.
        warm_start = {
            key: np.asarray(self.observation["state"][key]).copy()
            for key in ("left_arm_joint_state", "right_arm_joint_state",
                        "left_ee_joint_state", "right_ee_joint_state")
        }
        arm_key = f"{plan['arm']}_arm_joint_state"
        warm_start[arm_key] = .4 * np.asarray(plan["ik_solution"]["safe_q"])
        self.observation = apply_action(self.observation, warm_start)
        self.runtime.update_observation(self.observation)

        def slow_tracking(observation, action):
            return apply_action_fraction(observation, action, fraction=0.4)

        with patch(
            "tools.exec_plan_pose."
            "solve_calibrated_x5_ik",
            side_effect=AssertionError(
                "exec must not resolve IK for a signed joint target"
            ),
        ) as runtime_ik:
            result, self.observation, action_types = drive_job(
                self.runtime,
                self.observation,
                "exec_plan_pose",
                {
                    "session_id": "execute_slow_tracking",
                    "plan_id": plan["plan_id"],
                },
                action_updater=slow_tracking,
            )

        self.assertTrue(result["ok"], result)
        self.assertEqual(runtime_ik.call_count, 0)
        self.assertTrue(action_types)
        self.assertTrue(all(kind == "joint" for kind in action_types))
        self.assertGreater(result["action_steps"], 2)
        for segment in result["segments_executed"]:
            self.assertEqual(
                segment["joint_target_source"],
                "signed_planned_joint_target",
            )
            self.assertLessEqual(
                segment["terminal_joint_error_rad"],
                segment["joint_settle_tolerance_rad"],
            )

    def test_exec_reports_blocked_signed_joint_target(self) -> None:
        self.observation = top_down_grasp_observation()
        self.runtime.update_observation(self.observation)
        plan, _actions = self.run_tool(
            "plan_grasp_point_filter_rgbd_lite",
            self.common_click("execute_blocked_target"),
        )

        def ignore_joint_motion(observation, action):
            updated = deepcopy(observation)
            for key, value in action.items():
                updated["action"][key] = np.asarray(value).copy()
            return updated

        result, self.observation, action_types = drive_job(
            self.runtime,
            self.observation,
            "exec_plan_pose",
            {
                "session_id": "execute_blocked_target",
                "plan_id": plan["plan_id"],
            },
            action_updater=ignore_joint_motion,
        )
        self.assertFalse(result["ok"], result)
        self.assertTrue(action_types)
        segment = result["segments_executed"][-1]
        self.assertEqual(segment["stop_reason"], "joint_target_blocked")
        from tools.util.motion_common import hand_axes_world
        observed_pose = self.runtime.world.eef_pose_list(plan["arm"])
        np.testing.assert_allclose(result["observed_eef_pose"], observed_pose)
        self.assertEqual(result["hand_axes_world"], hand_axes_world(observed_pose))
        self.assertNotEqual(result["hand_axes_world"], plan["planned_hand_axes_world"])
        self.assertGreater(
            segment["max_joint_tracking_error_rad"],
            segment["joint_tracking_blocked_threshold_rad"],
        )

    def test_27_set_arm_to_grasp_position(self) -> None:
        displaced_q = np.array(
            [0.08, 0.10, -0.16, 0.06, -0.08, 0.04], dtype=np.float32
        )
        for side in ("left", "right"):
            reference_q = np.asarray(
                self.observation["state"][f"{side}_arm_joint_state"]
            )
            reference_pose = np.asarray(
                self.observation["state"][f"{side}_ee_pose"]
            )
            self.observation["state"][f"{side}_arm_joint_state"] = (
                displaced_q.copy()
            )
            self.observation["action"][f"{side}_arm_joint_state"] = (
                displaced_q.copy()
            )
            self.observation["state"][f"{side}_ee_pose"] = (
                calibrated_pose_for_joints(
                    reference_q,
                    reference_pose,
                    displaced_q,
                ).astype(np.float32)
            )
        self.runtime.update_observation(self.observation)
        result, actions = self.run_tool(
            "set_arm_to_grasp_position",
            {
                "arm": "both",
                "keep_ori_arm": "none",
                "gripper": "open",
                "max_dq_per_step": 0.2,
            },
        )
        self.assert_motion(result, actions)
        self.assertEqual(result["arms"], ["left", "right"])
        self.assertLessEqual(result["max_abs_error_rad"], result["tolerance_rad"])

    def test_return_home_does_not_replay_a_press_stroke(self) -> None:
        from unittest import mock
        hand_z = float(self.observation["state"]["right_ee_pose"][2])
        q = list(self.observation["state"]["right_arm_joint_state"])
        stroke = [{"qpos": q, "hand_z": hand_z - 0.03, "tool": "joint_command"},  # newest first: the press bottom
                  {"qpos": q, "hand_z": hand_z + 0.02, "tool": "joint_command"},
                  {"qpos": q, "hand_z": hand_z - 0.01, "tool": "joint_command"}]
        with mock.patch.object(type(self.runtime.world), "arm_retrace_waypoints",
                               lambda world, side, *a, **k: [dict(e) for e in stroke] if side == "right" else []):
            result, self.observation, _ = drive_job(
                self.runtime, self.observation, "return_arm_to_start", {"arm": "right"})
        self.assertEqual(result["retrace_waypoints_available_by_arm"]["right"], 1, result)

    def test_set_arm_retraces_real_deep_grasp_path_before_neutral(self) -> None:
        safe_q = np.array(
            [-1.46428, 3.80132, 4.57430, -3.16735, -1.12348, -2.44564],
            dtype=np.float32,
        )
        deep_q = np.array(
            [-0.96083, 3.41994, 4.28726, -2.18490, 1.19705, -2.15099],
            dtype=np.float32,
        )

        outward = [
            *np.linspace(np.zeros(6), safe_q, 31, dtype=np.float32)[1:],
            *np.linspace(safe_q, deep_q, 17, dtype=np.float32)[1:],
        ]
        for waypoint in outward:
            action = self.runtime.world.make_joint_action(left_arm=waypoint)
            self.runtime.world.mark_action_dispatched(
                action,
                tool_name="exec_plan_pose",
            )
            self.observation = apply_action(self.observation, action)
            self.runtime.update_observation(self.observation)

        unlocked = False
        commands: list[np.ndarray] = []

        def block_direct_neutral_path(observation, action):
            nonlocal unlocked
            current = np.asarray(
                observation["state"]["left_arm_joint_state"],
                dtype=np.float64,
            )
            command = np.asarray(
                action["left_arm_joint_state"], dtype=np.float64
            )
            commands.append(command.copy())
            # The real failure released only when the final grasp descent was
            # reversed: J4 and J5 first move away from the direct-zero route.
            if command[3] < current[3] - 1.0e-3 and command[4] < current[4] - 1.0e-3:
                unlocked = True
            updated = apply_action(observation, action)
            if not unlocked:
                observed_q = np.asarray(
                    updated["state"]["left_arm_joint_state"],
                    dtype=np.float32,
                )
                observed_q[3:5] = current[3:5]
                updated["state"]["left_arm_joint_state"] = observed_q
                updated["state"]["left_ee_pose"] = calibrated_pose_for_joints(
                    current,
                    observation["state"]["left_ee_pose"],
                    observed_q,
                ).astype(np.float32)
            return updated

        result, self.observation, action_types = drive_job(
            self.runtime,
            self.observation,
            "set_arm_to_grasp_position",
            {
                "arm": "left",
                "gripper": "keep",
                "max_dq_per_step": 0.12,
                "timeout_s": 45.0,
            },
            action_updater=block_direct_neutral_path,
        )
        self.assertTrue(result["ok"], result)
        self.assertTrue(unlocked)
        self.assertTrue(result["retrace_used"], result)
        self.assertEqual(
            result["retrace_source"],
            "policy_recorded_evaluator_observed_qpos",
        )
        self.assertGreater(result["retrace_waypoints_completed"], 1)
        self.assertEqual(set(action_types), {"joint"})
        self.assertLess(commands[0][3], deep_q[3])
        self.assertLess(commands[0][4], deep_q[4])
        self.assertLessEqual(
            result["max_abs_error_rad"], result["tolerance_rad"]
        )
        self.assertEqual(
            self.runtime.world.arm_retrace_waypoints(
                "left",
                np.zeros(6),
                anchor_tolerance_rad=0.12,
                max_waypoints=56,
            ),
            [],
        )

    def test_set_arm_reports_the_specific_blocked_joint(self) -> None:
        reference_q = np.asarray(
            self.observation["state"]["left_arm_joint_state"]
        )
        reference_pose = np.asarray(
            self.observation["state"]["left_ee_pose"]
        )
        displaced = np.array(
            [0.30, 0.25, 0.20, -0.50, 0.15, -0.10], dtype=np.float32
        )
        self.observation["state"]["left_arm_joint_state"] = displaced.copy()
        self.observation["action"]["left_arm_joint_state"] = displaced.copy()
        self.observation["state"]["left_ee_pose"] = calibrated_pose_for_joints(
            reference_q,
            reference_pose,
            displaced,
        ).astype(np.float32)
        self.runtime.update_observation(self.observation)

        def freeze_j4(observation, action):
            current_j4 = float(
                observation["state"]["left_arm_joint_state"][3]
            )
            updated = apply_action(observation, action)
            observed_q = np.asarray(
                updated["state"]["left_arm_joint_state"], dtype=np.float32
            )
            observed_q[3] = current_j4
            updated["state"]["left_arm_joint_state"] = observed_q
            updated["state"]["left_ee_pose"] = calibrated_pose_for_joints(
                observation["state"]["left_arm_joint_state"],
                observation["state"]["left_ee_pose"],
                observed_q,
            ).astype(np.float32)
            return updated

        result, self.observation, _action_types = drive_job(
            self.runtime,
            self.observation,
            "set_arm_to_grasp_position",
            {"arm": "left", "timeout_s": 45.0},
            action_updater=freeze_j4,
        )
        self.assertFalse(result["ok"], result)
        self.assertEqual(result["stop_reason"], "joint_tracking_blocked")
        self.assertEqual(result["failure_stage"], "final_neutral_servo")
        self.assertEqual(
            [entry["name"] for entry in result["stalled_joints_by_arm"]["left"]],
            ["J4"],
        )
        self.assertIn("left:J4", result["error"])

    def test_28_reset_body(self) -> None:
        self.assert_unsupported("reset_body", {})

    def assert_rejects_without_motion(self, name, arguments, error):
        result, actions = self.run_tool(name, arguments)
        self.assertFalse(result["ok"], result)
        self.assertIn(error, result["error"])
        self.assertEqual(actions, [])

    def test_43_side_grasp_container(self):
        self.assert_rejects_without_motion("side_grasp_container", {
            "arm": "invalid", "center_world": [0.2, 0.1, 0.9], "radius_m": 0.02,
            "image_id": "missing", "session_id": "acceptance"}, "arm must")

    def test_44_pour_held_container(self):
        self.assert_rejects_without_motion("pour_held_container", {
            "arm": "right", "target_xy": [0.2, 0.1], "target_rim_z": 0.9,
            "target_radius_m": 0.04, "mouth_world": [0.2, 0.1, 1.0],
            "session_id": "acceptance", "tilt_deg": 180}, "tilt_deg")

    def test_45_pick_thin_slab(self):
        with self.assertRaisesRegex(ValueError, "unsupported"):
            self.runtime.submit("pick_thin_slab", {"image_id": "missing", "u": 500, "v": 500, "unsupported": True})
        self.assertEqual(self.runtime.get_action(), [])

    def test_46_hand_over_slab(self):
        self.assert_rejects_without_motion("hand_over_slab", {"arm": "invalid"}, "arm must")

    def test_47_insert_slab(self):
        with self.assertRaisesRegex(ValueError, "unsupported"):
            self.runtime.submit("insert_slab", {"image_id": "missing", "u": 500, "v": 500, "unsupported": True})
        self.assertEqual(self.runtime.get_action(), [])

    def test_48_press_down(self):
        self.assert_rejects_without_motion("press_down", {
            "image_id": "missing", "u": 500, "v": 500, "arm": "invalid"}, "arm must")

    def test_49_measure_planar_pose(self):
        capture = self.capture_head("planar")
        result, actions = self.run_tool("measure_planar_pose", {
            "session_id": "planar", "image_id": capture["image_id"],
            "x_range": [-0.08, 0.08], "y_range": [-0.06, 0.06],
            "resolution_m": 0.01, "points_world": [[0.0, 0.0]],
        })
        self.assertTrue(result["ok"], result)
        self.assertEqual(actions, [])
        self.assertTrue(result["image_id"])
        self.assertNotEqual(result["image_id"], capture["image_id"])
        self.assertEqual(result["grid_size_cells"], [16, 12])
        self.assertTrue(Path(result["top_down_rgb_path"]).is_file())
        self.assertTrue(Path(result["top_down_height_path"]).is_file())
        self.assertEqual(len(result["points"]), 1)

    def test_50_push_supported(self):
        self.assert_rejects_without_motion("push_supported", {
            "arm": "invalid", "start": [0.2, 0.1, 0.9],
            "end": [0.21, 0.1, 0.9],
        }, "arm must")

    def test_51_press_cycle(self):
        self.assert_rejects_without_motion("press_cycle", {
            "image_id": "missing", "u": 500, "v": 500, "arm": "invalid",
        }, "arm must")

    def test_manifest_has_exactly_one_case_per_public_tool(self) -> None:
        methods = {
            name.removeprefix("test_").split("_", 1)[1]
            for name in dir(type(self))
            if name.startswith("test_")
            and name[5:7].isdigit()
        }
        self.assertEqual(methods, set(PUBLIC_TOOLS))

    def test_cartesian_servo_reports_blocked_joint_tracking(self) -> None:
        def ignore_joint_motion(observation, action):
            updated = deepcopy(observation)
            for key, value in action.items():
                updated["action"][key] = np.asarray(value).copy()
            return updated

        request_id = self.runtime.submit(
            "adjust_right_eef_pose_in_head_frame", {"y": 0.03}
        )
        actions = []
        for _ in range(16):
            pending = self.runtime.get_action()
            if pending:
                self.assertEqual(len(pending), 1)
                actions.append(pending[0])
                self.observation = ignore_joint_motion(
                    self.observation, pending[0]
                )
                self.runtime.update_observation(self.observation)
            if self.runtime.scheduler.job_status(request_id)["done"]:
                break
        result = self.runtime.wait(request_id, 0.1)
        self.assertFalse(result["ok"], result)
        self.assertEqual(result["stop_reason"], "joint_tracking_blocked")
        self.assertGreater(
            result["max_joint_tracking_error_rad"],
            result["joint_tracking_blocked_threshold_rad"],
        )
        self.assertGreater(len(actions), 1)

    def test_cartesian_servo_stops_a_creeping_hand(self) -> None:
        # The hand creeps 0.02 mm per step toward the target: every step "improves", but the
        # servo must stop as stalled instead of spending its whole step budget.
        def hold(observation, action):
            updated = deepcopy(observation)
            for key, value in action.items():
                updated["action"][key] = np.asarray(value).copy()
            return updated

        start = np.asarray(self.observation["state"]["right_ee_pose"][:3], dtype=float)
        probe, self.observation, _ = drive_job(
            self.runtime, self.observation, "adjust_right_eef_pose_in_head_frame", {"y": 0.03},
            action_updater=hold)
        direction = np.asarray(probe["target_eef_pose"][:3], dtype=float) - start
        direction /= np.linalg.norm(direction)

        def creep(observation, action):
            updated = hold(observation, action)
            pose = np.asarray(updated["state"]["right_ee_pose"], dtype=np.float32)
            pose[:3] += (direction * 2e-5).astype(np.float32)
            updated["state"]["right_ee_pose"] = pose
            return updated

        result, self.observation, actions = drive_job(
            self.runtime, self.observation, "adjust_right_eef_pose_in_head_frame", {"y": 0.03},
            action_updater=creep)
        self.assertFalse(result["ok"], result)
        self.assertIn(result["stop_reason"], ("tracking_stalled", "joint_tracking_blocked"))
        self.assertLessEqual(len(actions), 25)

    def test_adjust_warns_when_the_held_object_slides_in_the_grip(self) -> None:
        self.observation["state"]["right_ee_joint_state"] = np.asarray([0.30], dtype=np.float32)
        self.runtime.update_observation(self.observation)

        def squeeze(observation, action):
            updated = apply_action(observation, action)
            q = float(np.asarray(observation["state"]["right_ee_joint_state"]).ravel()[0])
            updated["state"]["right_ee_joint_state"] = np.asarray([max(0.24, q - 0.01)], dtype=np.float32)
            return updated

        # A blocked aperture alone does not establish a grasp: the hand must have
        # received a close command before the move, as the current public contract requires.
        with patch.object(self.runtime.world, "gripper_command_latch", return_value=0.0):
            result, self.observation, _ = drive_job(
                self.runtime, self.observation, "adjust_right_eef_pose_in_head_frame", {"z": -0.02},
                action_updater=squeeze)
        self.assertIn("slid or turned in the grip", str(result.get("warning")), result)

    def test_exec_rejects_unsupported_action_limit_without_actions(self) -> None:
        for key in ("max_actions", "max_steps"):
            with self.subTest(key=key):
                result, actions = self.run_tool(
                    "exec_plan_pose",
                    {"session_id": "reject_limit", "plan_id": "missing_plan",
                     "arm": "left", key: 25},
                )
                self.assertFalse(result["ok"], result)
                self.assertIn(key, result["error"])
                self.assertIn("nothing was done", result["error"])
                self.assertEqual(actions, [])
                self.assertEqual(result["observation"]["feed"], "left_wrist")

    def test_failed_exec_still_returns_requested_wrist_image(self) -> None:
        result, actions = self.run_tool(
            "exec_plan_pose",
            {
                "session_id": "failed_exec_capture",
                "plan_id": "missing_plan",
                "arm": "left",
            },
        )
        self.assertFalse(result["ok"], result)
        self.assertEqual(actions, [])
        self.assertEqual(result["observation"]["feed"], "left_wrist")
        self.assertEqual(
            result["exit_capture_skill"], "capture_left_wrist_camera"
        )


if __name__ == "__main__":
    unittest.main()
