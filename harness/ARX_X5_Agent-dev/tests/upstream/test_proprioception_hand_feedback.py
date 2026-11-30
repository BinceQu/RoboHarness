from copy import deepcopy
from math import sqrt
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

from tools.read_proprioception import read_proprioception
from tools.util.compact import compact


class ProprioceptionFeedbackTests(unittest.TestCase):
    def output(self, left, right):
        state = {'sequence': 2, 'episode_id': 'episode', 'render_joint_positions': {},
                 'public_state': {'left_ee_pose': left, 'right_ee_pose': right,
                                  'left_ee_joint_state': [1.0], 'right_ee_joint_state': [0.0]}}
        original = deepcopy(state)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runtime = SimpleNamespace(root=root, session_id='session',
                adapter=SimpleNamespace(connected=Mock(return_value=True)),
                body_renderer=SimpleNamespace(save=Mock()),
                history=SimpleNamespace(image=Mock(return_value={'path': str(root/'view.png')})))
            with patch('tools.read_proprioception.publish_state', return_value=(root, state)), \
                    patch('tools.read_proprioception.latest_link'), \
                    patch.dict('sys.modules', {'tools.util.render': SimpleNamespace(BodyViewRenderer=Mock())}):
                result = read_proprioception(runtime)
            self.assertEqual(state, original)
            runtime.body_renderer.save.assert_called_once()
            return compact(result)

    def test_measured_axes_survive_printed_output_for_both_arms(self):
        home = [-0.3, -0.35, 0.92, sqrt(0.5), 0.0, 0.0, sqrt(0.5)]
        down = [0.3, -0.1, 0.9, sqrt(0.5), 0.0, sqrt(0.5), 0.0]
        printed = self.output(home, down)
        self.assertEqual(printed['pose_format'], 'world xyz_m + quaternion wxyz')
        self.assertEqual(printed['left']['hand_axes_world']['fingers'], [0.0, 1.0, 0.0])
        self.assertEqual(printed['right']['hand_axes_world']['fingers'], [0.0, 0.0, -1.0])
        self.assertEqual(printed['left']['hand_axes_world']['jaw'], [-1.0, 0.0, 0.0])
        self.assertEqual(printed['right']['observed_eef_pose'][:3], down[:3])
        self.assertEqual(printed['left']['aperture'], 1.0)
        self.assertEqual(printed['right']['aperture'], 0.0)

    def test_missing_or_invalid_pose_does_not_invent_axes(self):
        for pose in (None, [], [0]*6, [0]*7, [0, 0, 0, float('nan'), 0, 0, 0]):
            with self.subTest(pose=pose):
                result = self.output(pose, [0, 0, 0, 1, 0, 0, 0])
                self.assertIn('error', result['left'])
                self.assertNotIn('hand_axes_world', result['left'])


if __name__ == '__main__':
    unittest.main()
