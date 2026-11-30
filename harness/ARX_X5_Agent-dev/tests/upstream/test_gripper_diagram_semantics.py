"""A robot-only cross section must not imply that an object is held."""

from unittest.mock import patch

import cv2
import pytest

from tools.util.x5_gripper_visualization import render_x5_grasp_volume_three_views


@pytest.mark.parametrize("aperture", [0.0, 1.0])
def test_robot_only_diagram_labels_are_visible_and_fit(tmp_path, aperture):
    path = tmp_path / "geometry.png"
    with patch.object(cv2, "putText", wraps=cv2.putText) as draw:
        result = render_x5_grasp_volume_three_views(
            gripper_qpos=[aperture], output_path=path
        )
    assert result["ok"], result
    assert result["view_semantics"] == "robot_geometry_only_not_occupancy"
    assert result["scene_objects_rendered"] is False
    labels = [c.args[1] for c in draw.call_args_list]
    assert any("GEOMETRY ONLY - NOT A CAMERA VIEW" in s for s in labels)
    assert any("NOT a held object" in s for s in labels)
    for c in draw.call_args_list:
        canvas, text, (x, y), font, size, color, thickness = c.args[:7]
        (width, height), baseline = cv2.getTextSize(text, font, size, thickness)
        assert 0 <= x and x + width <= canvas.shape[1], text
        assert y - height >= 0 and y + baseline <= canvas.shape[0], text
    image = cv2.imread(str(path))
    assert image.shape == (500, 1200, 3)
    assert (image[460:490, 24:1100] < 100).any()
