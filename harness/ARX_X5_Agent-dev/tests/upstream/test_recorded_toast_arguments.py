"""Historical toast calls must remain rejected by the public tool boundary."""

import pytest

from tools.util.registry import validate_submission


@pytest.mark.parametrize("tool,arguments,unknown", [
    ("return_arm_to_start", {"help": True}, "help"),
    ("plan_grasp_point_filter_rgbd_lite",
     {"session_id": "s", "image_id": "image", "u": 470, "v": 404,
      "tilt_deg": 60}, "tilt_deg"),
])
def test_recorded_swallowed_arguments_now_fail_before_dispatch(tool, arguments, unknown):
    with pytest.raises(ValueError, match=unknown):
        validate_submission(tool, arguments)


def test_grasp_cone_argument_is_still_supported():
    arguments = {"session_id": "s", "image_id": "image", "u": 470, "v": 404,
                 "max_tilt_deg": 30, "plan_arm": "right"}
    assert validate_submission("plan_grasp_point_filter_rgbd_lite", arguments) == {
        **arguments, "seed": 42,
    }
