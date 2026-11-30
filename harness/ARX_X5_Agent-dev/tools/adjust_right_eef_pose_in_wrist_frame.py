from __future__ import annotations


from tools.util.motion_common import _eef_adjust


def adjust_right_eef_pose_in_wrist_frame(
    ctx,
    forward: float = 0.0,
    leftward: float = 0.0,
    upward: float = 0.0,
    roll: float = 0.0,
    pitch: float = 0.0,
    yaw: float = 0.0,
    pos_tol: float | None = None,
    ori_tol_deg: float = 3.0,
    max_steps: int = 240,
    timeout_s: float = 60.0,
):
    """Move the right hand by a relative offset in its wrist-camera axes.

    forward/upward/leftward (meters) are axes of the right wrist camera at the start of
    the call; roll/pitch/yaw (degrees) rotate the hand about its own axes. Same speed and
    result fields as adjust_right_eef_pose_in_head_frame. No collision checking.
    """
    yield from _eef_adjust(
        ctx,
        tool_name="adjust_right_eef_pose_in_wrist_frame",
        arm="right",
        frame="wrist",
        forward=forward,
        upward=upward,
        leftward=leftward,
        x=None,
        y=None,
        z=None,
        roll=roll,
        pitch=pitch,
        yaw=yaw,
        pos_tol=pos_tol,
        ori_tol_deg=ori_tol_deg,
        max_steps=max_steps,
        timeout_s=timeout_s,
    )


if __name__ == "__main__":
    from tools.util.cli import run_cli

    run_cli(
        "adjust_right_eef_pose_in_wrist_frame", adjust_right_eef_pose_in_wrist_frame
    )
