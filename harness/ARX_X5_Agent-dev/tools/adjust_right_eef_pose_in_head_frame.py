from __future__ import annotations


from tools.util.motion_common import _eef_adjust


def adjust_right_eef_pose_in_head_frame(
    ctx,
    forward: float | None = None,
    upward: float | None = None,
    leftward: float | None = None,
    x: float | None = None,
    y: float | None = None,
    z: float | None = None,
    roll: float = 0.0,
    pitch: float = 0.0,
    yaw: float = 0.0,
    yaw_world: float = 0.0,
    tilt_deg: float = 0.0,
    tilt_toward: str | list | None = None,
    pos_tol: float | None = None,
    ori_tol_deg: float = 3.0,
    max_steps: int = 240,
    timeout_s: float = 60.0,
):
    """Move the right hand by a relative offset, servoing on measured poses.

    x/y/z (meters) are WORLD axes, the same frame as every pose and 3D point you read:
    +x = right side of the head image, +y = forward (away from the robot), +z = up.
    forward/upward/leftward (meters) are head-camera axes instead; use one family.
    roll/pitch/yaw (degrees) rotate the hand about its own axes: roll about the finger
    direction (fingers down: a turn about vertical, like a screwdriver), pitch about the
    jaw-closing axis (tilts the fingers; a held object pivots between the pads and slips out
    unless it rests on a support), yaw about the third axis (tilts a held object with the jaws:
    use it to tilt or pour what you hold, after lifting it clear of the table).
    yaw_world (degrees) turns the hand about the vertical world axis, counter-clockwise seen
    from above: a held object keeps its tilt and turns in the table plane.
    tilt_deg + tilt_toward ("forward"/"back"/"left"/"right" or a world [dx, dy]) apply an
    incremental world-axis rotation about cross(normalized [dx, dy, 0], world +z).
    A positive angle tilts DOWNWARD fingers toward that horizontal direction; this is not
    an absolute target direction. With fingers already pointing forward (world +y),
    +90 deg toward forward points UP, whereas -90 deg points DOWN. Check the current
    `hand_axes_world` before choosing the sign; it also reports the direction after moving.
    Cost: moves over 4 cm or 15 deg run fast first, then finish precisely: about 10-20 steps
    per 10 cm and 20-40 steps per 90 deg (holding something: slower; a pure roll turns the
    wrist joint directly, ~11 steps per 90 deg); the final precise
    part moves only 1-2 mm per step. A pure translation that arrives with a few degrees of
    orientation drift returns ok with a `warning`.
    pos_tol (m) defaults to a quarter of the requested move, 3..6 mm.
    `moved_world_m` reports the achieved offset; `error` says how far it stopped and why.
    No collision checking: inspect clearance before translating or rotating. Raise a held
    object for clearance only when the task permits lifting; otherwise maintain its
    allowed height and use small observed motions. Do not lift merely to verify a grasp
    when lifting is forbidden: inspect current wrist/head images instead.
    """
    yield from _eef_adjust(
        ctx,
        tool_name="adjust_right_eef_pose_in_head_frame",
        arm="right",
        frame="head",
        forward=forward,
        upward=upward,
        leftward=leftward,
        x=x,
        y=y,
        z=z,
        roll=roll,
        pitch=pitch,
        yaw=yaw,
        yaw_world=yaw_world,
        tilt_deg=tilt_deg,
        tilt_toward=tilt_toward,
        pos_tol=pos_tol,
        ori_tol_deg=ori_tol_deg,
        max_steps=max_steps,
        timeout_s=timeout_s,
    )


if __name__ == "__main__":
    from tools.util.cli import run_cli

    run_cli("adjust_right_eef_pose_in_head_frame", adjust_right_eef_pose_in_head_frame)
