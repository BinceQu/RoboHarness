"""Send exactly one complete 14-value absolute joint action to the evaluator.

Six radians plus one normalized gripper value per arm. No IK, hidden motion,
reset, simulator access, automatic repeat or collision checking occurs.
"""

import math
from tools.util.x5_kinematics import X5_JOINT_LOWER, X5_JOINT_UPPER

JOINT_LIMIT_SLACK = 0.02

KEYS = {
    "left_arm_joint_state": 6,
    "left_ee_joint_state": 1,
    "right_arm_joint_state": 6,
    "right_ee_joint_state": 1,
}


def validate_command(action):
    if not isinstance(action, dict) or set(action) != set(KEYS):
        given = sorted(action) if isinstance(action, dict) else []
        missing = [k for k in KEYS if k not in given]
        extra = [k for k in given if k not in KEYS]
        raise ValueError(
            "Supply all four joint-state fields; exactly 14 scalars: "
            '{"action": {"left_arm_joint_state": [6], "left_ee_joint_state": [1], '
            '"right_arm_joint_state": [6], "right_ee_joint_state": [1]}}'
            + (f"; missing {missing}" if missing else "") + (f"; unknown {extra}" if extra else "")
            + " (an arm you do not move: copy its current values from read_proprioception)")
    result = {}
    for key, size in KEYS.items():
        values = action[key]
        if not isinstance(values, (list, tuple)) or len(values) != size:
            raise ValueError(f"{key} must contain {size} scalars")
        if any(
            isinstance(v, bool)
            or not isinstance(v, (int, float))
            or not math.isfinite(v)
            for v in values
        ):
            raise ValueError("Joint commands must be finite numbers")
        bounds = [(0.0, 1.0)] if size == 1 else list(zip(X5_JOINT_LOWER, X5_JOINT_UPPER))
        clipped = []
        for value, (low, high) in zip(values, bounds):
            # Measured joints sit on the limit with float noise (wrist 3.1400005 vs
            # 3.14); rejecting those stopped arms mid-move. Clip a small overshoot.
            if low - JOINT_LIMIT_SLACK <= value < low:
                value = low
            elif high < value <= high + JOINT_LIMIT_SLACK:
                value = high
            if not low <= value <= high:
                raise ValueError(f"{key}: {value} outside [{low}, {high}]")
            clipped.append(float(value))
        result[key] = clipped
    return result


def joint_command(ctx, action=None, session_id="", **fields):
    """Send ONE absolute joint action (1 step) for both arms.

    action: {"left_arm_joint_state": [6 rad], "left_ee_joint_state": [gripper 0..1],
             "right_arm_joint_state": [6 rad], "right_ee_joint_state": [gripper 0..1]}
    (the four fields may also be given at the top level instead of inside `action`)
    (current values: perception/proprioception/state.json or read_proprioception). Joint 6 turns
    the hand about the finger axis. The arm moves only ~0.2 rad per joint per step toward the
    target, so repeat the call (or use adjust_*) for larger changes. No IK, no collision check.
    """
    if action is None:
        # Qwen playXylophone 11-02: 37 calls put the four fields at the top level.
        action = fields
    elif fields:
        raise ValueError(f"joint_command has no argument {sorted(fields)}; put joint states inside `action`")
    command = validate_command(action)
    # Latch both grippers exactly as the normal arm-motion tools do.
    yield ctx.world.make_joint_action(
        left_arm=command["left_arm_joint_state"],
        left_gripper=command["left_ee_joint_state"][0],
        right_arm=command["right_arm_joint_state"],
        right_gripper=command["right_ee_joint_state"][0],
    )
    ctx.set_result(
        {
            "ok": True,
            "tool": "joint_command",
            "action": command,
            "observation_sequence": ctx.world._official_adapter.status()["sequence"],
            "collision_checked": False,
        }
    )


if __name__ == "__main__":
    from tools.util.cli import run_cli

    run_cli("joint_command", joint_command)
