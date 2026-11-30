from __future__ import annotations

from tools.util.motion_constants import GRIPPER_EMPTY_CLOSE, GRIPPER_HOLDING_MIN
from tools.set_arm_to_grasp_position import set_arm_to_grasp_position


def return_arm_to_start(ctx, arm: str = "both", gripper: str = "keep", **kwargs):
    """Return arm(s) to the episode's starting pose (all joints 0) - the pose tasks score as "returned".

    arm: "left", "right" or "both". gripper: "keep" or "open".
    First retraces the arm's own recent path if one is recorded; otherwise lifts the hand
    8 cm straight up, then moves the joints home (slower when the gripper is closed).
    Typically 15-40 steps. Release and lift clear of placed objects before calling it.
    """
    sides = ("left", "right") if arm == "both" else (arm,)
    before = {side: float(ctx.world.gripper_qpos_list(side)[0]) for side in sides}
    yield from set_arm_to_grasp_position(ctx, arm=arm, gripper=gripper, **kwargs)
    if ctx.result is not None:
        # gripper "keep" lost a held digit on the way home (0.33 -> 0.0) without a word (Qwen arrange_largest-2 11-03)
        lost = [side for side in sides if gripper == "keep" and before[side] > GRIPPER_HOLDING_MIN
                and float(ctx.world.gripper_qpos_list(side)[0]) <= GRIPPER_EMPTY_CLOSE]
        if lost:
            ctx.result["warning"] = " ".join(filter(None, [ctx.result.get("warning"), (
                f"the {' and '.join(lost)} gripper closed fully on the way (it held something before): the object "
                "fell during the return - find it on a new head capture")]))
        ctx.result["tool"] = "return_arm_to_start"
        # Qwen pour_balls-2 11-03 returned home with the cup still in the hand on its last steps: the
        # task wanted it set down upright. Say so; whether holding is wanted is the task's call.
        held = []
        for side in sides:
            latch = ctx.world.gripper_command_latch(side)
            if latch is not None and float(latch) < 0.5 and \
                    float(ctx.world.gripper_qpos_list(side)[0]) > GRIPPER_HOLDING_MIN:
                held.append(side)
        if held:
            note = (f"the {' and '.join(held)} hand still holds an object at the start pose; if the task wants it set "
                    "down (or the grippers open for scoring), place it and open before the budget ends")
            ctx.result["warning"] = " ".join(filter(None, [ctx.result.get("warning"), note]))


if __name__ == "__main__":
    from tools.util.cli import run_cli

    run_cli("return_arm_to_start", return_arm_to_start)
