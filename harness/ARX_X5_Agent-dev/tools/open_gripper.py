from __future__ import annotations


from tools.util.motion_common import _gripper, _gripper_both, _set_result


PARTIAL_MAX_STEPS = 15


def open_gripper(ctx, arm: str = "right", aperture: float | None = None, **kwargs):
    """Open one gripper ("left"/"right") or both ("both").

    Costs 0 steps when the gripper already is open, otherwise about 10-30 steps.
    `gripper_qpos_after` is the measured opening (1 = fully open, ~8.8 cm between the pads).
    aperture (0.1..1.0): open only that far; about 5-15 steps. 0.40 leaves about 2 cm
    between the fingertips (room for a 1.2 cm slab, not for its neighbours); 0.3 is about the
    slab's own thickness. To pick one slab out of a row use pick_thin_slab.
    """
    timeout_s = float(kwargs.get("timeout_s", 1.2))
    if aperture is not None and float(aperture) < 0.99:
        yield from _partial_open(ctx, arm, float(aperture))
        return
    if arm == "both":
        yield from _gripper_both(ctx, "open_gripper", 1.0, timeout_s)
        return
    yield from _gripper(ctx, "open_gripper", arm, 1.0, timeout_s)


def _partial_open(ctx, arm, aperture):
    """Command the gripper to a partial opening and hold the arm (self-test 11-01: a fully open
    jaw could not get between bread slices standing 2.6 cm apart)."""
    if not 0.1 <= aperture <= 1.0:
        _set_result(ctx, "open_gripper", {"ok": False, "error": "aperture must be in 0.1..1.0"})
        yield ctx.world.hold_action()
        return
    arms = ("left", "right") if arm == "both" else (arm,)
    before = {a: float(ctx.world.gripper_qpos_list(a)[0]) for a in arms}
    hold = {f"{a}_arm": list(ctx.world.arm_qpos_list(a)) for a in arms}
    steps = 0
    for steps in range(1, PARTIAL_MAX_STEPS + 1):
        yield ctx.world.make_joint_action(**hold, **{f"{a}_gripper": aperture for a in arms})
        if all(abs(float(ctx.world.gripper_qpos_list(a)[0]) - aperture) < 0.05 for a in arms) and steps >= 3:
            break
    after = {a: round(float(ctx.world.gripper_qpos_list(a)[0]), 3) for a in arms}
    off = {a: v for a, v in after.items() if abs(v - aperture) >= 0.08}
    _set_result(ctx, "open_gripper", {
        "ok": not off, "error": (f"gripper stopped at {off} instead of {aperture}: something blocks the fingers"
                                 if off else None),
        "arm": arm, "aperture_target": aperture, "gripper_qpos_before": before, "gripper_qpos_after": after,
        "action_steps": steps})
    yield ctx.world.hold_action()


if __name__ == "__main__":
    from tools.util.cli import run_cli

    run_cli("open_gripper", open_gripper)
