from __future__ import annotations


from tools.util.motion_common import _gripper, _gripper_both


def close_gripper(ctx, arm: str = "right", **kwargs):
    """Close one gripper ("left"/"right") or both ("both") and report what the fingers hit.

    Result: `aperture` is the measured finger opening after closing (0 closed .. 1 open).
    `holding` is an aperture-based heuristic, not object/contact truth. `holding_status`
    is obstruction_detected for a part-way close, unconfirmed for a fully closed hand,
    or not_closed. A fully closed reading/holding=false is not proof of an empty hand.
    Cloth, paper and other thin soft material can read 0 while pinched; inspect the wrist
    image and whether material moves with the hand before carrying or retracting.
    `error` means the grasp was not confirmed or the gripper did not close. About 8-12
    steps; the arm holds its pose meanwhile. `timeout_s` (default 1.6) bounds the close.
    """
    timeout_s = float(kwargs.get("timeout_s", 1.6))
    if arm == "both":
        yield from _gripper_both(ctx, "close_gripper", 0.0, timeout_s, confirm_close_preload=True)
        return
    yield from _gripper(ctx, "close_gripper", arm, 0.0, timeout_s, confirm_close_preload=True)


if __name__ == "__main__":
    from tools.util.cli import run_cli

    run_cli("close_gripper", close_gripper)
