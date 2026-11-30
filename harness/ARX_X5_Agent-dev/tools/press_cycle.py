"""Press and clear one button while preserving the existing press_down contract."""

from __future__ import annotations

from tools.press_down import press_down
from tools.util.motion_common import _set_result


def press_cycle(
    ctx,
    image_id: str,
    u: float,
    v: float,
    arm: str = "any",
    depth_m: float = 0.06,
    tilt_deg: float = 22.0,
    clear_m: float = 0.05,
    session_id: str | None = None,
    **kwargs,
):
    """Run ``press_down`` once, then raise the selected hand by ``clear_m``.

    The returned ``pressed_m`` is still an estimate.  The cycle is useful when the
    next observation must see the button again, but it does not infer button state.
    """
    unknown = sorted(set(kwargs))
    if unknown:
        _set_result(ctx, "press_cycle", {"ok": False, "error": f"unknown arguments {unknown}"})
        yield ctx.world.hold_action()
        return
    yield from press_down(
        ctx,
        image_id=image_id,
        u=u,
        v=v,
        arm=arm,
        depth_m=depth_m,
        tilt_deg=tilt_deg,
        session_id=session_id,
    )
    pressed = dict(ctx.result or {})
    if not pressed.get("ok"):
        _set_result(ctx, "press_cycle", {"ok": False, "press": pressed, "error": pressed.get("error")})
        yield ctx.world.hold_action()
        return
    selected = pressed.get("arm")
    if selected not in ("left", "right"):
        _set_result(ctx, "press_cycle", {"ok": False, "press": pressed, "error": "press_down returned no arm"})
        yield ctx.world.hold_action()
        return
    if selected == "left":
        from tools.adjust_left_eef_pose_in_head_frame import adjust_left_eef_pose_in_head_frame as lift
    else:
        from tools.adjust_right_eef_pose_in_head_frame import adjust_right_eef_pose_in_head_frame as lift
    yield from lift(ctx, z=float(clear_m), session_id=session_id)
    lifted = dict(ctx.result or {})
    _set_result(ctx, "press_cycle", {
        "ok": bool(lifted.get("ok", True)),
        "press": pressed,
        "clear": lifted,
        "warning": "Button travel is unverified. Inspect a fresh image before another cycle.",
    })
    yield ctx.world.hold_action()


if __name__ == "__main__":
    from tools.util.cli import run_cli

    run_cli("press_cycle", press_cycle)
