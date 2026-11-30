from __future__ import annotations

import numpy as np

from tools.util.motion_common import _set_result

MAX_WAIT_STEPS = 200


def wait_steps(ctx, steps: int, frames_every: int | None = None, session_id: str = "", **kwargs):
    """Hold both arms and grippers still for `steps` evaluator steps, then return.

    The simulation only advances while actions are sent: two captures with nothing in
    between show the same frame. Use this to let moving things move (a conveyor, a rolling
    or settling object, another robot's demonstration) before the next capture. Costs exactly
    `steps` steps (1..200) and attaches the new head image; call it again for longer waits.
    frames_every: also save a head-camera frame every N steps into one labelled contact sheet
    (`frames_sheet_path`), to see what happened during the wait (e.g. the order things moved).
    """
    try:
        count = int(steps)
        if not 1 <= count <= MAX_WAIT_STEPS:
            raise ValueError(f"steps must be an integer in 1..{MAX_WAIT_STEPS}")
    except (TypeError, ValueError) as exc:
        _set_result(ctx, "wait_steps", {"ok": False, "error": str(exc)})
        yield ctx.world.hold_action()
        return
    # Hold the pose at the start, not the re-measured one, so a loaded arm does not sag.
    left = list(ctx.world.arm_qpos_list("left"))
    right = list(ctx.world.arm_qpos_list("right"))
    start_sequence = ctx.world._official_adapter.status()["sequence"]
    every = int(frames_every) if frames_every else 0
    frames = []
    for i in range(1, count + 1):
        yield ctx.world.make_joint_action(left_arm=left, right_arm=right)
        if every and (i % every == 0 or i == count):
            try:
                frames.append((i, np.asarray(ctx.world._official_adapter.camera("head")["rgb"])[..., :3].copy()))
            except (KeyError, ValueError, RuntimeError):
                pass
    hands = {arm: [round(float(v), 4) for v in np.asarray(ctx.world.eef_pose_list(arm))[:3]]
             for arm in ("left", "right")}
    _set_result(ctx, "wait_steps", {
        "ok": True, "error": None, "action_steps": count,
        "observation_sequence_before": start_sequence,
        "observation_sequence_after": ctx.world._official_adapter.status()["sequence"],
        "hands_m": hands,
        "frames_sheet_path": _sheet(ctx, frames) if frames else None,
    })
    yield ctx.world.hold_action()


def _sheet(ctx, frames):
    """Tile the frames (4 per row, 320 px wide each) with the step number on each."""
    from pathlib import Path
    from PIL import Image, ImageDraw

    tiles = []
    for step, rgb in frames[-16:]:
        height = max(1, round(320 * rgb.shape[0] / rgb.shape[1]))  # keep the camera's aspect ratio
        tile = Image.fromarray(rgb.astype(np.uint8)).resize((320, height))
        ImageDraw.Draw(tile).text((6, 6), f"+{step} steps", fill=(255, 255, 0))
        tiles.append(tile)
    cols = min(4, len(tiles))
    rows = (len(tiles) + cols - 1) // cols
    tile_h = tiles[0].height
    sheet = Image.new("RGB", (cols * 320, rows * tile_h))
    for k, tile in enumerate(tiles):
        sheet.paste(tile, ((k % cols) * 320, (k // cols) * tile_h))
    out = Path(ctx.snapshots.root).parent / "wait_frames"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"wait_{len(list(out.glob('wait_*.jpg'))):04d}.jpg"
    sheet.save(path, quality=85)
    return str(path)


if __name__ == "__main__":
    from tools.util.cli import run_cli

    run_cli("wait_steps", wait_steps)
