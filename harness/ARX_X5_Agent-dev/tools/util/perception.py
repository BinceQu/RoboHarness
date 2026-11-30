"""Publish full-resolution RGB-D, tracks and inexpensive numeric body state."""

import json
import os
from pathlib import Path
import shutil
import numpy as np
from tools.util.motion_common import _capture_payload
from tools.util.settings import write_json


def latest_link(source, target):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".new")
    if temporary.is_symlink():
        temporary.unlink()
    temporary.symlink_to(os.path.relpath(source, target.parent))
    temporary.replace(target)


def diagnostic_images(result, history, skip=frozenset()):
    """Preserve planner/wrist evidence in addition to current camera pixels."""
    images, seen = [], set()
    keys = {
        "render_image_path",
        "render_image_3d_path",
        "grasp_volume_three_views_path",
    }

    def add(path, label):
        if label in skip:
            seen.add(path)
            return
        if isinstance(path, str) and path and path not in seen:
            seen.add(path)
            images.append(history.image(path, f"diagnostic {label} (not a camera image to click)"))

    def walk(value):
        if isinstance(value, dict):
            for key, child in value.items():
                if key == "frames_sheet_path":
                    if isinstance(child, str) and child and child not in seen:
                        seen.add(child)
                        images.append(history.image(child, "head camera frames during the wait (labels = steps since the call)"))
                elif key == "zoom_image_path":
                    if isinstance(child, str) and child and child not in seen:
                        seen.add(child)
                        images.append(history.image(
                            child, "zoom of " + str(value.get("input_image_id") or value.get("image_id")) + " (grid labels are clicks on that image)"))
                elif key in ("top_down_rgb_path", "top_down_height_path"):
                    if isinstance(child, str) and child and child not in seen:
                        seen.add(child)
                        kind = "top-surface colour" if key == "top_down_rgb_path" else "height map (legend = z m)"
                        images.append(history.image(
                            child, f"top-down {kind} of {value.get('input_image_id') or value.get('image_id')}: +y (away) up, +x right, "
                                   "grid labels are world metres (not clicks)"))
                elif key in keys:
                    add(child, key)
                elif key == "debug_images":
                    for label, path in (
                        child.items()
                        if isinstance(child, dict)
                        else enumerate(child or [])
                    ):
                        add(path, str(label))
                elif isinstance(child, (dict, list)):
                    walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)

    walk(result)
    return images


def path_unseen(payload, snap, images):
    """False when this camera file is already attached as a diagnostic (same name)."""
    path = payload.get("rgb_main_path") or payload.get("rgb_path") or snap.paths["rgb"]
    return not any(Path(media["path"]).name == Path(str(path)).name for media in images)


def publish_state(runtime, history):
    """Save public joints without loading meshes or rendering any images."""
    body = history.path / "observation/proprioception"
    body.mkdir(parents=True, exist_ok=True)
    joints = {
        f"{side}_joint{i + 1}": value
        for side in ("left", "right")
        for i, value in enumerate(runtime.world.arm_qpos_list(side))
    }
    for side in ("left", "right"):
        proxy = runtime.world.gripper_qpos_list(side)[0]
        for number in (7, 8):
            joints[f"{side}_joint{number}"] = -0.01 + 0.054 * proxy
    state = {
        "sequence": runtime.adapter.status()["sequence"],
        "episode_id": runtime.world.episode_id(),
        "public_state": runtime.adapter.observation().get("state", {}),
        "render_joint_positions": joints,
        "gripper_note": "Finger position is inferred from the normalized public gripper proxy; not contact evidence.",
    }
    write_json(body / "state.json", state)
    latest_link(body / "state.json", runtime.root / "perception/proprioception/state.json")
    # Only an explicit read_proprioception call may publish a current body PNG.
    # Its immutable historical copy remains available after this link expires.
    (runtime.root / "perception/proprioception/three_views.png").unlink(missing_ok=True)
    return body, state


# No motion: the scene is unchanged, so no new camera image is attached (planner renders
# and zooms still are). Gripper calls attach only what shows the grasp outcome.
NO_NEW_IMAGE_TOOLS = {"measure_points", "measure_planar_pose", "check_reach", "zoom_image", "top_down_map", "read_depth",
                      "measure_shoulder_distance", "plan_grasp_point_filter_rgbd_lite",
                      "plan_press_point", "plan_eef_translation_to_uvd_point",
                      "activate_skill", "deactivate_skill"}
SKIP_DIAGNOSTICS = {"open_gripper": {"grasp_volume_three_views_path", "wrist_grasp_volume_overlay"},
                    "close_gripper": {"grasp_volume_three_views_path"}}


def _unchanged_capture(runtime, role, sequence):
    """The newest capture of `role` when no evaluator step happened since: a read-only tool
    then reuses it instead of minting new image ids (self-test 11-01: latest_head_image_id
    went up by 3 on every measure/zoom call, so agents thought the scene had changed)."""
    try:
        snap = runtime.snapshots.latest(role=role, session_id=runtime.session_id)
    except (FileNotFoundError, KeyError, ValueError, OSError):
        return None
    if snap.sequence != sequence or str(snap.episode_id) != runtime.world.episode_id():
        return None
    return {"image_id": snap.image_id}


def publish(runtime, history, result):
    ctx = runtime.context()
    root = runtime.root
    captures = {}
    tool = str(result.get("tool") or getattr(history, "name", ""))
    images = diagnostic_images(result, history, skip=SKIP_DIAGNOSTICS.get(tool, set()))
    sequence = runtime.adapter.status()["sequence"]
    # Finish with the fresh head view; historical plan overlays precede it.
    for role in ("left_wrist", "right_wrist", "head"):
        try:
            existing = result.get("observation") or result
            payload = (
                existing
                if existing.get("feed") == role and existing.get("image_id")
                else _unchanged_capture(runtime, role, sequence)
                or _capture_payload(ctx, role=role, session_id=runtime.session_id)
            )
            snap = runtime.snapshots.load(runtime.session_id, payload["image_id"])
            if snap.sequence != sequence:
                raise ValueError("Capture and current observation sequence differ")
            folder = history.path / "observation" / role
            folder.mkdir(parents=True, exist_ok=True)
            shutil.copy2(snap.paths["rgb"], folder / "rgb.png")
            if snap.depth is not None:
                np.save(folder / "depth.npy", snap.depth, allow_pickle=False)
                if snap.paths.get("depth_visual"):
                    shutil.copy2(snap.paths["depth_visual"], folder / "depth.png")
            metadata = {
                "image_id": snap.image_id,
                "episode_id": snap.episode_id,
                "sequence": snap.sequence,
                "role": role,
                **snap.camera_metadata(),
                "click_coordinates": "normalized 0..1000; top left origin",
                "rgb": str(folder / "rgb.png"),
                "depth_m": str(folder / "depth.npy")
                if snap.depth is not None
                else None,
            }
            write_json(folder / "camera.json", metadata)
            latest_link(folder, root / "perception/exteroception" / role)
            captures[role] = metadata
            # Deliver the original tool's visual, including useful wrist overlays.
            if tool in NO_NEW_IMAGE_TOOLS:
                pass
            elif (role == "head" or role == result.get("feed")) and path_unseen(payload, snap, images):
                path = (
                    payload.get("rgb_main_path")
                    or payload.get("rgb_path")
                    or snap.paths["rgb"]
                )
                images.append(
                    history.image(
                        path,
                        f"current {role} camera {snap.image_id} (clicks 0..1000)",
                    )
                )
        except (KeyError, ValueError, OSError, RuntimeError) as exc:
            if role == "head":
                raise
            captures[role] = {"error": str(exc)}
    body, _ = publish_state(runtime, history)
    tracks = {
        "sequence": sequence,
        "episode_id": runtime.world.episode_id(),
        "status": runtime.tracker.status(),
        "memory": runtime.tracker.memory_fields(),
    }
    write_json(history.path / "observation/tracks.json", tracks)
    latest_link(
        history.path / "observation/tracks.json",
        root / "perception/exteroception/tracks.json",
    )
    write_json(
        root / "perception/latest.json",
        {
            "sequence": sequence,
            "episode_id": runtime.world.episode_id(),
            "cameras": captures,
            "proprioception": str(body / "state.json"),
            "body_image": None,
            "body_image_instruction": "Run .venv/bin/python tools/read_proprioception.py '{}' when a body view is needed; it is not rendered automatically.",
            "tracks": str(history.path / "observation/tracks.json"),
        },
    )
    state_file = root / ".runtime/state.json"
    session_state = json.loads(state_file.read_text())
    session_state["latest_image_id"] = captures["head"]["image_id"]
    write_json(state_file, session_state)
    result.update(
        images=images,
        latest_head_image_id=captures["head"]["image_id"],
        perception=str(root / "perception/latest.json"),
    )
    return result
