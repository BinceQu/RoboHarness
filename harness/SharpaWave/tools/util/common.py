"""Shared workspace discovery, CLI JSON parsing, history logging, and image registry."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional


def workspace_root() -> Path:
    return Path(__file__).resolve().parents[2]


def get_client(root: Optional[Path] = None):
    root = root or workspace_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from robot_config.robot_sdk import RobotClient

    return RobotClient(workspace_dir=root)


def load_runtime_state(root: Optional[Path] = None) -> Dict[str, Any]:
    root = root or workspace_root()
    p = root / ".runtime" / "state.json"
    if p.is_file():
        return json.loads(p.read_text(encoding="utf-8"))
    return {"counter": 0, "latest_image_id": None, "images": {}}


def save_runtime_state(state: Dict[str, Any], root: Optional[Path] = None) -> None:
    root = root or workspace_root()
    rt = root / ".runtime"
    rt.mkdir(parents=True, exist_ok=True)
    (rt / "state.json").write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")


def log_tool_call(
    tool_name: str,
    params: Dict[str, Any],
    result: Dict[str, Any],
    root: Optional[Path] = None,
) -> str:
    root = root or workspace_root()
    hist_dir = root / "tool_call_history"
    hist_dir.mkdir(parents=True, exist_ok=True)
    state = load_runtime_state(root)
    idx = int(state.get("counter", 0)) + 1
    state["counter"] = idx
    save_runtime_state(state, root)
    rel = f"tool_call_history/{idx:04d}_{tool_name}.json"
    record = {
        "call_index": idx,
        "tool": tool_name,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "params": params,
        "result": result,
    }
    (root / rel).write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return rel


def load_camera_manifest(root: Optional[Path] = None) -> Dict[str, Any]:
    root = root or workspace_root()
    p = root / "perception" / "exteroception" / "cameras.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def register_images_from_obs(obs: Dict[str, Any], root: Optional[Path] = None) -> Dict[str, str]:
    root = root or workspace_root()
    state = load_runtime_state(root)
    images = state.setdefault("images", {})
    out: Dict[str, str] = {}
    for cname, cdata in obs.get("cameras", {}).items():
        img_id = f"img_{len(images) + 1:06d}"
        images[img_id] = {
            "camera": cname,
            "rgb_path": cdata.get("rgb_path", str(root / "perception/exteroception" / f"{cname}_rgb.png")),
            "depth_path": cdata.get("depth_path", str(root / "perception/exteroception" / f"{cname}_depth.npy")),
            "K": cdata["K"].tolist() if hasattr(cdata["K"], "tolist") else cdata["K"],
            "T_wc": cdata["T_wc"].tolist() if hasattr(cdata["T_wc"], "tolist") else cdata["T_wc"],
            "resolution": list(cdata.get("resolution", [])),
            "step_index": int(obs.get("step_index", 0)),
        }
        state["latest_image_id"] = img_id
        out[cname] = img_id
    save_runtime_state(state, root)
    return out


def resolve_image_entry(
    image_id: Optional[str] = None,
    camera: Optional[str] = None,
    root: Optional[Path] = None,
) -> Dict[str, Any]:
    root = root or workspace_root()
    state = load_runtime_state(root)
    images = state.get("images", {})
    if image_id and image_id in images:
        return dict(images[image_id], image_id=image_id)
    if camera:
        for iid in reversed(list(images.keys())):
            if images[iid].get("camera") == camera:
                return dict(images[iid], image_id=iid)
        cams = load_camera_manifest(root)
        if camera in cams:
            meta = cams[camera]
            return {
                "image_id": f"disk_{camera}",
                "camera": camera,
                "rgb_path": str(root / meta.get("rgb_relpath", f"perception/exteroception/{camera}_rgb.png")),
                "depth_path": str(root / meta.get("depth_relpath", f"perception/exteroception/{camera}_depth.npy")),
                "K": meta["K"],
                "T_wc": meta["T_wc"],
                "resolution": meta.get("resolution", []),
            }
    latest = state.get("latest_image_id")
    if latest and latest in images:
        return dict(images[latest], image_id=latest)
    cams = load_camera_manifest(root)
    if cams:
        cname = "hero" if "hero" in cams else next(iter(cams.keys()))
        return resolve_image_entry(camera=cname, root=root)
    raise ValueError("No captured camera image available. Run `capture_cameras.py '{}'` first.")


def run_cli(
    tool_name: str,
    schema: Dict[str, Any],
    handler: Callable[[Dict[str, Any]], Dict[str, Any]],
) -> None:
    argv = sys.argv[1:]
    if "--schema" in argv:
        print(json.dumps(schema, indent=2, ensure_ascii=False))
        return
    positional = [a for a in argv if a not in ("--full", "--schema")]
    if not positional:
        params: Dict[str, Any] = {}
    else:
        raw = positional[0]
        params = (
            json.loads(Path(raw).read_text(encoding="utf-8"))
            if (raw.endswith(".json") and len(raw) < 255 and Path(raw).is_file())
            else json.loads(raw)
        )
        if not isinstance(params, dict):
            raise ValueError("Tool input must be a JSON object.")
    try:
        res = handler(params)
        full_rel = log_tool_call(tool_name, params, res)
        print(json.dumps(dict(res, full_result=full_rel), indent=2, ensure_ascii=False))
    except Exception as exc:
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, indent=2, ensure_ascii=False))
        sys.exit(1)
