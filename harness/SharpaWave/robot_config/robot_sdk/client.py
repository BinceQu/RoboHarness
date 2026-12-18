"""Zero-Oracle Robot SDK client (AF_UNIX JSON-RPC, zero simulator dependencies)."""
from __future__ import annotations

import json
import os
import socket
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .geometry import depth_to_world_grid, pixel_to_world


class RobotSDKError(RuntimeError):
    """Raised when the isolated evaluator rejects a request or transport fails."""


def _load_rgb_png(path: Path) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as im:
        return np.ascontiguousarray(np.asarray(im.convert("RGB"), dtype=np.uint8))


def _discover_workspace(workspace_dir: Optional[os.PathLike[str] | str] = None) -> Path:
    candidates: List[Path] = []
    if workspace_dir is not None:
        candidates.append(Path(workspace_dir).resolve())
    for env_key in ("ROBOHARNESS_WORKSPACE", "ROBOCODER_WORKSPACE"):
        env_ws = os.environ.get(env_key)
        if env_ws:
            candidates.append(Path(env_ws).resolve())
    for base in (Path.cwd().resolve(), Path(__file__).resolve().parent):
        candidates.append(base)
        candidates.extend(base.parents)

    seen = set()
    for p in candidates:
        if p in seen:
            continue
        seen.add(p)
        if (p / ".runtime" / "session.json").is_file():
            return p
    raise RobotSDKError(
        "Could not locate `.runtime/session.json`. Run inside an active episode workspace "
        "or pass `workspace_dir=...` / set `ROBOHARNESS_WORKSPACE`."
    )


class RobotClient:
    """Zero-oracle AF_UNIX JSON-RPC client for SharpaWave episodes."""

    def __init__(
        self,
        workspace_dir: Optional[os.PathLike[str] | str] = None,
        *,
        timeout_sec: Optional[float] = None,
    ) -> None:
        self.workspace_dir = _discover_workspace(workspace_dir)
        self.timeout_sec = None if timeout_sec is None or float(timeout_sec) <= 0 else float(timeout_sec)
        session_path = self.workspace_dir / ".runtime" / "session.json"
        self._session = json.loads(session_path.read_text(encoding="utf-8"))
        self._socket_path = str(self._session["socket_path"])
        self._episode_id = str(self._session["episode_id"])
        self._token = str(self._session["session_token"])

    def __enter__(self) -> "RobotClient":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None

    def _rpc(self, method: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        req = {
            "request_id": uuid.uuid4().hex,
            "episode_id": self._episode_id,
            "token": self._token,
            "method": method,
            "params": params or {},
        }
        payload = (json.dumps(req, ensure_ascii=False) + "\n").encode("utf-8")
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
                sock.settimeout(self.timeout_sec)
                sock.connect(self._socket_path)
                sock.sendall(payload)
                sock.shutdown(socket.SHUT_WR)
                chunks: List[bytes] = []
                while True:
                    buf = sock.recv(65536)
                    if not buf:
                        break
                    chunks.append(buf)
        except OSError as exc:
            raise RobotSDKError(f"Transport error on `{method}` ({self._socket_path}): {exc}") from exc

        raw = b"".join(chunks).decode("utf-8", errors="replace").strip()
        if not raw:
            raise RobotSDKError(f"Empty response from evaluator on `{method}`")
        resp = json.loads(raw)
        if not resp.get("ok"):
            raise RobotSDKError(f"Evaluator error on `{method}`: {resp.get('error', 'unknown error')}")
        return resp["result"]

    def _hydrate_obs(self, obs_manifest: Dict[str, Any], *, load_arrays: bool) -> Dict[str, Any]:
        cams_out: Dict[str, Any] = {}
        for cname, meta in obs_manifest.get("cameras", {}).items():
            entry: Dict[str, Any] = {
                "K": np.asarray(meta["K"], dtype=np.float64),
                "T_wc": np.asarray(meta["T_wc"], dtype=np.float64),
                "resolution": list(meta["resolution"]),
            }
            if meta.get("rgb_relpath"):
                rgb_path = self.workspace_dir / meta["rgb_relpath"]
                entry["rgb_path"] = str(rgb_path)
                if load_arrays and rgb_path.is_file():
                    entry["rgb"] = _load_rgb_png(rgb_path)
            if meta.get("depth_relpath"):
                dep_path = self.workspace_dir / meta["depth_relpath"]
                entry["depth_path"] = str(dep_path)
                if load_arrays and dep_path.is_file():
                    entry["depth"] = np.ascontiguousarray(np.load(dep_path), dtype=np.float32)
            cams_out[cname] = entry
        return {
            "cameras": cams_out,
            "proprio": obs_manifest.get("proprio", {}),
            "step_index": int(obs_manifest["step_index"]),
            "max_steps": int(obs_manifest["max_steps"]),
            "done": bool(obs_manifest.get("done", False)),
        }

    def ping(self) -> Dict[str, Any]:
        return self._rpc("ping")

    def get_task_instruction(self) -> str:
        return str(self._rpc("get_task_instruction")["instruction"])

    def get_robot_spec(self) -> Dict[str, Any]:
        return dict(self._rpc("get_robot_spec")["robot_spec"])

    def get_obs(self, *, capture: Optional[bool] = None, load_arrays: bool = True) -> Dict[str, Any]:
        do_capture = bool(load_arrays) if capture is None else bool(capture)
        res = self._rpc("observe", {"capture": do_capture})
        return self._hydrate_obs(res["obs"], load_arrays=bool(load_arrays and do_capture))

    def step(
        self, action: Sequence[float], *, capture: bool = True, load_arrays: bool = True
    ) -> Tuple[Dict[str, Any], bool]:
        res = self._rpc("step", {"action": [float(x) for x in action], "capture": bool(capture)})
        return self._hydrate_obs(res["obs"], load_arrays=bool(load_arrays and capture)), bool(res["done"])

    def step_sequence(
        self, actions: Sequence[Sequence[float]], *, capture: bool = True, load_arrays: bool = True
    ) -> Tuple[Dict[str, Any], bool]:
        batch = [[float(x) for x in act] for act in actions]
        res = self._rpc("step_sequence", {"actions": batch, "capture": bool(capture)})
        return self._hydrate_obs(res["obs"], load_arrays=bool(load_arrays and capture)), bool(res["done"])

    def execute_trajectory(
        self, actions: Sequence[Sequence[float]], *, capture: bool = True, load_arrays: bool = True
    ) -> Tuple[Dict[str, Any], bool]:
        return self.step_sequence(actions, capture=capture, load_arrays=load_arrays)

    def finish(self, summary: str = "") -> Dict[str, Any]:
        return self._rpc("finish", {"summary": str(summary)})

    @staticmethod
    def pixel_to_world(cam_obs: Dict[str, Any], u: float, v: float) -> Optional[List[float]]:
        return pixel_to_world(cam_obs, u, v)

    @staticmethod
    def depth_to_world_grid(cam_obs: Dict[str, Any]) -> np.ndarray:
        return depth_to_world_grid(cam_obs)
