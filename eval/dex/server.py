#!/usr/bin/env python3
"""Self-contained Zero-Oracle AF_UNIX Episode Server & Evaluator for ShadowHand / SharpaWave."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

os.environ.setdefault("MUJOCO_GL", "egl")

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.dex.sim.base import DexEpisodeEvaluator, SimpleVideoRecorder, write_perception_snapshot
from eval.dex.tasks import FLAGSHIP_TASKS, get_task_spec, list_flagship_tasks, load_backend_task

FORBIDDEN_SCENE_TOKENS = (
    "key_E5", "key_Ds5", "piano_stand", "piano_keybed", "piano_backboard",
    "bottle_", "cap_spin", "neck_threads",
    "walnut_", "brush_", "xuan_", "card_",
)


def _clone_harness_template(harness_name: str, workspace_dir: Path, task_id: str) -> Path:
    session_py = REPO_ROOT / "harness" / harness_name / "session.py"
    spec = importlib.util.spec_from_file_location(f"{harness_name}_session", session_py)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.create(workspace_dir, session_id=f"{task_id}_{uuid.uuid4().hex[:8]}", task=task_id)


def audit_zero_oracle_workspace(ws: Path) -> Dict[str, Any]:
    ro_xml = (ws / "robot_config" / "robot_only.xml").read_text(encoding="utf-8")
    state_txt = (ws / "perception" / "proprioception" / "state.json").read_text(encoding="utf-8")
    leaked = [tok for tok in FORBIDDEN_SCENE_TOKENS if (tok in ro_xml or tok in state_txt)]
    required = [
        "AGENTS.md", "TASK.md", "workspace.json", "skills/baseline.md",
        "robot_config/body.json", "robot_config/control.md", "robot_config/robot_only.xml",
        "robot_config/robot_sdk/client.py", "robot_config/robot_sdk/geometry.py",
        "perception/exteroception/cameras.json", "perception/proprioception/state.json",
        "tools/capture_cameras.py", "tools/read_proprioception.py", "tools/measure_points.py",
        "tools/zoom_image.py", "tools/joint_command.py", "tools/execute_trajectory.py",
        "scripts",
    ]
    missing = [rel for rel in required if not (ws / rel).exists()]
    return {"clean": bool(not leaked and not missing), "leaked_tokens": leaked, "missing": missing}


class DexFlagshipServer:
    """Self-contained AF_UNIX JSON-RPC server binding a cloned RoboHarness workspace to MuJoCo."""

    def __init__(self, task_id: str, workspace_dir: Path, *, record_video: Optional[Path] = None) -> None:
        self.entry = get_task_spec(task_id)
        self.task = load_backend_task(task_id)
        self.evaluator = DexEpisodeEvaluator(self.task)
        self.workspace_dir = Path(workspace_dir).resolve()
        self.record_video_path = Path(record_video) if record_video else None
        self.recorder: Optional[SimpleVideoRecorder] = (
            SimpleVideoRecorder(self.evaluator.model, cam_name="hero") if self.record_video_path else None
        )
        self.episode_id = f"{task_id}_{uuid.uuid4().hex[:8]}"
        self.token = secrets.token_hex(16)
        self.socket_path = Path(tempfile.gettempdir()) / f"roboharness_dex_{self.episode_id}.sock"
        self._sock: Optional[socket.socket] = None

    def start(self) -> Path:
        if self.workspace_dir.exists():
            shutil.rmtree(self.workspace_dir)
        _clone_harness_template(self.entry.harness, self.workspace_dir, self.entry.task_id)

        if self.socket_path.exists():
            self.socket_path.unlink()
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._sock.bind(str(self.socket_path))
        os.chmod(self.socket_path, 0o600)
        self._sock.listen(8)
        self._sock.settimeout(0.05)

        ev = self.evaluator
        (self.workspace_dir / "robot_config" / "body.json").write_text(
            json.dumps(ev.robot_spec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (self.workspace_dir / "robot_config" / "robot_only.xml").write_text(ev.ro_meta["xml"], encoding="utf-8")
        task_md = (
            f"# {self.entry.task_id}\n\n"
            f"- **Harness**: `{self.entry.harness}`\n"
            f"- **Action Dim**: `{ev.robot_spec['action_dim']}` (`{ev.robot_spec['controller']}` at `{ev.robot_spec['control_freq_hz']} Hz`)\n"
            f"- **Max Steps**: `{ev.robot_spec['max_steps']}`\n\n"
            f"## Instruction\n\n{ev.language_instruction}\n"
        )
        (self.workspace_dir / "TASK.md").write_text(task_md, encoding="utf-8")
        (self.workspace_dir / ".runtime" / "session.json").write_text(
            json.dumps(
                {
                    "protocol_version": "roboharness-dex-v1",
                    "episode_id": self.episode_id,
                    "task_id": self.entry.task_id,
                    "harness": self.entry.harness,
                    "socket_path": str(self.socket_path),
                    "session_token": self.token,
                },
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )
        obs0 = ev.get_agent_obs(capture=True)
        write_perception_snapshot(obs0, self.workspace_dir, done=False, write_cameras=True)
        if self.recorder is not None:
            self.recorder.capture(ev.data)
        return self.workspace_dir

    def serve_once(self) -> bool:
        assert self._sock is not None
        try:
            conn, _ = self._sock.accept()
        except (socket.timeout, OSError):
            return False
        with conn:
            self._handle_conn(conn)
        return True

    def _handle_conn(self, conn: socket.socket) -> None:
        try:
            conn.settimeout(30.0)
            chunks: List[bytes] = []
            while True:
                buf = conn.recv(65536)
                if not buf:
                    break
                chunks.append(buf)
                if b"\n" in buf:
                    break
            raw = b"".join(chunks).decode("utf-8", errors="replace").strip()
            if not raw:
                return
            resp = self._dispatch(json.loads(raw))
        except Exception as exc:
            resp = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        try:
            conn.sendall((json.dumps(resp, ensure_ascii=False) + "\n").encode("utf-8"))
        except OSError:
            pass

    def _dispatch(self, req: Dict[str, Any]) -> Dict[str, Any]:
        if req.get("episode_id") != self.episode_id or req.get("token") != self.token:
            return {"ok": False, "error": "Unauthorized"}
        method = str(req.get("method", ""))
        params = req.get("params") or {}
        ev = self.evaluator

        if method == "ping":
            return {"ok": True, "result": {"episode_id": self.episode_id, "step_index": int(ev._steps)}}
        if method == "get_task_instruction":
            return {"ok": True, "result": {"instruction": ev.language_instruction}}
        if method == "get_robot_spec":
            return {"ok": True, "result": {"robot_spec": dict(ev.robot_spec)}}
        if method == "observe":
            done = bool(ev._terminated_reason)
            capture = bool(params.get("capture", True))
            obs = ev.get_agent_obs(capture=capture)
            manifest = write_perception_snapshot(obs, self.workspace_dir, done=done, write_cameras=capture)
            return {"ok": True, "result": {"obs": manifest, "done": done}}
        if method == "step":
            action = params.get("action")
            if not isinstance(action, list):
                return {"ok": False, "error": "`action` must be a list of floats"}
            capture = bool(params.get("capture", True))
            obs, done = ev._agent_step(action, capture=capture)
            if self.recorder is not None:
                self.recorder.capture(ev.data)
            manifest = write_perception_snapshot(obs, self.workspace_dir, done=done, write_cameras=bool(capture or done))
            return {"ok": True, "result": {"obs": manifest, "done": bool(done)}}
        if method == "step_sequence":
            actions = params.get("actions")
            if not isinstance(actions, list):
                return {"ok": False, "error": "`actions` must be a list of action lists"}
            capture = bool(params.get("capture", True))
            done = bool(ev._terminated_reason)
            obs = None
            executed = 0
            for idx, act in enumerate(actions):
                if done:
                    break
                obs, done = ev._agent_step(act, capture=bool(capture and idx == len(actions) - 1))
                executed += 1
                if self.recorder is not None:
                    self.recorder.capture(ev.data)
            if obs is None:
                obs = ev.get_agent_obs(capture=capture)
            manifest = write_perception_snapshot(obs, self.workspace_dir, done=done, write_cameras=bool(capture or done))
            return {"ok": True, "result": {"obs": manifest, "done": bool(done), "executed_steps": executed}}
        if method == "finish":
            ev._mark_agent_finished(str(params.get("summary", "")))
            obs = ev.get_agent_obs(capture=True)
            write_perception_snapshot(obs, self.workspace_dir, done=True, write_cameras=True)
            if self.recorder is not None:
                self.recorder.capture(ev.data)
            return {"ok": True, "result": {"accepted": True, "steps": int(ev._steps), "done": True}}
        return {"ok": False, "error": f"Unknown method: {method!r}"}

    def result_dict(self) -> Dict[str, Any]:
        ev = self.evaluator
        if not ev._final_metrics:
            ev._mark_agent_finished("episode_end")
        ok = bool(ev._success)
        out: Dict[str, Any] = {
            "task_id": self.entry.task_id,
            "harness": self.entry.harness,
            "reward": 1.0 if ok else 0.0,
            "success": ok,
            "steps": int(ev._steps),
            "terminated_reason": ev._terminated_reason,
            "metrics": ev._final_metrics,
        }
        if self.record_video_path is not None:
            out["video_path"] = str(self.record_video_path)
        return out

    def close(self) -> None:
        if self.recorder is not None and self.record_video_path is not None:
            self.recorder.save(self.record_video_path)
            self.recorder.close()
            self.recorder = None
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        if self.socket_path.exists():
            try:
                self.socket_path.unlink()
            except OSError:
                pass
        self.evaluator.close()


def stage_episode(task_id: str, workspace_dir: Path) -> Dict[str, Any]:
    srv = DexFlagshipServer(task_id, workspace_dir)
    srv.start()
    audit = audit_zero_oracle_workspace(workspace_dir)
    info = {
        "task_id": task_id,
        "harness": srv.entry.harness,
        "action_dim": int(srv.evaluator.robot_spec["action_dim"]),
        "workspace": str(workspace_dir),
        "audit": audit,
    }
    srv.close()
    rt_session = workspace_dir / ".runtime" / "session.json"
    if rt_session.exists():
        rt_session.unlink()
    return info


def evaluate_script(
    task_id: str, script_path: Path, *, timeout_s: int = 120, record_video: Optional[Path] = None
) -> Dict[str, Any]:
    tmp = Path(tempfile.mkdtemp(prefix=f"rh_dex_{task_id}_"))
    ws = tmp / "workspace"
    srv = DexFlagshipServer(task_id, ws, record_video=record_video)
    srv.start()
    audit = audit_zero_oracle_workspace(ws)
    dst = ws / "scripts" / "ctrl.py"
    shutil.copy2(script_path, dst)

    proc_box: Dict[str, Any] = {}

    def _run() -> None:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ws)
        try:
            r = subprocess.run([sys.executable, str(dst)], cwd=str(ws), env=env, capture_output=True, text=True, timeout=timeout_s)
            proc_box["returncode"] = r.returncode
            proc_box["stdout"] = r.stdout[-1500:]
            proc_box["stderr"] = r.stderr[-1500:]
        except subprocess.TimeoutExpired:
            proc_box["returncode"] = -9
            proc_box["stderr"] = f"Timeout after {timeout_s}s"

    th = threading.Thread(target=_run, daemon=True)
    th.start()
    while th.is_alive():
        srv.serve_once()
    th.join()
    res = srv.result_dict()
    res["audit_clean"] = audit["clean"]
    res["returncode"] = proc_box.get("returncode")
    if proc_box.get("stderr"):
        res["stderr_tail"] = proc_box["stderr"]
    srv.close()
    shutil.rmtree(tmp, ignore_errors=True)
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="RoboHarness Self-Contained Dexterous Evaluator")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")

    p_stage = sub.add_parser("stage")
    p_stage.add_argument("--task", required=True, choices=sorted(FLAGSHIP_TASKS))
    p_stage.add_argument("--workspace", required=True)

    p_serve = sub.add_parser("serve")
    p_serve.add_argument("--task", required=True, choices=sorted(FLAGSHIP_TASKS))
    p_serve.add_argument("--workspace", required=True)
    p_serve.add_argument("--record-video", default=None)
    p_serve.add_argument("--result-json", default=None)
    p_serve.add_argument("--timeout", type=int, default=1800, help="Wall-clock timeout in seconds (0 = unlimited)")

    p_eval = sub.add_parser("eval")
    p_eval.add_argument("--task", required=True, choices=sorted(FLAGSHIP_TASKS))
    p_eval.add_argument("--script", required=True)
    p_eval.add_argument("--record-video", default=None)
    p_eval.add_argument("--timeout", type=int, default=180)

    args = parser.parse_args()
    if args.cmd == "list":
        print(json.dumps(list_flagship_tasks(), indent=2, ensure_ascii=False))
    elif args.cmd == "stage":
        print(json.dumps(stage_episode(args.task, Path(args.workspace)), indent=2, ensure_ascii=False))
    elif args.cmd == "serve":
        vid = Path(args.record_video) if args.record_video else None
        srv = DexFlagshipServer(args.task, Path(args.workspace), record_video=vid)
        srv.start()
        audit = audit_zero_oracle_workspace(Path(args.workspace))
        print(json.dumps({"event": "ready", "task_id": args.task, "harness": srv.entry.harness, "audit": audit}), flush=True)
        t0 = time.time()
        while not srv.evaluator._terminated_reason and (args.timeout <= 0 or (time.time() - t0) < args.timeout):
            srv.serve_once()
        res = srv.result_dict()
        if args.result_json:
            p = Path(args.result_json)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        srv.close()
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.cmd == "eval":
        vid = Path(args.record_video) if args.record_video else None
        print(json.dumps(evaluate_script(args.task, Path(args.script), timeout_s=args.timeout, record_video=vid), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
