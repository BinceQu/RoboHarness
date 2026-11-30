"""Atomic, fenced native12 backend. All motion algorithms live in the workspace."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import secrets
import socket
import sys
import time
import uuid

import numpy as np

from .provenance import resolve_template
TEMPLATE = resolve_template()
sys.path.insert(0, str(TEMPLATE))
from hexashell.benches import wire
from .robot_model import export_robot, robot_state
from .agent_lifecycle import FINAL_REASON, SUMMARY_REASON, write_receipt


class ProtocolError(ValueError):
    pass


def dump(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def source_snapshot(workspace, destination):
    digest = hashlib.sha256()
    files = {}
    excluded = {".venv", "__pycache__", ".runtime", "perception", "tool_call_history", ".git"}
    for base, dirs, names in os.walk(workspace):
        dirs[:] = sorted(d for d in dirs if d not in excluded)
        for directory in dirs:
            if (Path(base) / directory).is_symlink():
                raise ProtocolError(f"source directory symlinks are forbidden: {Path(base) / directory}")
        for name in sorted(names):
            p = Path(base) / name
            if p.suffix not in {".py", ".json", ".md", ".sh", ".yaml", ".yml", ".toml", ".xml", ".lock", ".js", ".ts"} or name == ".session.json":
                continue
            if p.is_symlink():
                raise ProtocolError(f"source symlinks are forbidden: {p}")
            rel = p.relative_to(workspace).as_posix()
            data = p.read_bytes()
            sha = hashlib.sha256(data).hexdigest()
            files[rel] = sha
            digest.update(rel.encode() + b"\0" + bytes.fromhex(sha))
            target = destination / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
    return {"sha256": digest.hexdigest(), "files": files}


class Backend:
    """One kitchen, one session, strictly sequential control commands."""
    def __init__(self, sim, workspace, run_dir, *, token=None, session_id=None, evaluator_token=None, max_summaries=0, allow_model_finish=False):
        self.sim = sim
        self.workspace, self.run_dir = Path(workspace).resolve(), Path(run_dir).resolve()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.token = token or secrets.token_hex(32)
        self.session_id = session_id or uuid.uuid4().hex
        self.evaluator_token = evaluator_token
        self.max_summaries = int(max_summaries or 0)
        self.allow_model_finish = bool(allow_model_finish)
        self.sequence = 0
        self.finished = False
        self.fault = None
        self.current_call = None
        self.calls = {}
        self.used_requests = set()
        self.description = export_robot(sim)
        self.start = robot_state(sim, self.description)
        self.obs_cache = {}
        self.log = (self.run_dir / "commands.jsonl").open("a", buffering=1)
        self.save_initial()

    def save_initial(self):
        import mujoco
        from .snapshot_archive import pack_snapshot
        mujoco.mj_saveModel(self.sim.model, str(self.run_dir / "initial.mjb"), None)
        pack_snapshot(self.run_dir / "initial.mjb")
        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        state = np.empty(mujoco.mj_stateSize(self.sim.model, spec))
        mujoco.mj_getState(self.sim.model, self.sim.data, state, spec)
        np.savez(self.run_dir / "initial_state.npz", state=state, specification=int(spec))
        dump(self.run_dir / "contract.json", {
            "profile": "robocasa_native12", "joint_command_only": False,
            "session_id": self.session_id, "facts": self.sim.facts,
            "step_s": 0.05, "official_first_success_latch": True,
            "source_commit": "e0190ddb757955131578e9f9071f4ee8e7113f7a",
        })

    def public(self):
        return {"sequence": self.sequence, "robot": robot_state(self.sim, self.description),
                "session_id": self.session_id}

    def event(self, **fields):
        self.log.write(json.dumps({"time": time.time(), **fields}, allow_nan=False) + "\n")
        self.log.flush()
        os.fsync(self.log.fileno())

    def dispatch(self, request):
        if request.get("session_id") != self.session_id or not secrets.compare_digest(
                str(request.get("token", "")), self.token):
            raise ProtocolError("wrong session binding")
        if request.get("expected_sequence") != self.sequence:
            raise ProtocolError("stale sequence; do not replay a motion")
        rid = request.get("request_id")
        if not isinstance(rid, str) or not rid or rid in self.used_requests:
            raise ProtocolError("missing or repeated request id")
        op = request.get("op")
        if op == "agent_final":
            if not self.evaluator_token or not secrets.compare_digest(
                    self.evaluator_token, str(request.get("evaluator_token", ""))):
                raise ProtocolError("wrong evaluator finish identity")
            args = request.get("args") or {}
            if (args.get("finish_kind") != "summary_limit" or self.max_summaries <= 0
                    or args.get("completed_summaries") != self.max_summaries):
                raise ProtocolError(f"evaluator finish requires the {self.max_summaries}-summary boundary")
            return self.finish_after_reply(rid, "summary_limit")
        allowed = {"bootstrap", "begin", "end", "state", "observe", "step", "finish"}
        if op not in allowed:
            raise ProtocolError("only atomic state / sensing / step / finish operations exist")
        args = request.get("args", {})
        if not isinstance(args, dict):
            raise ProtocolError("args must be an object")
        if op in {"bootstrap", "state"}:
            out = self.public()
            if op == "bootstrap":
                out.update(description=self.description, start=self.start, facts=self.sim.facts)
            self.used_requests.add(rid)
            return out
        if self.finished or self.fault:
            raise ProtocolError("session closed or faulted")
        if op == "begin":
            cid = request.get("call_id")
            if self.current_call or not isinstance(cid, str) or not cid.isalnum() or cid in self.calls:
                raise ProtocolError("another call active, invalid or repeated call id")
            snapshot = source_snapshot(self.workspace, self.run_dir / "source_versions" / cid)
            self.current_call = cid
            self.calls[cid] = snapshot["sha256"]
            dump(self.run_dir / "source_versions" / cid / "receipt.json", snapshot)
            self.event(kind="begin", call_id=cid, source_sha256=snapshot["sha256"], sequence=self.sequence)
            self.used_requests.add(rid)
            return self.public()
        if not self.current_call or request.get("call_id") != self.current_call:
            raise ProtocolError("operation needs its own active call")
        if op == "end":
            self.event(kind="end", call_id=self.current_call, sequence=self.sequence)
            self.current_call = None
            self.used_requests.add(rid)
            return self.public()
        if op == "finish":
            if not self.allow_model_finish:
                raise ProtocolError("simulator determines completion; explicit model finish is disabled")
            reason = args.get("reason")
            if not isinstance(reason, str) or not reason.strip():
                raise ProtocolError("finish requires the agent's explicit reason")
            self.finished = True
            self.write_score("official_success" if self.sim.success else
                             "official_horizon" if self.sim.over else "agent_finish", reason)
            self.used_requests.add(rid)
            return self.public()
        if op == "observe":
            cams = args.get("cams", ["left", "right", "wrist"])
            if not isinstance(cams, list) or not cams or len(set(cams)) != len(cams) or any(
                    c not in {"left", "right", "wrist"} for c in cams):
                raise ProtocolError("unknown camera")
            # Demand rendering is cached at an action sequence; sensing never steps physics.
            if any(cam not in self.obs_cache for cam in cams):
                observation = self.sim.observe(["left", "right", "wrist"], robot_mask=True)
                self.obs_cache.update({cam: observation for cam in observation["images"]})
            obs = {"step": self.sim.steps, "proprio": self.sim.proprio()}
            for field in ("images", "depth", "robot", "cameras"):
                obs[field] = {c: self.obs_cache[c][field][c] for c in cams}
            self.used_requests.add(rid)
            return {**self.public(), "obs": obs}
        action = np.asarray(args.get("action"), dtype=np.float64)
        if action.shape != (12,) or not np.isfinite(action).all():
            raise ProtocolError("action must contain twelve finite values")
        if self.sim.over:
            raise ProtocolError("official episode already terminated")
        self.used_requests.add(rid)  # accepted actions are never retried, even after an exception
        self.event(kind="accepted", request_id=rid, call_id=self.current_call,
                   sequence=self.sequence, action=action.tolist(), source_sha256=self.calls[self.current_call])
        try:
            self.sim.step(action)
        except Exception as exc:
            self.fault = f"{type(exc).__name__}: {exc}"
            self.event(kind="uncertain_execution", request_id=rid, error=self.fault)
            self.write_score("infrastructure_failure", self.fault)
            raise
        self.sequence += 1
        self.obs_cache.clear()
        private = self.sim.status()
        self.event(kind="committed", request_id=rid, call_id=self.current_call,
                   sequence=self.sequence, step=self.sim.steps, success=bool(self.sim.success),
                   tcp=self.sim.tcp().tolist(), robot_qpos=self.public()["robot"]["qpos"].tolist())
        if private["over"]:
            self.write_score("official_success" if self.sim.success else "official_horizon")
        return self.public()

    def finish_after_reply(self, request_id, finish_kind):
        runtime = self.workspace / ".runtime"
        pending = runtime / "pending.json"
        if self.finished or self.fault or pending.exists() or pending.is_symlink():
            raise ProtocolError("episode is closed, faulted or has an uncertain action")
        if runtime.is_symlink() or not runtime.is_dir():
            raise ProtocolError("invalid workspace runtime directory")
        identity = {"session_id": self.session_id, "sequence": self.sequence}
        detail = SUMMARY_REASON if finish_kind == "summary_limit" else FINAL_REASON
        write_receipt(runtime / "model_finished.json", {**identity, "reason": detail})
        reason = ("official_success" if self.sim.success else
                  "official_horizon" if self.sim.over else finish_kind)
        self.write_score(reason, detail)
        self.used_requests.add(request_id)
        self.finished = True
        return identity

    def write_score(self, reason, detail=None):
        # Infrastructure faults are unscored, never converted into benchmark zeros.
        dump(self.run_dir / "score.json", {
            "official_score": None if self.fault else float(self.sim.success),
            "scored": not bool(self.fault), "success": bool(self.sim.success),
            "step": self.sim.steps, "horizon": self.sim.horizon,
            "reason": reason, "detail": detail, "session_id": self.session_id,
        })

    def serve(self, path):
        path = Path(path)
        if path.exists():
            raise FileExistsError(path)
        with socket.socket(socket.AF_UNIX) as listener:
            listener.bind(str(path))
            os.chmod(path, 0o600)
            listener.listen(8)
            try:
                while not self.finished and not self.fault:
                    with listener.accept()[0] as conn:
                        conn.settimeout(120)
                        try:
                            value = self.dispatch(wire.recv(conn))
                            response = {"ok": True, "value": value}
                        except Exception as exc:
                            response = {"ok": False, "error": str(exc), "error_type": type(exc).__name__}
                        try:
                            wire.send(conn, response)
                        except wire.WireError as exc:
                            if not isinstance(exc.__cause__, OSError):
                                raise
                            print(f"Episode client disconnected while sending reply: {exc}", file=sys.stderr, flush=True)
            finally:
                path.unlink(missing_ok=True)
                self.log.close()
