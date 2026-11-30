"""Per-session local tools, one atomic action RPC at a time, ordinary Python.

Use ``with connect() as robot: ...`` in a task-specific scratch script. All
planning, checks, perception and macros execute in this workspace process.
Source edits take effect when the next script / CLI invocation starts.
"""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import pickle
import socket
import uuid

import numpy as np
from PIL import Image

from hexashell.benches import arm as A, wire
from hexashell.benches.armserver import ArmServer, Refused
from hexashell.benches.robocasa.control import Robot as Controller, FLOOR_Z
from hexashell.benches.robocasa.host import CasaHost
from hexashell.benches.armhost import camera_checker
from hexashell.benches.robocasa.proxy import Robot
from hexashell.benches.session import SimError, SimRefused
from hexashell.kernel.host import CallFailed, Stop
from hexashell.robot.proxy import Blocked, Dropped, NotExecuted, RobotError
from hexashell.robot.results import NotFound
from hexashell.vision.rgbd import DepthScene
from tools.mirror import RobotMirror
from tools.feedback import MOTIONS, evidence, preview

ROOT = Path(__file__).resolve().parents[1]


def atomic_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


class Transport:
    def __init__(self, root):
        self.root = root
        self.config = json.loads((root / ".session.json").read_text())
        self.directory = root / ".runtime"
        self.directory.mkdir(exist_ok=True)
        self.cursor = self.directory / "sequence.json"
        self.pending = self.directory / "pending.json"
        if self.pending.exists():
            raise SimError("previous action acknowledgement is uncertain; inspection required, no retry")
        self.sequence = json.loads(self.cursor.read_text())["sequence"] if self.cursor.exists() else 0
        self.call_id = uuid.uuid4().hex
        self.finished = False

    def request(self, op, **args):
        request = {"op": op, "args": args, "session_id": self.config["session_id"],
                   "token": self.config["token"], "expected_sequence": self.sequence,
                   "request_id": uuid.uuid4().hex, "call_id": self.call_id}
        mutation = op in {"step", "joint_step", "finish"}
        if mutation:
            # This fence survives a process crash and an accepted command with a lost ACK.
            atomic_json(self.pending, {k: v for k, v in request.items() if k not in {"token", "args"}})
        try:
            with socket.socket(socket.AF_UNIX) as conn:
                conn.settimeout(float(self.config.get("timeout_s", 180)))
                conn.connect(self.config["socket"])
                wire.send(conn, request)
                response = wire.recv(conn)
        except Exception as exc:
            raise SimError(f"{op} communication failed; never automatically retried: {exc}") from exc
        if not response.get("ok"):
            # Explicit protocol rejection guarantees no action; uncertain engine errors keep the fence.
            if mutation and response.get("error_type") == "ProtocolError":
                self.pending.unlink(missing_ok=True)
            raise SimError(response.get("error", "atomic backend rejected the request"))
        reply = response["value"]
        expected = self.sequence + (op in {"step", "joint_step"})
        if reply.get("session_id") != self.config["session_id"] or reply.get("sequence") != expected:
            raise SimError("invalid action acknowledgement; no automatic retry")
        self.sequence = expected
        atomic_json(self.cursor, {"sequence": self.sequence})
        if mutation:
            self.pending.unlink(missing_ok=True)
        self.finished |= op == "finish"
        return reply


class LocalTools(ArmServer):
    """Upstream motion algorithms executed locally, with an atomic-only link."""
    floor_z = FLOOR_Z
    reach_where = "with the base where it is"

    def __init__(self, sim, start):
        super().__init__()
        self.sim = sim
        self.robot = Controller(sim)
        self.home_joints = np.asarray(start["proprio"]["joints"]).copy()
        base = np.asarray(start["proprio"]["base"])
        self.start_tcp_base = np.linalg.inv(A.planar_pose(*base)) @ start["proprio"]["tcp"]

    def home_goal(self):
        return A.planar_pose(*self.sim.base()) @ self.start_tcp_base

    def op_drive(self, target, about=None):
        target = np.asarray(target, float).reshape(-1)
        if target.size != 3 or not np.all(np.isfinite(target)):
            raise Refused("drive: the target is (x, y, heading in radians)")
        if about is not None:
            about = np.asarray(about, float).reshape(-1)
            if about.size != 2 or not np.all(np.isfinite(about)):
                raise Refused("drive: about is a floor point (x, y)")
        return self._reply(self.robot.drive(target, about))


class Session:
    def __init__(self, transport, opened):
        self.transport = transport
        self.sim = RobotMirror(transport, opened["description"], opened["robot"])
        self.local = LocalTools(self.sim, opened["start"])
        self.failure = None

    @property
    def step(self):
        return self.sim.steps

    @property
    def step_limit(self):
        return self.sim.horizon

    @property
    def over(self):
        return bool(self.sim.over or self.failure or self.transport.finished)

    def over_reason(self):
        if self.failure:
            return self.failure
        if self.step >= self.step_limit:
            return "official control-step horizon reached"
        return "the official episode has ended"

    def fail(self, text):
        self.failure = text

    def call(self, op, **args):
        # This is a local method dispatch, NOT an RPC macro. Only sim.step /
        # sim.observe below can cross the backend socket.
        try:
            reply = self.local.handle(op, args)
        except Refused as exc:
            raise SimRefused(str(exc)) from None
        return {**reply, "status": self.sim.status()}


class Workspace:
    def __init__(self, root=ROOT):
        self.root = Path(root).resolve()
        self.transport = Transport(self.root)
        opened = self.transport.request("bootstrap")
        self.record = self.root / "tool_call_history" / self.transport.call_id
        self.record.mkdir(parents=True)
        self.events = 0
        self.emit_feedback = True
        self.last_feedback = None
        self.session = Session(self.transport, opened)
        config = self.transport.config
        self.scene = None
        if config.get("sam3_url"):
            # Fail explicitly if configured perception is unavailable; no silent degraded profile.
            self.scene = DepthScene(config["sam3_url"], cams=list(CasaHost.cams),
                                    check_cam=camera_checker(CasaHost.cams, CasaHost.aliases), log=self.event)
        self.host = CasaHost(self.session, {"start": opened["start"]["proprio"],
                            "level": float(opened["start"]["gripper_level"][-1]), "facts": opened["facts"]},
                            scene=self.scene, log=self.event, attach=self.attach, on_rows=self.rows)
        self.restore()
        self.robot = Robot(self.dispatch)
        self.transport.request("begin")

    def event(self, value):
        with (self.record / "events.jsonl").open("a") as f:
            f.write(json.dumps(value, default=lambda x: x.tolist() if isinstance(x, np.ndarray) else str(x)) + "\n")

    def rows(self, value):
        with (self.record / "states.jsonl").open("a") as f:
            for row in value:
                f.write(json.dumps(np.asarray(row).tolist()) + "\n")

    def attach(self, kind, array, caption):
        self.events += 1
        path = self.record / f"{self.events:04d}-{kind}.png"
        Image.fromarray(np.asarray(array)).save(path)
        self.event({"kind": "image", "path": str(path), "caption": caption,
                    "step": self.session.step, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        print(f"IMAGE: {path}")

    def dispatch(self, name, args, kwargs):
        start = self.session.step
        previous = self.host._state() if hasattr(self, "record") else None
        self.event({"kind": "call", "name": name, "args": args, "kwargs": kwargs, "step": start})
        try:
            result = self.host.dispatch(name, args, kwargs)
            self.report(name, start, result=result, previous=previous)
            self.event({"kind": "return", "name": name, "result": repr(result),
                        "steps": self.session.step - start, "step": self.session.step})
            return result
        except CallFailed as exc:
            self.event({"kind": "tool_error", "name": name, "error": str(exc),
                        "error_type": exc.kind, "step": self.session.step})
            # Preserve the native kernel worker's exception contract so a
            # scratch script can catch a refused motion or bad measurement.
            # This only translates an explicit host error; it never retries a
            # call, converts an ordinary BLOCKED result, or catches Stop/SimError.
            error_type = {"NotFound": NotFound, "NotExecuted": NotExecuted,
                          "Blocked": Blocked, "Dropped": Dropped,
                          "ValueError": ValueError, "TypeError": TypeError}.get(exc.kind, RobotError)
            error = error_type(exc.text)
            self.report(name, start, error=error, previous=previous)
            raise error from None
        except (Stop, SimError) as exc:
            self.report(name, start, error=exc, previous=previous)
            raise

    def report(self, name, start, *, result=None, error=None, previous=None):
        if not hasattr(self, "record"):
            return
        # _state reads cached robot proprioception and local grasp history only.
        # It does not call dispatch, observe, physics or any private evaluator API.
        directory = self.record / ("feedback-" + uuid.uuid4().hex)
        directory.mkdir()
        value = evidence(name, result, before=start, after=self.session.step,
                         horizon=self.session.step_limit, state=self.host._state(),
                         previous=previous, error=error, pending=self.transport.pending.exists(),
                         directory=directory)
        path = directory / "feedback.json"
        atomic_json(path, value)
        self.last_feedback = preview(value, path)
        atomic_json(self.root / ".runtime/latest_feedback.json", self.last_feedback)
        if self.emit_feedback and name in MOTIONS:
            print("ROBOT_FEEDBACK: " + json.dumps(self.last_feedback, ensure_ascii=False), flush=True)

    def restore(self):
        path = self.root / ".runtime" / "state.pickle"
        if not path.exists():
            return
        state = pickle.loads(path.read_bytes())  # trusted private session state, never backend input
        for key, value in state["controller"].items():
            setattr(self.session.local.robot, key, value)
        if self.session.sim.joint_controller is not None and "joint_controller" in state:
            self.session.sim.joint_controller.restore(state["joint_controller"])
            self.session.sim.joint_controller.sync_public()
        for key, value in state["host"].items():
            setattr(self.host, key, value)
        if self.scene is not None:
            for key, value in state.get("scene", {}).items():
                setattr(self.scene, key, value)
            self.scene.bind(self.host.views, hand=self.host._tcp)

    def save(self):
        controller_exclude = {"sim", "osc", "gripper_model", "base", "elbow", "log"}
        host_exclude = {"session", "log", "attach", "on_rows", "check_cam", "scene"}
        scene_fields = ("masks", "records", "carried", "by_hand", "next_mask", "next_thing")
        state = {"controller": {k: v for k, v in vars(self.session.local.robot).items()
                                if k not in controller_exclude},
                 "host": {k: v for k, v in vars(self.host).items() if k not in host_exclude},
                 "scene": {k: getattr(self.scene, k) for k in scene_fields} if self.scene else {}}
        if self.session.sim.joint_controller is not None:
            state["joint_controller"] = self.session.sim.joint_controller.export_state()
        path = self.root / ".runtime" / "state.pickle"
        temp = path.with_suffix(".tmp")
        temp.write_bytes(pickle.dumps(state))
        temp.replace(path)

    def close(self):
        try:
            self.save()
            if not self.transport.finished and not self.transport.pending.exists():
                self.transport.request("end")
        finally:
            if self.scene:
                self.scene.close()


@contextmanager
def connect(root=ROOT, *, feedback=True):
    """Exclusive per-session workspace. Parallel/replayed physics is rejected."""
    root = Path(root).resolve()
    directory = root / ".runtime"
    directory.mkdir(exist_ok=True)
    with (directory / "control.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("another tool is controlling this session") from None
        workspace = Workspace(root)
        workspace.emit_feedback = feedback
        try:
            # robot._workspace permits explicit finish without adding a backend macro.
            workspace.robot._workspace = workspace
            yield workspace.robot
        finally:
            workspace.close()


def finish(robot, reason):
    result = robot._workspace.transport.request("finish", reason=reason)
    atomic_json(robot._workspace.root / ".runtime/model_finished.json", {"reason": reason,
                "session_id": result["session_id"], "sequence": result["sequence"]})
    return result
