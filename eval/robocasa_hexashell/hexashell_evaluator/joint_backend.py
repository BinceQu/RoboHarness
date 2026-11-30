"""RoboHarness joint-actuator-only boundary for the pinned HexaShell scene."""
import secrets
import numpy as np

from .backend import Backend, ProtocolError, dump
from .joint_control import ActuatorRelay, controller_description


class JointBackend(Backend):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.description["joint_control"] = controller_description(self.sim, self.description)
        self.relay = ActuatorRelay(self.sim, self.description)
        self.joint_ids = [self.sim.model.actuator(n).id for n in self.description["actuators"]]
        self.joint_ranges = self.sim.model.actuator_ctrlrange[self.joint_ids].copy()
        contract = self.run_dir / "contract.json"
        import json
        value = json.loads(contract.read_text())
        value.update(profile="robocasa_joint_actuator", joint_command_only=True,
                     physics_step_s=self.description["joint_control"]["dt"],
                     actuators=self.description["actuators"],
                     substeps_per_control=self.description["joint_control"]["substeps_per_control"])
        dump(contract, value)

    def dispatch(self, request):
        op = request.get("op")
        if op == "step":
            raise ProtocolError("Cartesian/policy commands are forbidden; send named joint actuator commands")
        if op not in {"joint_ready", "joint_step"}:
            if self.relay.prepared and op in {"observe", "end", "finish"}:
                raise ProtocolError("complete the active control period before observing or finishing")
            return super().dispatch(request)
        if request.get("session_id") != self.session_id or not secrets.compare_digest(
                str(request.get("token", "")), self.token):
            raise ProtocolError("wrong session binding")
        if request.get("expected_sequence") != self.sequence:
            raise ProtocolError("stale sequence; do not replay a substep")
        rid = request.get("request_id")
        if not isinstance(rid, str) or not rid or rid in self.used_requests:
            raise ProtocolError("missing or repeated request id")
        if self.finished or self.fault or self.sim.over:
            raise ProtocolError("official episode terminated or faulted")
        if not self.current_call or request.get("call_id") != self.current_call:
            raise ProtocolError("operation needs its own active call")
        args = request.get("args", {})
        if not isinstance(args, dict):
            raise ProtocolError("args must be an object")
        if op == "joint_ready":
            state = self.relay.prepare()
            self.used_requests.add(rid)
            return {**self.public(), "relay": state}
        if args.get("actuators") != self.description["actuators"]:
            raise ProtocolError("joint command must name the complete ordered actuator set")
        if args.get("dt") != self.description["joint_control"]["dt"]:
            raise ProtocolError("joint command must last exactly one official physics substep")
        try:
            command = np.asarray(args.get("values"), dtype=np.float64)
        except (TypeError, ValueError):
            raise ProtocolError("invalid actuator values") from None
        if command.shape != (len(self.joint_ids),) or not np.isfinite(command).all():
            raise ProtocolError("one finite value per actuator is required")
        if np.any(command < self.joint_ranges[:, 0]) or np.any(command > self.joint_ranges[:, 1]):
            raise ProtocolError("actuator command exceeds the official control range")
        if not self.relay.prepared:
            raise ProtocolError("prepare robot substep feedback first")
        self.used_requests.add(rid)
        self.event(kind="accepted_joint", request_id=rid, call_id=self.current_call,
                   sequence=self.sequence, actuators=self.description["actuators"],
                   values=command.tolist(), dt=args["dt"], source_sha256=self.calls[self.current_call])
        try:
            state = self.relay.step(command)
        except Exception as exc:
            self.fault = f"{type(exc).__name__}: {exc}"
            self.write_score("infrastructure_failure", self.fault)
            self.event(kind="uncertain_joint_execution", request_id=rid, error=self.fault)
            raise
        self.sequence += 1
        self.obs_cache.clear()
        self.event(kind="committed_joint", request_id=rid, call_id=self.current_call,
                   sequence=self.sequence, step=self.sim.steps,
                   physics_substeps=self.relay.completed_substeps, success=bool(self.sim.success))
        if self.sim.over:
            self.write_score("official_success" if self.sim.success else "official_horizon")
        return {**self.public(), "relay": state}

    def finish_after_reply(self, request_id, finish_kind):
        if self.relay.prepared or self.sequence % self.description["joint_control"]["substeps_per_control"]:
            raise ProtocolError("incomplete control period at agent finish")
        return super().finish_after_reply(request_id, finish_kind)

    def serve(self, path):
        try:
            return super().serve(path)
        finally:
            self.relay.close()
