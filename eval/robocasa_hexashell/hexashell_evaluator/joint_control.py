"""Robot-only controller initialization and an atomic actuator relay.

The relay runs the unchanged official env.step loop. At each call where the
official robot would compute control, it waits for a named actuator command
from the workspace instead. No OSC, IK, grasp or task algorithm runs here.
"""
from __future__ import annotations

import queue
import threading
import numpy as np


def plain(value):
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, np.generic):
        return value.item()
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    raise TypeError(f"unsupported controller state: {type(value).__name__}")


def controller_description(sim, description):
    m, robot = sim.model, sim.env.robots[0]
    comp = robot.composite_controller
    if type(comp).__name__ != "HybridMobileBase":
        raise ValueError("only the pinned official PandaOmron hybrid controller is supported")
    parts = {}
    index_fields = {"sim", "joint_index", "qpos_index", "qvel_index", "actuator_index"}
    supported = {"OperationalSpaceController", "JointPositionController", "SimpleGripController",
                 "MobileBaseJointVelocityController", "LegacyMobileBaseJointVelocityController"}
    for name, controller in comp.part_controllers.items():
        kind = type(controller).__name__
        if kind not in supported:
            raise ValueError(f"unsupported controller: {kind}")
        fields = {k: plain(v) for k, v in vars(controller).items() if k not in index_fields}
        parts[name] = {"kind": kind, "fields": fields,
                       "joints": [m.joint(i).name for i in controller.joint_index],
                       "actuators": [m.actuator(i).name for i in robot._ref_actuators_indexes_dict[name]]}
    names = description["actuators"]
    ids = [m.actuator(n).id for n in names]
    return {"parts": parts, "split": dict(comp._action_split_indexes),
            "arms": list(comp.arms), "enabled": dict(robot._enabled_parts),
            "gripper": {k: {"current_action": v.current_action.copy(), "speed": float(v.speed)}
                        for k, v in comp.grippers.items()},
            "actuators": names, "ranges": m.actuator_ctrlrange[ids].copy(),
            "dt": float(m.opt.timestep),
            "substeps_per_control": int(sim.env.control_timestep / sim.env.model_timestep)}


class ActuatorRelay:
    def __init__(self, sim, description):
        self.sim = sim
        self.description = description
        self.ids = [sim.model.actuator(n).id for n in description["actuators"]]
        if set(self.ids) != set(range(sim.model.nu)):
            raise ValueError("every actuator must belong to this robot")
        self.states, self.commands = queue.Queue(1), queue.Queue(1)
        self.thread = None
        self.prepared = False
        self.completed_substeps = 0
        self.index = 0
        self.sim.env.robots[0].control = self.control

    def control(self, action, policy_step=False):
        # Official env.step has already performed its original step1/forward.
        self.states.put(("ready", bool(policy_step)))
        command = self.commands.get(timeout=180)
        if command is None:
            raise RuntimeError("actuator relay aborted without executing the pending substep")
        self.sim.data.ctrl[self.ids] = command

    def run(self):
        try:
            # The task's unchanged control-step / housekeeping / checker order.
            # No native Cartesian controller consumes this dummy vector.
            self.sim.step(np.zeros(self.sim.env.action_dim))
            self.states.put(("complete", None))
        except BaseException as exc:
            self.states.put(("fault", exc))

    def receive(self):
        kind, value = self.states.get(timeout=180)
        if kind == "fault":
            raise RuntimeError(f"official physics failed: {value}") from value
        self.prepared = kind == "ready"
        return {"prepared": self.prepared, "policy_step": bool(value),
                "physics_substeps": self.completed_substeps,
                "substep_index": self.index}

    def prepare(self):
        if self.thread and self.thread.is_alive():
            if not self.prepared:
                raise RuntimeError("relay is already executing")
            return {"prepared": True, "policy_step": self.index == 0,
                    "physics_substeps": self.completed_substeps, "substep_index": self.index}
        if self.sim.over:
            raise RuntimeError("official episode already terminated")
        if self.thread:
            self.thread.join()
        self.index = 0
        self.thread = threading.Thread(target=self.run, name="official-physics", daemon=True)
        self.thread.start()
        return self.receive()

    def step(self, command):
        if not self.prepared:
            raise RuntimeError("prepare the next robot feedback before commanding a substep")
        self.prepared = False
        self.commands.put(command.copy(), timeout=180)
        self.completed_substeps += 1
        self.index += 1
        return self.receive()

    def close(self):
        if self.thread and self.thread.is_alive():
            if self.prepared:
                self.commands.put(None, timeout=1)
            self.thread.join(timeout=10)
