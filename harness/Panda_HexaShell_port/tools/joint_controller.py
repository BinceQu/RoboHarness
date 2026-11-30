"""The pinned official controller algorithms, running inside the workspace.

Input: a local HexaShell 12D planning command. Output over the socket: one
named robot actuator vector for one 2 ms physics substep, never Cartesian RPC.
"""
from types import SimpleNamespace
import copy
import mujoco
import numpy as np

from hexashell_control.controllers.parts.arm.osc import OperationalSpaceController
from hexashell_control.controllers.parts.generic.joint_pos import JointPositionController
from hexashell_control.controllers.parts.gripper.simple_grip import SimpleGripController
from hexashell_control.controllers.parts.mobile_base.joint_vel import (
    MobileBaseJointVelocityController, LegacyMobileBaseJointVelocityController)


class ModelView:
    def __init__(self, model): self._model = model
    def __getattr__(self, key): return getattr(self._model, key)
    def site_name2id(self, name): return self._model.site(name).id
    def joint_name2id(self, name): return self._model.joint(name).id
    def joint_id2name(self, index): return self._model.joint(index).name


class DataView:
    def __init__(self, sim): self.sim = sim
    def __getattr__(self, key): return getattr(self.sim.data, key)
    def get_site_jacp(self, name):
        p, r = np.zeros((3, self.sim.model.nv)), np.zeros((3, self.sim.model.nv))
        mujoco.mj_jacSite(self.sim.model, self.sim.data, p, r, self.sim.model.site(name).id)
        return p
    def get_site_jacr(self, name):
        p, r = np.zeros((3, self.sim.model.nv)), np.zeros((3, self.sim.model.nv))
        mujoco.mj_jacSite(self.sim.model, self.sim.data, p, r, self.sim.model.site(name).id)
        return r
    def get_site_xvelp(self, name): return self.get_site_jacp(name) @ self.sim.data.qvel
    def get_site_xvelr(self, name): return self.get_site_jacr(name) @ self.sim.data.qvel


class Controller:
    def __init__(self, mirror, spec):
        self.mirror, self.spec = mirror, spec
        m = mirror.model
        view = SimpleNamespace(model=ModelView(m), data=DataView(mirror),
                               forward=lambda: mujoco.mj_forward(m, mirror.data))
        kinds = {c.__name__: c for c in (OperationalSpaceController, JointPositionController,
                 SimpleGripController, MobileBaseJointVelocityController,
                 LegacyMobileBaseJointVelocityController)}
        self.parts = {}
        for name, item in spec["parts"].items():
            instance = kinds[item["kind"]].__new__(kinds[item["kind"]])
            instance.__dict__.update(copy.deepcopy(item["fields"]))
            instance.sim = view
            ids = [m.joint(n).id for n in item["joints"]]
            instance.joint_index = ids
            instance.qpos_index = [int(m.jnt_qposadr[j]) for j in ids]
            instance.qvel_index = [int(m.jnt_dofadr[j]) for j in ids]
            if "Gripper" in item["kind"] or item["kind"] == "SimpleGripController":
                instance.actuator_index = [m.actuator(n).id for n in item["actuators"]]
            self.parts[name] = instance
        self.grippers = copy.deepcopy(spec["gripper"])

    def export_state(self):
        return {"parts": {name: {k: v for k, v in vars(c).items() if k != "sim"}
                          for name, c in self.parts.items()}, "grippers": self.grippers}

    def restore(self, state):
        for name, fields in state["parts"].items():
            self.parts[name].__dict__.update(fields)
        self.grippers = state["grippers"]

    def command(self, action, policy_step):
        # Exact HybridMobileBase goal semantics, including its gripper ramp
        # and achieved/desired frame choice; these algorithms are public here.
        action = np.asarray(action).copy()
        if policy_step:
            for name, part in self.parts.items():
                start, end = self.spec["split"][name]
                value = action[start:end]
                if name in self.grippers:
                    grip = self.grippers[name]
                    grip["current_action"] = np.clip(grip["current_action"] +
                        np.array([-1., 1.]) * grip["speed"] * np.sign(value), -1., 1.)
                    value = grip["current_action"]
                if name in self.spec["arms"] and hasattr(part, "set_goal_update_mode"):
                    part.set_goal_update_mode("desired" if action[-1] > 0 else "achieved")
                part.set_goal(value)
        for name in self.spec["arms"]:
            part = self.parts[name]
            site = self.mirror.model.site(f"{part.naming_prefix}{part.part_name}_center").id
            part.update_origin(self.mirror.data.site_xpos[site].copy(),
                               self.mirror.data.site_xmat[site].reshape(3, 3).copy())
        command = self.mirror.data.ctrl.copy()
        for name, part in self.parts.items():
            if self.spec["enabled"].get(name, False):
                ids = [self.mirror.model.actuator(n).id for n in self.spec["parts"][name]["actuators"]]
                ranges = self.mirror.model.actuator_ctrlrange[ids]
                command[ids] = np.clip(part.run_controller(), ranges[:, 0], ranges[:, 1])
        return command

    def sync_public(self):
        # The evaluator's native controller is deliberately never run. Public
        # planning metadata comes from this actual local controller instead.
        arm = self.parts["right"]
        for key in ("kp", "kd", "origin_ori", "output_min", "output_max", "input_min", "input_max"):
            setattr(self.mirror.osc, key, np.asarray(getattr(arm, key)).copy())
        for grip in self.grippers.values():
            self.mirror.gripper.current_action = np.asarray(grip["current_action"]).copy()
