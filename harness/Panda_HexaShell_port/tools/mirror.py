"""Robot-only FK / IK mirror. This process never simulates the kitchen.

The official arm/base controllers consume the 12D actions in the evaluator.
HexaShell's unmodified local planner uses only this robot's proprioception.
"""
from types import SimpleNamespace

import mujoco
import numpy as np

from hexashell.benches import arm as A


class LegacyMobileBaseJointVelocityController:
    def _check_forward_joint_reversed(self):
        return self.reversed

    def get_base_pose(self):
        return self.pos.copy(), self.ori.copy()


class MobileBaseJointVelocityController(LegacyMobileBaseJointVelocityController):
    pass


class RobotMirror:
    def __init__(self, transport, description, state):
        self.transport, self.description = transport, description
        self.model = mujoco.MjModel.from_xml_string(description["xml"])
        self.data = mujoco.MjData(self.model)
        self.to_start = np.asarray(description["to_start"], float)
        self.site_id = self.model.site("gripper0_right_grip_site").id
        self.base_id = self.model.body("mobilebase0_base").id
        self.link0_id = self.model.body("robot0_link0").id
        self.shoulder_id = self.model.body("robot0_link2").id
        self.arm_qpos, self.arm_dof, self.arm_limits = A.arm_joints(self.model)
        self.finger_qpos = [int(self.model.jnt_qposadr[self.model.joint(j).id]) for j in
                           ("gripper0_right_finger_joint1", "gripper0_right_finger_joint2")]
        self.finger_dof = [int(self.model.jnt_dofadr[self.model.joint(j).id]) for j in
                          ("gripper0_right_finger_joint1", "gripper0_right_finger_joint2")]
        self.osc = SimpleNamespace(name="OSC_POSE", input_type="delta")
        base_kind = state["base"]["kind"]
        kinds = {c.__name__: c for c in (LegacyMobileBaseJointVelocityController,
                                        MobileBaseJointVelocityController)}
        if base_kind not in kinds:
            raise RuntimeError(f"unsupported official controller: {base_kind}")
        self.base_controller = kinds[base_kind]()
        self.gripper = SimpleNamespace(current_action=None)
        self.env = SimpleNamespace(action_dim=12, robots=[SimpleNamespace(
            composite_controller=SimpleNamespace(part_controllers={
                "right": self.osc, "base": self.base_controller}), gripper={"right": self.gripper})])
        self.joint_controller = None
        self.update(state)
        if "joint_control" in description:
            from tools.joint_controller import Controller
            self.joint_controller = Controller(self, description["joint_control"])
            self.joint_controller.sync_public()

    def update(self, state):
        m, d, desc = self.model, self.data, self.description
        d.qpos[:] = state["qpos"]
        d.qvel[:] = state["qvel"]
        d.ctrl[:] = state["ctrl"]
        m.dof_frictionloss[:] = state["friction"]
        mujoco.mj_forward(m, d)
        # Preserve the exact measured robot kinematics/velocity for feedback;
        # scratch IK still runs entirely in this robot-only model.
        for group, ids in (("bodies", [m.body(n).id for n in desc["bodies"]]),
                           ("sites", [m.site(n).id for n in desc["sites"]]),
                           ("joints", [m.joint(n).id for n in desc["joints"]])):
            for key, values in state[group].items():
                getattr(d, key)[ids] = values
        for key, value in state["osc"].items():
            setattr(self.osc, key, np.asarray(value).copy())
        for key, value in state["base"].items():
            setattr(self.base_controller, key, value)
        self.gripper.current_action = np.asarray(state["gripper_level"]).copy()
        self.twist = np.asarray(state["arm_velocity"]).copy()
        self.steps, self.horizon, self.over = state["step"], state["horizon"], state["over"]
        if self.joint_controller is not None:
            self.joint_controller.sync_public()

    def step(self, action):
        if self.joint_controller is not None:
            import json
            path = self.transport.root / ".runtime/policy_actions.jsonl"
            with path.open("a") as log:
                log.write(json.dumps({"step": self.steps, "action": np.asarray(action).tolist()}) + "\n")
            reply = self.transport.request("joint_ready")
            self.update(reply["robot"])
            while reply["relay"]["prepared"]:
                command = self.joint_controller.command(action, reply["relay"]["policy_step"])
                reply = self.transport.request("joint_step", actuators=self.description["actuators"],
                    values=command, dt=self.description["joint_control"]["dt"])
                self.update(reply["robot"])
            return not self.over
        reply = self.transport.request("step", action=np.asarray(action, float))
        self.update(reply["robot"])
        return not self.over

    def arm_velocity(self):
        return self.twist[:3].copy(), self.twist[3:].copy()

    def status(self):
        return {"step": self.steps, "horizon": self.horizon, "over": self.over}

    def body(self, index):
        pose = np.eye(4)
        pose[:3, :3] = self.data.xmat[index].reshape(3, 3)
        pose[:3, 3] = self.data.xpos[index]
        return self.to_start @ pose

    def site_pose(self):
        pose = np.eye(4)
        pose[:3, :3] = self.data.site_xmat[self.site_id].reshape(3, 3)
        pose[:3, 3] = self.data.site_xpos[self.site_id]
        return self.to_start @ pose

    def tcp(self):
        pose = self.site_pose()
        pose[:3, :3] = pose[:3, :3] @ A.PANDA_SITE_TO_TOOL
        return pose

    def base(self):
        return np.asarray(A.planar(self.body(self.base_id)))

    def link0(self):
        return self.body(self.link0_id)

    def shoulder(self):
        return self.body(self.shoulder_id)[:3, 3]

    def finger_width(self):
        q = self.data.qpos[self.finger_qpos]
        return float(q[0] - q[1])

    def finger_speed(self):
        v = self.data.qvel[self.finger_dof]
        return float(abs(v[0] - v[1]))

    def arm_joints(self):
        return self.data.qpos[self.arm_qpos].copy()

    def proprio(self):
        i = self.model.jnt_qposadr[self.model.joint("mobilebase0_joint_torso_height").id]
        return {"tcp": self.tcp(), "base": self.base(), "width": self.finger_width(),
                "joints": self.arm_joints(), "torso": float(self.data.qpos[i])}

    def observe(self, cams=None, robot_mask=True):
        return self.transport.request("observe", cams=list(cams or ("left", "right", "wrist")))["obs"]
