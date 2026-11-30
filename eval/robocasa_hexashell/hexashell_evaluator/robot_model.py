"""Export only robot geometry, inertias and proprioception, never the kitchen.

The workspace evaluates FK / IK, robot inertia and the official controllers
in a geometry-free robot model. It never steps that model. Scene dynamics and
the official task checker run only in the evaluator.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
import numpy as np

PREFIXES = ("robot0_", "gripper0_", "mobilebase0_")
FIXED_ROBOT_MOUNTS = {"manipulator_mount"}


def numbers(value):
    return " ".join(format(float(v), ".17g") for v in np.asarray(value).reshape(-1))


def export_robot(sim):
    import mujoco
    m = sim.model
    bodies = [i for i in range(1, m.nbody) if (m.body(i).name or "").startswith(PREFIXES)
              or m.body(i).name in FIXED_ROBOT_MOUNTS]
    keep = set(bodies)
    root = ET.Element("mujoco", model="PandaOmron_proprioception_only")
    ET.SubElement(root, "compiler", angle="radian", autolimits="true")
    ET.SubElement(root, "option", gravity=numbers(m.opt.gravity), timestep=str(float(m.opt.timestep)))
    world = ET.SubElement(root, "worldbody")
    elements = {0: world}
    joint_names, actuator_names = [], []
    for i in bodies:
        parent = int(m.body_parentid[i])
        if parent and parent not in keep:
            raise ValueError("robot has an unexported nonrobot parent")
        body = ET.SubElement(elements[parent], "body", name=m.body(i).name,
                             pos=numbers(m.body_pos[i]), quat=numbers(m.body_quat[i]))
        elements[i] = body
        if m.body_mass[i] > 0:
            ET.SubElement(body, "inertial", mass=str(float(m.body_mass[i])),
                          pos=numbers(m.body_ipos[i]), quat=numbers(m.body_iquat[i]),
                          diaginertia=numbers(m.body_inertia[i]))
        for j in range(m.njnt):
            if int(m.jnt_bodyid[j]) != i:
                continue
            kind = {0: "free", 1: "ball", 2: "slide", 3: "hinge"}[int(m.jnt_type[j])]
            if kind not in {"slide", "hinge"}:
                raise ValueError("PandaOmron export expects scalar robot joints")
            name = m.joint(j).name
            joint_names.append(name)
            ET.SubElement(body, "joint", name=name, type=kind,
                          pos=numbers(m.jnt_pos[j]), axis=numbers(m.jnt_axis[j]),
                          limited="true" if m.jnt_limited[j] else "false",
                          range=numbers(m.jnt_range[j]), ref=str(float(m.qpos0[m.jnt_qposadr[j]])),
                          armature=str(float(m.dof_armature[m.jnt_dofadr[j]])),
                          damping=str(float(m.dof_damping[m.jnt_dofadr[j]])),
                          frictionloss=str(float(m.dof_frictionloss[m.jnt_dofadr[j]])))
        for s in range(m.nsite):
            if int(m.site_bodyid[s]) == i:
                ET.SubElement(body, "site", name=m.site(s).name or f"robot_site_{s}",
                              pos=numbers(m.site_pos[s]), quat=numbers(m.site_quat[s]), size="0.001")
    actuators = ET.SubElement(root, "actuator")
    for a in range(m.nu):
        j = int(m.actuator_trnid[a, 0])
        if int(m.actuator_trntype[a]) != 0 or j < 0 or m.joint(j).name not in joint_names:
            continue
        name = m.actuator(a).name or f"robot_actuator_{a}"
        actuator_names.append(name)
        ET.SubElement(actuators, "general", name=name, joint=m.joint(j).name,
                      gear=numbers(m.actuator_gear[a]), gainprm=numbers(m.actuator_gainprm[a]),
                      biasprm=numbers(m.actuator_biasprm[a]),
                      ctrllimited="true" if m.actuator_ctrllimited[a] else "false",
                      ctrlrange=numbers(m.actuator_ctrlrange[a]))
    xml = ET.tostring(root, encoding="unicode")
    # Compiling here also rejects unsupported robot variants before any motion.
    mirror = mujoco.MjModel.from_xml_string(xml)
    if mirror.nq != len(joint_names) or mirror.nu != len(actuator_names):
        raise ValueError("robot mirror dimensions changed")
    return {"xml": xml, "joints": joint_names, "actuators": actuator_names,
            "bodies": [m.body(i).name for i in bodies],
            "sites": [m.site(s).name for s in range(m.nsite) if int(m.site_bodyid[s]) in keep],
            "to_start": sim.to_start.copy()}


def robot_state(sim, description):
    import mujoco
    m, d = sim.model, sim.data
    robot = sim.env.robots[0]
    parts = robot.composite_controller.part_controllers
    osc, base = parts["right"], parts["base"]
    joints = [m.joint(name).id for name in description["joints"]]
    qa = [int(m.jnt_qposadr[j]) for j in joints]
    va = [int(m.jnt_dofadr[j]) for j in joints]
    actuators = [m.actuator(name).id for name in description["actuators"]]
    bodies = [m.body(name).id for name in description["bodies"]]
    sites = [m.site(name).id for name in description["sites"]]
    pos, ori = base.get_base_pose()
    site_velocity, link_velocity = np.zeros(6), np.zeros(6)
    mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_SITE, sim.site_id, site_velocity, 0)
    mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, sim.link0_id, link_velocity, 0)
    rotation = d.xmat[sim.link0_id].reshape(3, 3)
    offset = d.site_xpos[sim.site_id] - d.xpos[sim.link0_id]
    linear = site_velocity[3:] - link_velocity[3:] - np.cross(link_velocity[:3], offset)
    arm_velocity = np.concatenate([rotation.T @ linear, rotation.T @ (site_velocity[:3] - link_velocity[:3])])
    return {
        "qpos": d.qpos[qa].copy(), "qvel": d.qvel[va].copy(),
        "ctrl": d.ctrl[actuators].copy(), "friction": m.dof_frictionloss[va].copy(),
        "bodies": {key: getattr(d, key)[bodies].copy() for key in
                   ("xpos", "xquat", "xmat", "xipos", "ximat")},
        "sites": {key: getattr(d, key)[sites].copy() for key in ("site_xpos", "site_xmat")},
        "joints": {key: getattr(d, key)[joints].copy() for key in ("xanchor", "xaxis")},
        "osc": {key: np.asarray(getattr(osc, key)).copy() for key in
                ("output_max", "output_min", "input_max", "input_min", "kp", "kd", "origin_ori")},
        "base": {"kind": type(base).__name__, "actuator_min": np.asarray(base.actuator_min),
                 "actuator_max": np.asarray(base.actuator_max), "init_ori": np.asarray(base.init_ori),
                 "pos": np.asarray(pos), "ori": np.asarray(ori),
                 "reversed": bool(base._check_forward_joint_reversed())
                 if hasattr(base, "_check_forward_joint_reversed") else False},
        "gripper_level": np.asarray(robot.gripper["right"].current_action).copy(),
        "arm_velocity": arm_velocity,
        "step": sim.steps, "horizon": sim.horizon, "over": sim.over,
        "proprio": sim.proprio(),
    }
