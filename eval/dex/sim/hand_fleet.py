"""Self-contained ShadowHand & SharpaWave MjSpec loader, Panda visual mount, and zero-oracle XML exporter."""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

ASSETS_ROOT = Path(__file__).resolve().parents[1] / "assets"
ROBOTS_DIR = ASSETS_ROOT / "robots"
OBJECTS_DIR = ASSETS_ROOT / "objects"
TEXTURES_DIR = ASSETS_ROOT / "studio_textures"

HAND_SPECS: Dict[str, Dict[str, Any]] = {
    "shadow": {
        "display_name": "Shadow Dexterous Hand",
        "hand_dof": 20,
        "xml_right": ROBOTS_DIR / "shadow_hand/right_hand.xml",
        "xml_left": ROBOTS_DIR / "shadow_hand/left_hand.xml",
        "tip_bodies_right": {
            "FF": ("rh_ffdistal", [0.0, 0.0, 0.030]),
            "MF": ("rh_mfdistal", [0.0, 0.0, 0.030]),
            "RF": ("rh_rfdistal", [0.0, 0.0, 0.030]),
            "LF": ("rh_lfdistal", [0.0, 0.0, 0.030]),
            "TH": ("rh_thdistal", [0.0, 0.001, 0.034]),
        },
        "tip_bodies_left": {
            "FF": ("lh_ffdistal", [0.0, 0.0, 0.030]),
            "MF": ("lh_mfdistal", [0.0, 0.0, 0.030]),
            "RF": ("lh_rfdistal", [0.0, 0.0, 0.030]),
            "LF": ("lh_lfdistal", [0.0, 0.0, 0.030]),
            "TH": ("lh_thdistal", [0.0, 0.001, 0.034]),
        },
        "palm_right": ("rh_palm", [0.0, -0.015, 0.052]),
        "palm_left": ("lh_palm", [0.0, -0.015, 0.052]),
    },
    "sharpa_wave": {
        "display_name": "Sharpa Wave 22-DoF Hand",
        "hand_dof": 22,
        "xml_right": ROBOTS_DIR / "sharpa_wave/right_hand.xml",
        "tip_bodies_right": {
            "TH": ("right_thumb_DP", [0.0, 0.0, 0.024]),
            "FF": ("right_index_DP", [0.0, 0.0, 0.022]),
            "MF": ("right_middle_DP", [0.0, 0.0, 0.022]),
            "RF": ("right_ring_DP", [0.0, 0.0, 0.022]),
            "LF": ("right_pinky_DP", [0.0, 0.0, 0.020]),
        },
        "palm_right": ("right_hand_C_MC", [0.0, 0.018, 0.078]),
    },
}

COUNTER_PBR_TEXTURES: Dict[str, Path] = {
    "oak_wood": TEXTURES_DIR / "seamless_light_oak.png",
    "walnut_wood": TEXTURES_DIR / "seamless_walnut.png",
    "warm_walnut": TEXTURES_DIR / "seamless_walnut.png",
}


def euler_xyz_to_quat(rx: float, ry: float, rz: float) -> List[float]:
    cx, sx = math.cos(rx * 0.5), math.sin(rx * 0.5)
    cy, sy = math.cos(ry * 0.5), math.sin(ry * 0.5)
    cz, sz = math.cos(rz * 0.5), math.sin(rz * 0.5)
    w = cx * cy * cz + sx * sy * sz
    x = sx * cy * cz - cx * sy * sz
    y = cx * sy * cz + sx * cy * sz
    z = cx * cy * sz - sx * sy * cz
    return [float(w), float(x), float(y), float(z)]


def make_studio_floor_spec(name: str, timestep: float = 0.002) -> mujoco.MjSpec:
    """Clean minimalist studio cyclorama base spec (used by 88-key piano)."""
    spec = mujoco.MjSpec()
    spec.modelname = name
    spec.compiler.degree = False
    spec.option.timestep = float(timestep)
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10.0
    spec.option.noslip_iterations = 3
    spec.option.iterations = 60
    spec.option.ls_iterations = 20

    spec.visual.global_.offwidth = 960
    spec.visual.global_.offheight = 720
    spec.visual.headlight.diffuse = [0.65, 0.65, 0.68]
    spec.visual.headlight.ambient = [0.30, 0.30, 0.32]
    spec.visual.headlight.specular = [0.22, 0.22, 0.22]

    sky = spec.add_texture(
        name="sky_tex",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.92, 0.94, 0.96],
        rgb2=[0.74, 0.78, 0.84],
        width=512,
        height=512,
    )
    del sky
    spec.worldbody.add_light(
        name="key_light",
        pos=[0.85, -0.85, 1.85],
        dir=[-0.42, 0.42, -1.0],
        diffuse=[0.85, 0.84, 0.80],
        specular=[0.30, 0.30, 0.30],
        castshadow=True,
    )
    spec.worldbody.add_light(
        name="fill_light",
        pos=[-0.9, 0.9, 1.4],
        dir=[0.5, -0.5, -0.8],
        diffuse=[0.42, 0.46, 0.54],
        specular=[0.12, 0.12, 0.12],
        castshadow=False,
    )
    spec.worldbody.add_geom(
        name="studio_floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        pos=[0, 0, 0],
        size=[8.0, 8.0, 0.1],
        rgba=[0.84, 0.86, 0.89, 1.0],
        condim=4,
        friction=[0.8, 0.02, 0.005],
    )
    return spec


def make_pbr_counter_spec(
    name: str,
    counter_tex: str = "oak_wood",
    table_z: float = 0.40,
    table_center: Tuple[float, float] = (0.04, 0.0),
    table_half_xy: Tuple[float, float] = (0.48, 0.62),
    hero_cam: Tuple[List[float], List[float]] = ([0.88, -0.78, 1.02], [0.02, 0.0, 0.46]),
    pip_cam: Tuple[List[float], List[float]] = ([0.42, -0.34, 0.72], [0.04, 0.0, 0.44]),
) -> mujoco.MjSpec:
    """Clean studio countertop with seamless woodgrain texture and calibrated hero/closeup cameras."""
    spec = mujoco.MjSpec()
    spec.modelname = name
    spec.compiler.degree = False
    spec.option.timestep = 0.002
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10.0
    spec.option.iterations = 100
    spec.option.ls_iterations = 50
    spec.visual.global_.offwidth = 960
    spec.visual.global_.offheight = 720
    spec.visual.headlight.ambient = [0.40, 0.40, 0.42]
    spec.visual.headlight.diffuse = [0.72, 0.72, 0.74]
    spec.visual.headlight.specular = [0.18, 0.18, 0.20]

    sky = spec.add_texture()
    sky.name = "sky_grad"
    sky.type = mujoco.mjtTexture.mjTEXTURE_SKYBOX
    sky.builtin = mujoco.mjtBuiltin.mjBUILTIN_GRADIENT
    sky.rgb1 = [0.92, 0.94, 0.96]
    sky.rgb2 = [0.74, 0.78, 0.84]
    sky.width = 512
    sky.height = 512

    spec.worldbody.add_light(
        pos=[0.9, -0.8, 2.0], dir=[-0.35, 0.32, -0.88],
        diffuse=[0.84, 0.82, 0.79], specular=[0.24, 0.24, 0.24],
    )
    spec.worldbody.add_light(
        pos=[-0.8, 0.9, 1.8], dir=[0.40, -0.40, -0.82],
        diffuse=[0.44, 0.47, 0.52], specular=[0.10, 0.10, 0.10],
    )
    spec.worldbody.add_geom(
        name="studio_floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[8.0, 8.0, 0.1],
        rgba=[0.84, 0.86, 0.89, 1.0],
        condim=3,
    )

    tex_path = COUNTER_PBR_TEXTURES.get(counter_tex, COUNTER_PBR_TEXTURES["oak_wood"])
    mat_name = "pbr_counter_mat"
    if tex_path.is_file():
        tex = spec.add_texture()
        tex.name = "pbr_counter_tex"
        tex.type = mujoco.mjtTexture.mjTEXTURE_2D
        tex.file = str(tex_path)
        mat = spec.add_material()
        mat.name = mat_name
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "pbr_counter_tex"
        mat.texrepeat = [1.0, 1.0]
        mat.reflectance = 0.04
        mat.shininess = 0.18
        mat.specular = 0.16
    else:
        mat_name = ""

    tb = spec.worldbody.add_body(name="workbench", pos=[table_center[0], table_center[1], 0.0])
    slab_h = table_z * 0.5
    kw: Dict[str, Any] = dict(material=mat_name) if mat_name else dict(rgba=[0.62, 0.52, 0.40, 1.0])
    tb.add_geom(
        name="workbench_top",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, slab_h],
        size=[table_half_xy[0], table_half_xy[1], slab_h],
        condim=4,
        friction=[1.4, 0.02, 0.005],
        **kw,
    )

    def _add_cam(cname: str, eye: List[float], target: List[float], fovy: float = 42.0) -> None:
        eye_v = np.asarray(eye, dtype=float)
        tgt_v = np.asarray(target, dtype=float)
        fwd = tgt_v - eye_v
        fwd = fwd / (np.linalg.norm(fwd) + 1e-12)
        up_ref = np.array([0.0, 0.0, 1.0]) if abs(fwd[2]) < 0.96 else np.array([0.0, 1.0, 0.0])
        right = np.cross(fwd, up_ref)
        right = right / (np.linalg.norm(right) + 1e-12)
        up = np.cross(right, fwd)
        spec.worldbody.add_camera(
            name=cname,
            pos=eye_v.tolist(),
            xyaxes=[float(right[0]), float(right[1]), float(right[2]), float(up[0]), float(up[1]), float(up[2])],
            fovy=fovy,
        )

    _add_cam("hero", hero_cam[0], hero_cam[1], fovy=42.0)
    _add_cam("closeup", pip_cam[0], pip_cam[1], fovy=38.0)
    return spec


def attach_dex_hand(
    spec: mujoco.MjSpec,
    hand_type: str = "shadow",
    side: str = "right",
    prefix: str = "R_",
    base_pos: Tuple[float, float, float] = (0.0, 0.0, 0.30),
    base_euler: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    movable_base: bool = True,
    base_xyz_range: Tuple[float, float, float] = (0.45, 0.45, 0.40),
    base_rot_range: float = 1.57,
    high_friction: bool = True,
    kp_base_pos: float = 4500.0,
    kp_base_rot: float = 1800.0,
) -> Dict[str, Any]:
    """Attach ShadowHand or SharpaWave with standardized fingertip sites and optional 6-DoF wrist servo."""
    assert hand_type in HAND_SPECS, f"Unknown hand_type: {hand_type}"
    info = HAND_SPECS[hand_type]
    xml_path = Path(info[f"xml_{side}"])
    sub = mujoco.MjSpec.from_file(str(xml_path))

    tip_map = info[f"tip_bodies_{side}"]
    palm_bname, palm_pos = info[f"palm_{side}"]
    added_tips: List[str] = []
    added_palm = False

    def _walk(body) -> None:
        nonlocal added_palm
        bn = body.name or ""
        for fcode, (target_bn, spos) in tip_map.items():
            if bn == target_bn:
                sname = f"tip_{fcode}"
                body.add_site(
                    name=sname,
                    pos=[float(v) for v in spos],
                    size=[0.004, 0.004, 0.004],
                    rgba=[1.0, 0.25, 0.2, 0.0],
                )
                added_tips.append(sname)
        if bn == palm_bname and not added_palm:
            body.add_site(
                name="palm_center",
                pos=[float(v) for v in palm_pos],
                size=[0.005, 0.005, 0.005],
                rgba=[0.2, 1.0, 0.2, 0.0],
            )
            added_palm = True
        if high_friction:
            for g in body.geoms:
                is_col = (int(g.contype) != 0) or (int(g.conaffinity) != 0) or (int(g.group) == 3)
                if is_col and int(g.group) not in (1, 2):
                    g.condim = 4
                    g.friction = [1.30, 0.035, 0.012]
                    g.solref = [0.008, 1.0]
                    g.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]
        for ch in body.bodies:
            _walk(ch)

    _walk(sub.worldbody)

    mount_name = f"{prefix}mount"
    mount = spec.worldbody.add_body(
        name=mount_name,
        pos=[float(v) for v in base_pos],
        mass=0.05,
        inertia=[1e-4, 1e-4, 1e-4],
    )
    base_act_names: List[str] = []
    if movable_base:
        rx, ry, rz = base_xyz_range
        for ax_n, ax_v, rng in [("bx", [1, 0, 0], rx), ("by", [0, 1, 0], ry), ("bz", [0, 0, 1], rz)]:
            jn = f"{prefix}{ax_n}"
            mount.add_joint(
                name=jn, type=mujoco.mjtJoint.mjJNT_SLIDE, axis=ax_v,
                range=[-float(rng), float(rng)], limited=mujoco.mjtLimited.mjLIMITED_TRUE,
                damping=75.0, armature=0.08,
            )
            an = f"{prefix}A_{ax_n}"
            act = spec.add_actuator(name=an, target=jn, trntype=mujoco.mjtTrn.mjTRN_JOINT)
            act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
            act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
            act.gainprm[0] = kp_base_pos
            act.biasprm[1] = -kp_base_pos
            act.biasprm[2] = -2.0 * math.sqrt(kp_base_pos) * 0.8
            act.ctrllimited = True
            act.ctrlrange = [-float(rng), float(rng)]
            base_act_names.append(an)
        for ax_n, ax_v in [("brx", [1, 0, 0]), ("bry", [0, 1, 0]), ("brz", [0, 0, 1])]:
            jn = f"{prefix}{ax_n}"
            mount.add_joint(
                name=jn, type=mujoco.mjtJoint.mjJNT_HINGE, axis=ax_v,
                range=[-float(base_rot_range), float(base_rot_range)],
                limited=mujoco.mjtLimited.mjLIMITED_TRUE,
                damping=12.0, armature=0.02,
            )
            an = f"{prefix}A_{ax_n}"
            act = spec.add_actuator(name=an, target=jn, trntype=mujoco.mjtTrn.mjTRN_JOINT)
            act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
            act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
            act.gainprm[0] = kp_base_rot
            act.biasprm[1] = -kp_base_rot
            act.biasprm[2] = -2.0 * math.sqrt(kp_base_rot) * 0.7
            act.ctrllimited = True
            act.ctrlrange = [-float(base_rot_range), float(base_rot_range)]
            base_act_names.append(an)

    attach_frame = mount.add_frame(
        name=f"{prefix}frame",
        pos=[0, 0, 0],
        quat=euler_xyz_to_quat(float(base_euler[0]), float(base_euler[1]), float(base_euler[2])),
    )
    spec.attach(sub, prefix=prefix, frame=attach_frame)
    return {
        "hand_type": hand_type,
        "side": side,
        "prefix": prefix,
        "mount_body": mount_name,
        "movable_base": bool(movable_base),
        "base_act_names": base_act_names,
        "tip_sites": [f"{prefix}{t}" for t in added_tips],
        "palm_site": f"{prefix}palm_center" if added_palm else None,
    }


def attach_panda_arm_mount(
    spec: mujoco.MjSpec,
    target_body_name: str = "R_right_hand_C_MC",
    q7_deg: float = -35.0,
    q6_deg: float = 125.0,
    arm_scale: float = 0.84,
    include_link4: bool = False,
    q5_deg: float = 0.0,
    q4_deg: float = -125.0,
) -> None:
    """Mount visual-only Franka Emika Panda arm links onto a Sharpa Wave wrist cuff (zero physics perturbation)."""
    panda_assets = ROBOTS_DIR / "franka_emika_panda/assets"
    if not panda_assets.is_dir():
        return

    mats = {
        "R_pa_white": ([0.96, 0.96, 0.97, 1.0], 0.35, 0.45),
        "R_pa_off_white": ([0.88, 0.89, 0.91, 1.0], 0.30, 0.38),
        "R_pa_black": ([0.16, 0.17, 0.19, 1.0], 0.28, 0.35),
        "R_pa_light_blue": ([0.04, 0.56, 0.82, 1.0], 0.45, 0.55),
        "R_pa_green": ([0.05, 0.72, 0.32, 1.0], 0.45, 0.55),
    }
    existing_mats = {mt.name for mt in spec.materials}
    for mn, (rgba, sp, sh) in mats.items():
        if mn not in existing_mats:
            spec.add_material(name=mn, rgba=rgba, specular=sp, shininess=sh)

    l7_parts = [(0, "R_pa_white"), (1, "R_pa_black"), (2, "R_pa_black"), (3, "R_pa_black"),
                (4, "R_pa_black"), (5, "R_pa_black"), (6, "R_pa_black"), (7, "R_pa_white")]
    l6_parts = [(0, "R_pa_off_white"), (1, "R_pa_white"), (2, "R_pa_black"), (3, "R_pa_white"),
                (4, "R_pa_white"), (5, "R_pa_white"), (6, "R_pa_white"), (7, "R_pa_light_blue"),
                (8, "R_pa_light_blue"), (9, "R_pa_black"), (10, "R_pa_black"), (11, "R_pa_white"),
                (12, "R_pa_green"), (13, "R_pa_white"), (14, "R_pa_black"), (15, "R_pa_black"), (16, "R_pa_white")]
    l5_parts = [(0, "R_pa_black"), (1, "R_pa_white"), (2, "R_pa_white")]
    l4_parts = [(0, "R_pa_white"), (1, "R_pa_white"), (2, "R_pa_black"), (3, "R_pa_white")]
    l3_parts = [(0, "R_pa_white"), (1, "R_pa_white"), (2, "R_pa_white"), (3, "R_pa_black")]

    s = float(arm_scale)
    existing_meshes = {ms.name for ms in spec.meshes}
    mesh_groups = [("link7", l7_parts), ("link6", l6_parts), ("link5", l5_parts)]
    if include_link4:
        mesh_groups.extend([("link4", l4_parts), ("link3", l3_parts)])
    for pref, parts in mesh_groups:
        for idx, _ in parts:
            mname = f"R_pa_{pref}_{idx}"
            if mname not in existing_meshes:
                spec.add_mesh(name=mname, file=str(panda_assets / f"{pref}_{idx}.obj"), scale=[s, s, s])
    if include_link4 and "R_pa_link2" not in existing_meshes:
        spec.add_mesh(name="R_pa_link2", file=str(panda_assets / "link2.obj"), scale=[s, s, s])

    tgt = next((b for b in spec.bodies if b.name == target_body_name), None)
    if tgt is None:
        return

    q7 = Rotation.from_euler("z", math.radians(q7_deg)).as_quat()
    b_l7 = tgt.add_body(
        name="R_pa_wrist_link7",
        pos=[0.0, 0.0, -0.103 * s],
        quat=[float(q7[3]), float(q7[0]), float(q7[1]), float(q7[2])],
    )
    for idx, mat in l7_parts:
        b_l7.add_geom(
            name=f"R_pa_l7_g{idx}", type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=f"R_pa_link7_{idx}", material=mat, contype=0, conaffinity=0, mass=0.0, group=1,
        )

    q_l6 = Rotation.from_euler("x", -math.pi * 0.5).as_quat()
    b_l6 = b_l7.add_body(
        name="R_pa_wrist_link6",
        pos=[-0.088 * s, 0.0, 0.0],
        quat=[float(q_l6[3]), float(q_l6[0]), float(q_l6[1]), float(q_l6[2])],
    )
    for idx, mat in l6_parts:
        b_l6.add_geom(
            name=f"R_pa_l6_g{idx}", type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=f"R_pa_link6_{idx}", material=mat, contype=0, conaffinity=0, mass=0.0, group=1,
        )

    R_l5 = Rotation.from_euler("z", math.radians(-q6_deg)) * Rotation.from_euler("x", -math.pi * 0.5)
    q_l5 = R_l5.as_quat()
    b_l5 = b_l6.add_body(
        name="R_pa_forearm_link5",
        pos=[0.0, 0.0, 0.0],
        quat=[float(q_l5[3]), float(q_l5[0]), float(q_l5[1]), float(q_l5[2])],
    )
    for idx, mat in l5_parts:
        b_l5.add_geom(
            name=f"R_pa_l5_g{idx}", type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=f"R_pa_link5_{idx}", material=mat, contype=0, conaffinity=0, mass=0.0, group=1,
        )

    if include_link4:
        R_l4 = Rotation.from_euler("z", math.radians(-q5_deg)) * Rotation.from_euler("x", math.pi * 0.5)
        q_l4 = R_l4.as_quat()
        p_l4 = Rotation.from_euler("z", math.radians(-q5_deg)).apply([0.0825 * s, 0.0, -0.384 * s])
        b_l4 = b_l5.add_body(
            name="R_pa_elbow_link4",
            pos=p_l4.tolist(),
            quat=[float(q_l4[3]), float(q_l4[0]), float(q_l4[1]), float(q_l4[2])],
        )
        for idx, mat in l4_parts:
            b_l4.add_geom(
                name=f"R_pa_l4_g{idx}", type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname=f"R_pa_link4_{idx}", material=mat, contype=0, conaffinity=0, mass=0.0, group=1,
            )

        R_l3 = Rotation.from_euler("z", math.radians(-q4_deg)) * Rotation.from_euler("x", -math.pi * 0.5)
        q_l3 = R_l3.as_quat()
        p_l3 = Rotation.from_euler("z", math.radians(-q4_deg)).apply([-0.0825 * s, 0.0, 0.0])
        b_l3 = b_l4.add_body(
            name="R_pa_upper_link3",
            pos=p_l3.tolist(),
            quat=[float(q_l3[3]), float(q_l3[0]), float(q_l3[1]), float(q_l3[2])],
        )
        for idx, mat in l3_parts:
            b_l3.add_geom(
                name=f"R_pa_l3_g{idx}", type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname=f"R_pa_link3_{idx}", material=mat, contype=0, conaffinity=0, mass=0.0, group=1,
            )

        q_l2 = Rotation.from_euler("x", -math.pi * 0.5).as_quat()
        b_l2 = b_l3.add_body(
            name="R_pa_shoulder_link2",
            pos=[0.0, 0.0, -0.316 * s],
            quat=[float(q_l2[3]), float(q_l2[0]), float(q_l2[1]), float(q_l2[2])],
        )
        b_l2.add_geom(
            name="R_pa_l2_g0", type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname="R_pa_link2", material="R_pa_white", contype=0, conaffinity=0, mass=0.0, group=1,
        )


def _fmt_nums(v: Any) -> str:
    return " ".join(format(float(x), ".17g") for x in np.asarray(v).reshape(-1))


def export_dex_robot_only_xml(
    model: mujoco.MjModel,
    robot_prefixes: Tuple[str, ...] = ("L_", "R_"),
    model_name: str = "dex_robot_only",
) -> Dict[str, Any]:
    """Export strictly robot bodies, joints, sites, tendons, and actuators (ZERO scene objects)."""
    bodies: List[int] = []
    for i in range(1, int(model.nbody)):
        bn = model.body(i).name or ""
        if bn.startswith(robot_prefixes):
            bodies.append(i)
    keep = set(bodies)

    root = ET.Element("mujoco", model=model_name)
    ET.SubElement(root, "compiler", angle="radian", autolimits="true")
    ET.SubElement(root, "option", gravity=_fmt_nums(model.opt.gravity), timestep=str(float(model.opt.timestep)))
    world = ET.SubElement(root, "worldbody")
    elems: Dict[int, ET.Element] = {0: world}
    joint_names: List[str] = []
    site_names: List[str] = []
    actuator_names: List[str] = []
    tendon_names: List[str] = []

    _gtype_map = {
        int(mujoco.mjtGeom.mjGEOM_SPHERE): ("sphere", 1),
        int(mujoco.mjtGeom.mjGEOM_CAPSULE): ("capsule", 2),
        int(mujoco.mjtGeom.mjGEOM_ELLIPSOID): ("ellipsoid", 3),
        int(mujoco.mjtGeom.mjGEOM_CYLINDER): ("cylinder", 2),
        int(mujoco.mjtGeom.mjGEOM_BOX): ("box", 3),
        int(mujoco.mjtGeom.mjGEOM_MESH): ("ellipsoid", 3),
    }

    for i in bodies:
        parent = int(model.body_parentid[i])
        if parent and parent not in keep:
            parent = 0
        bn = model.body(i).name or f"robot_body_{i}"
        body = ET.SubElement(
            elems[parent], "body", name=bn,
            pos=_fmt_nums(model.body_pos[i]), quat=_fmt_nums(model.body_quat[i]),
        )
        elems[i] = body
        if float(model.body_mass[i]) > 0.0 and bool(np.all(np.asarray(model.body_inertia[i]) > 0.0)):
            ET.SubElement(
                body, "inertial",
                mass=str(float(model.body_mass[i])),
                pos=_fmt_nums(model.body_ipos[i]),
                quat=_fmt_nums(model.body_iquat[i]),
                diaginertia=_fmt_nums(model.body_inertia[i]),
            )
        for j in range(int(model.njnt)):
            if int(model.jnt_bodyid[j]) != i:
                continue
            kind = {0: "free", 1: "ball", 2: "slide", 3: "hinge"}.get(int(model.jnt_type[j]))
            if kind not in {"slide", "hinge"}:
                continue
            jn = model.joint(j).name or f"robot_joint_{j}"
            joint_names.append(jn)
            qadr = int(model.jnt_qposadr[j])
            dadr = int(model.jnt_dofadr[j])
            ET.SubElement(
                body, "joint", name=jn, type=kind,
                pos=_fmt_nums(model.jnt_pos[j]), axis=_fmt_nums(model.jnt_axis[j]),
                limited="true" if bool(model.jnt_limited[j]) else "false",
                range=_fmt_nums(model.jnt_range[j]),
                ref=str(float(model.qpos0[qadr])),
                armature=str(float(model.dof_armature[dadr])),
                damping=str(float(model.dof_damping[dadr])),
                frictionloss=str(float(model.dof_frictionloss[dadr])),
            )
        for s in range(int(model.nsite)):
            if int(model.site_bodyid[s]) == i:
                sn = model.site(s).name or f"robot_site_{s}"
                site_names.append(sn)
                ET.SubElement(
                    body, "site", name=sn,
                    pos=_fmt_nums(model.site_pos[s]), quat=_fmt_nums(model.site_quat[s]),
                    size="0.002",
                )
        for g in range(int(model.ngeom)):
            if int(model.geom_bodyid[g]) != i:
                continue
            if int(model.geom_contype[g]) == 0 and int(model.geom_conaffinity[g]) == 0:
                continue
            gt = int(model.geom_type[g])
            if gt not in _gtype_map:
                continue
            gkind, nsz = _gtype_map[gt]
            gsz = np.maximum(np.asarray(model.geom_size[g][:nsz], dtype=float), 1e-4)
            gn = model.geom(g).name or f"{bn}_col_{g}"
            ET.SubElement(
                body, "geom", name=gn, type=gkind,
                pos=_fmt_nums(model.geom_pos[g]), quat=_fmt_nums(model.geom_quat[g]),
                size=_fmt_nums(gsz), mass="0", contype="1", conaffinity="0",
                condim=str(int(model.geom_condim[g])),
                friction=_fmt_nums(model.geom_friction[g]),
                solref=_fmt_nums(model.geom_solref[g]),
            )

    joint_set = set(joint_names)
    site_set = set(site_names)

    if int(model.nexclude) > 0:
        contact_el = ET.SubElement(root, "contact")
        for ex in range(int(model.nexclude)):
            sig = int(model.exclude_signature[ex])
            b1, b2 = sig >> 16, sig & 0xFFFF
            if b1 in keep and b2 in keep:
                ET.SubElement(contact_el, "exclude", body1=model.body(b1).name, body2=model.body(b2).name)

    if int(model.ntendon) > 0:
        tendon_el = ET.SubElement(root, "tendon")
        for t in range(int(model.ntendon)):
            tname = model.tendon(t).name or f"robot_tendon_{t}"
            adr = int(model.tendon_adr[t])
            num = int(model.tendon_num[t])
            types = [int(model.wrap_type[adr + k]) for k in range(num)]
            objs = [int(model.wrap_objid[adr + k]) for k in range(num)]
            prms = [float(model.wrap_prm[adr + k]) for k in range(num)]
            if all(wt == int(mujoco.mjtWrap.mjWRAP_JOINT) for wt in types):
                jns = [model.joint(oid).name for oid in objs]
                if all(jn in joint_set for jn in jns):
                    ft = ET.SubElement(tendon_el, "fixed", name=tname)
                    for jn, coef in zip(jns, prms):
                        ET.SubElement(ft, "joint", joint=jn, coef=str(coef))
                    tendon_names.append(tname)
            elif all(wt == int(mujoco.mjtWrap.mjWRAP_SITE) for wt in types):
                sns = [model.site(oid).name for oid in objs]
                if all(sn in site_set for sn in sns):
                    st = ET.SubElement(tendon_el, "spatial", name=tname)
                    for sn in sns:
                        ET.SubElement(st, "site", site=sn)
                    tendon_names.append(tname)

    tendon_set = set(tendon_names)
    _bias_map = {int(mujoco.mjtBias.mjBIAS_NONE): "none", int(mujoco.mjtBias.mjBIAS_AFFINE): "affine"}
    _gain_map = {int(mujoco.mjtGain.mjGAIN_FIXED): "fixed", int(mujoco.mjtGain.mjGAIN_AFFINE): "affine"}
    act_el = ET.SubElement(root, "actuator")
    for a in range(int(model.nu)):
        trntype = int(model.actuator_trntype[a])
        trnid = int(model.actuator_trnid[a, 0])
        aname = model.actuator(a).name or f"robot_act_{a}"
        attrs = dict(
            name=aname,
            gaintype=_gain_map.get(int(model.actuator_gaintype[a]), "fixed"),
            biastype=_bias_map.get(int(model.actuator_biastype[a]), "none"),
            gear=_fmt_nums(model.actuator_gear[a]),
            gainprm=_fmt_nums(model.actuator_gainprm[a]),
            biasprm=_fmt_nums(model.actuator_biasprm[a]),
            ctrllimited="true" if bool(model.actuator_ctrllimited[a]) else "false",
            ctrlrange=_fmt_nums(model.actuator_ctrlrange[a]),
            forcelimited="true" if bool(model.actuator_forcelimited[a]) else "false",
            forcerange=_fmt_nums(model.actuator_forcerange[a]),
        )
        if trntype == int(mujoco.mjtTrn.mjTRN_JOINT) and trnid >= 0:
            jn = model.joint(trnid).name
            if jn in joint_set:
                attrs["joint"] = jn
                ET.SubElement(act_el, "general", **attrs)
                actuator_names.append(aname)
        elif trntype == int(mujoco.mjtTrn.mjTRN_TENDON) and trnid >= 0:
            tn = model.tendon(trnid).name
            if tn in tendon_set:
                attrs["tendon"] = tn
                ET.SubElement(act_el, "general", **attrs)
                actuator_names.append(aname)

    xml_str = ET.tostring(root, encoding="unicode")
    mirror = mujoco.MjModel.from_xml_string(xml_str)
    return {
        "xml": xml_str,
        "nq": int(mirror.nq),
        "nu": int(mirror.nu),
        "joints": joint_names,
        "actuators": actuator_names,
        "tendons": tendon_names,
        "bodies": [model.body(i).name for i in bodies],
        "sites": site_names,
    }
