"""Self-contained SharpaWave flagship tasks (2 tasks: single-hand bottle unscrew, palm-up Baoding walnuts)."""
from __future__ import annotations

import math
from typing import Any, Dict, Tuple

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .base import (
    DexTask,
    act_idx,
    add_cam,
    finger_contact_forces_on_obj,
    hand_parts_forces_on_obj,
    set_realistic_hand_friction,
    spos,
)
from .hand_fleet import OBJECTS_DIR, attach_dex_hand, attach_panda_arm_mount, make_pbr_counter_spec


# ---------------------------------------------------------------------------
# Task 4: Single-Hand Mineral-Water Bottle Unscrew & Cap Drop (Sharpa Wave, 28 DoF)
# ---------------------------------------------------------------------------
class SingleHandBottleUnscrewTask(DexTask):
    task_id = "single_hand_bottle_unscrew"
    title = "Single-Hand Bottle Cap Unscrewing"
    hand_family = "sharpa_wave"
    robot_id = "sharpa_wave_right_6dof"
    robot_prefixes = ("R_",)
    camera_names = ("hero", "closeup", "top")
    primary_camera = "hero"
    max_steps = 1050
    substeps = 10
    bottle_scale = 0.195
    CAP_LOCAL_Z_NORM = 0.416
    DETACH_RAD = math.radians(1120.0)
    THREAD_RISE_M = 0.0110

    def build_spec(self) -> mujoco.MjSpec:
        tz = 0.40
        s = float(self.bottle_scale)
        spec = make_pbr_counter_spec(
            self.task_id, counter_tex="oak_wood", table_z=tz,
            table_center=(0.0, 0.0), table_half_xy=(0.45, 0.40),
            hero_cam=([-0.27, -0.29, tz + 0.28], [-0.01, -0.01, tz + 0.11]),
            pip_cam=([-0.14, -0.15, tz + 0.25], [0.00, 0.00, tz + 0.18]),
        )
        add_cam(spec, "top", [-0.02, -0.02, tz + 0.48], [0.00, 0.00, tz + 0.14], fovy=38.0)

        R0 = Rotation.from_euler("xyz", [math.pi * 0.5, 0.0, -math.pi * 0.5])
        eul = tuple((Rotation.from_euler("y", 0.28) * R0).as_euler("xyz"))
        attach_dex_hand(
            spec, "sharpa_wave", side="right", prefix="R_",
            base_pos=(0.20, 0.14, tz + 0.125), base_euler=eul,
            movable_base=True, base_xyz_range=(0.45, 0.45, 0.36), base_rot_range=1.57,
            high_friction=False, kp_base_pos=4200.0, kp_base_rot=1600.0,
        )
        set_realistic_hand_friction(spec, "R_", mu=1.70)

        dp_mesh_map = {
            "R_right_thumb_DP": ("R_DP_Visual_HB1_TH", "R_elastomer_HB1_TH"),
            "R_right_index_DP": ("R_DP_visual_HB1_4F", "R_elastomer_HB1_4F"),
            "R_right_middle_DP": ("R_DP_visual_HB1_4F", "R_elastomer_HB1_4F"),
            "R_right_ring_DP": ("R_DP_visual_HB1_4F", "R_elastomer_HB1_4F"),
            "R_right_pinky_DP": ("R_DP_visual_HB1_4F", "R_elastomer_HB1_4F"),
        }
        for b in spec.bodies:
            if b.name in dp_mesh_map:
                for g in b.geoms:
                    if "fingertip_collision" in g.name:
                        g.contype = 0
                        g.conaffinity = 0
                shell_m, pad_m = dp_mesh_map[b.name]
                for tag, mname, fric in (("pad", pad_m, [1.85, 0.05, 0.008]), ("shell", shell_m, [1.55, 0.04, 0.006])):
                    cg = b.add_geom(
                        name=f"{b.name}_{tag}_meshcoll", type=mujoco.mjtGeom.mjGEOM_MESH,
                        meshname=mname, rgba=[0.0, 0.0, 0.0, 0.0], mass=0.0,
                        contype=1, conaffinity=1, condim=4, friction=fric, group=3,
                    )
                    cg.solref = [0.005, 1.0]
                    cg.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]
                if b.name == "R_right_thumb_DP":
                    b.add_site(name="R_th_pad_site", pos=[0.018, 0.0005, 0.0], size=[0.002])
                elif b.name == "R_right_index_DP":
                    b.add_site(name="R_ff_pad_site", pos=[0.016, 0.0000, 0.0], size=[0.002])
            elif b.name == "R_right_index_MP":
                for g in b.geoms:
                    if g.name == "R_right_index_MP_fit":
                        g.size = [0.0082, 0.0130, 0.0]
            elif b.name == "R_right_thumb_PP":
                for g in b.geoms:
                    if g.name == "R_right_thumb_PP_fit":
                        g.size = [0.0094, 0.0120, 0.0]

        for g in spec.geoms:
            if g.name.startswith("R_") and g.contype != 0:
                g.solref = [0.005, 1.0]
                g.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]

        attach_panda_arm_mount(spec, "R_right_hand_C_MC", q7_deg=-35.0, q6_deg=142.0, arm_scale=0.84, include_link4=True)

        root = OBJECTS_DIR / "bottled_water_8_shortneck"
        tex = spec.add_texture(name="bw8_tex", type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(root / "visual/image0.png"))
        mat = spec.add_material(name="bw8_mat", specular=0.45, shininess=0.36)
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB.value] = tex.name
        for vi in range(4):
            spec.add_mesh(name=f"bw8_vis_{vi}", file=str(root / f"visual/model_normalized_{vi}.obj"), scale=[s, s, s])
        threads_obj = root / "visual/neck_threads.obj"
        if threads_obj.is_file():
            spec.add_mesh(name="bw8_neck_threads", file=str(threads_obj), scale=[1.0, 1.0, 1.0])
            spec.add_material(name="bw8_thread_mat", rgba=[0.56, 0.66, 0.71, 1.0], specular=0.70, shininess=0.58)
        body_coll_ids = [ci for ci in range(32) if ci not in (7, 11, 29)]
        for ci in body_coll_ids:
            spec.add_mesh(name=f"bw8_coll_{ci}", file=str(root / f"collision/model_normalized_collision_{ci}.obj"), scale=[s, s, s])

        body_z0 = tz + 0.500 * s + 0.0004
        b_body = spec.worldbody.add_body(name="bottle_body", pos=[0.0, 0.0, body_z0], euler=[0.0, 0.0, -0.6])
        b_body.add_freejoint(name="bottle_freej")
        for vi in (0, 1, 2):
            b_body.add_geom(
                name=f"bottle_body_vis_{vi}", type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname=f"bw8_vis_{vi}", material="bw8_mat", contype=0, conaffinity=0, mass=0.0, group=1,
            )
        if threads_obj.is_file():
            b_body.add_geom(
                name="bottle_neck_threads_vis", type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname="bw8_neck_threads", material="bw8_thread_mat", contype=0, conaffinity=0, mass=0.0, group=1,
            )
        part_mass = 0.85 / len(body_coll_ids)
        for ci in body_coll_ids:
            gb = b_body.add_geom(
                name=f"bottle_body_coll_{ci}", type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname=f"bw8_coll_{ci}", rgba=[0.0, 0.0, 0.0, 0.0],
                mass=part_mass, condim=6, friction=[1.50, 0.10, 0.08], group=3,
            )
            gb.solref = [0.005, 1.0]
            gb.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]

        cap_z_off = self.CAP_LOCAL_Z_NORM * s
        b_cap = spec.worldbody.add_body(name="bottle_cap", pos=[0.0, 0.0, body_z0 + cap_z_off], euler=[0.0, 0.0, -0.6])
        b_cap.add_freejoint(name="cap_freej")
        b_cap.add_geom(
            name="bottle_cap_vis", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="bw8_vis_3",
            pos=[0.0, 0.0, -cap_z_off], material="bw8_mat", contype=0, conaffinity=0, mass=0.0, group=1,
        )
        gc = b_cap.add_geom(
            name="bottle_cap_coll", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="bw8_vis_3",
            pos=[0.0, 0.0, -cap_z_off], rgba=[0.0, 0.0, 0.0, 0.0],
            mass=0.035, condim=4, friction=[1.95, 0.04, 0.008], group=3,
        )
        gc.solref = [0.005, 1.0]
        gc.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]
        for eq_nm, dz_a in (("eq_thread_bot", -0.025), ("eq_thread_top", +0.025)):
            eq = spec.add_equality(
                name=eq_nm, type=mujoco.mjtEq.mjEQ_CONNECT, objtype=mujoco.mjtObj.mjOBJ_BODY,
                name1="bottle_body", name2="bottle_cap",
                data=[0.0, 0.0, cap_z_off + dz_a, 0.0, 0.0, dz_a, 0.0, 0.0, 0.0, 0.0, 0.0],
            )
            eq.solref = [0.004, 1.0]
            eq.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]
        for g in spec.geoms:
            if g.contype != 0:
                g.solref = [0.005, 1.0]
                g.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]
        return spec

    def init_sim(self, model: mujoco.MjModel, data: mujoco.MjData) -> Dict[str, Any]:
        mujoco.mj_resetData(model, data)
        for ai in range(model.nu):
            an = model.actuator(ai).name
            if not an.startswith("R_A_") and model.actuator_biastype[ai] == mujoco.mjtBias.mjBIAS_AFFINE:
                if "index" in an:
                    model.actuator_gainprm[ai, 0] = 10.5
                    model.actuator_biasprm[ai, 1] = -10.5
                    model.actuator_biasprm[ai, 2] = -0.36
                    model.actuator_forcerange[ai] = [-4.6, 4.6]
                elif "thumb" in an:
                    model.actuator_gainprm[ai, 0] = 8.0
                    model.actuator_biasprm[ai, 1] = -8.0
                    model.actuator_biasprm[ai, 2] = -0.35
                    model.actuator_forcerange[ai] = [-4.6, 4.6]
                else:
                    model.actuator_gainprm[ai, 0] = 7.5
                    model.actuator_biasprm[ai, 1] = -7.5
                    model.actuator_biasprm[ai, 2] = -0.35
                    model.actuator_forcerange[ai] = [-5.0, 5.0]
        body_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "bottle_body")
        cap_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "bottle_cap")
        cap_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "cap_freej")
        if cap_jid >= 0:
            da = int(model.jnt_dofadr[cap_jid])
            model.dof_damping[da : da + 3] = 0.001
            model.dof_damping[da + 3 : da + 6] = 0.0001
        eq_bot = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, "eq_thread_bot")
        eq_top = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, "eq_thread_top")
        cap_z_off = float(self.CAP_LOCAL_Z_NORM * self.bottle_scale)
        model.eq_data[eq_bot, 2] = cap_z_off - 0.025
        model.eq_data[eq_top, 2] = cap_z_off + 0.025
        data.eq_active[eq_bot] = 1
        data.eq_active[eq_top] = 1
        self._thread_state = {
            "body_bid": body_bid, "cap_bid": cap_bid, "eq_bot": eq_bot, "eq_top": eq_top,
            "cap_z_off": cap_z_off, "prev_rel_yaw": None, "unscrew_rad": 0.0, "detached": False,
        }
        data.ctrl[:] = 0.0
        for _ in range(30):
            self._apply_thread_coupling(model, data)
            mujoco.mj_step(model, data)
        self._apply_thread_coupling(model, data)
        return {
            "body_bid": body_bid, "cap_bid": cap_bid, "body_bids": {body_bid}, "cap_bids": {cap_bid},
            "table_z": 0.40, "max_spin_rad": 0.0, "prev_spin_rad": 0.0, "pinched_spin_rad": 0.0,
            "opposing_cap_pinch_steps": 0, "min_cap_opp_dot": 1.0, "stabilized_twist_steps": 0,
            "max_pen_mm": 0.0, "peak_body_forces": {}, "peak_cap_forces": {},
        }

    def _apply_thread_coupling(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        ts = getattr(self, "_thread_state", None)
        if ts is None:
            return
        body_bid, cap_bid = int(ts["body_bid"]), int(ts["cap_bid"])
        eq_bot, eq_top = int(ts["eq_bot"]), int(ts["eq_top"])
        if ts["detached"]:
            data.eq_active[eq_bot] = 0
            data.eq_active[eq_top] = 0
            data.xfrc_applied[cap_bid] = 0.0
            data.xfrc_applied[body_bid] = 0.0
            return
        R_b = data.xmat[body_bid].reshape(3, 3)
        R_c = data.xmat[cap_bid].reshape(3, 3)
        R_rel = R_b.T @ R_c
        rel_yaw = math.atan2(float(R_rel[1, 0]), float(R_rel[0, 0]))
        if ts["prev_rel_yaw"] is None:
            ts["prev_rel_yaw"] = rel_yaw
        else:
            dyaw = (rel_yaw - float(ts["prev_rel_yaw"]) + math.pi) % (2.0 * math.pi) - math.pi
            ts["unscrew_rad"] = float(ts["unscrew_rad"]) + dyaw
            ts["prev_rel_yaw"] = rel_yaw
        if float(ts["unscrew_rad"]) >= self.DETACH_RAD:
            ts["detached"] = True
            data.eq_active[eq_bot] = 0
            data.eq_active[eq_top] = 0
            data.xfrc_applied[cap_bid] = 0.0
            data.xfrc_applied[body_bid] = 0.0
            return
        sp = max(0.0, float(ts["unscrew_rad"]))
        rise = self.THREAD_RISE_M * min(1.0, sp / self.DETACH_RAD)
        cap_z_off = float(ts["cap_z_off"])
        model.eq_data[eq_bot, 2] = cap_z_off - 0.025 + rise
        model.eq_data[eq_top, 2] = cap_z_off + 0.025 + rise
        data.eq_active[eq_bot] = 1
        data.eq_active[eq_top] = 1

        z_b = R_b[:, 2]
        w_rel = data.cvel[cap_bid, 0:3] - data.cvel[body_bid, 0:3]
        wz_rel = float(np.dot(w_rel, z_b))
        dt = float(model.opt.timestep)
        Iz = max(float(model.body_inertia[cap_bid, 2]), 1e-6)
        raw_fric = 0.011 * wz_rel + 0.012 * math.tanh(wz_rel / 0.25)
        max_passive = 0.45 * Iz * abs(wz_rel) / max(dt, 1e-6)
        tau_fric_z = -math.copysign(min(abs(raw_fric), max_passive), wz_rel) if abs(wz_rel) > 1e-9 else 0.0
        tau_stop_z = min(0.05, -0.04 * float(ts["unscrew_rad"])) if float(ts["unscrew_rad"]) < 0.0 else 0.0
        tau_c = (tau_fric_z + tau_stop_z) * z_b
        data.xfrc_applied[cap_bid, 0:3] = 0.0
        data.xfrc_applied[cap_bid, 3:6] = tau_c
        data.xfrc_applied[body_bid, 0:3] = 0.0
        data.xfrc_applied[body_bid, 3:6] = -tau_c

    @staticmethod
    def _cap_pad_opposition(model: mujoco.MjModel, data: mujoco.MjData, cap_bids: set) -> Tuple[bool, float, float, float]:
        f_th, f_ff, buf = np.zeros(3), np.zeros(3), np.zeros(6)
        for ci in range(int(data.ncon)):
            c = data.contact[ci]
            b1, b2 = int(model.geom_bodyid[int(c.geom1)]), int(model.geom_bodyid[int(c.geom2)])
            if b1 in cap_bids and b2 not in cap_bids:
                hb, sign = b2, -1.0
            elif b2 in cap_bids and b1 not in cap_bids:
                hb, sign = b1, 1.0
            else:
                continue
            bn = model.body(hb).name or ""
            if not bn.startswith("R_"):
                continue
            is_th_pad = ("thumb_DP" in bn) or ("thumb_PP" in bn)
            is_ff_pad = ("index_DP" in bn) or ("index_MP" in bn)
            if not (is_th_pad or is_ff_pad):
                continue
            mujoco.mj_contactForce(model, data, ci, buf)
            fw = sign * (c.frame.reshape(3, 3).T @ buf[:3])
            if is_th_pad:
                f_th += fw
            else:
                f_ff += fw
        nth, nff = float(np.linalg.norm(f_th)), float(np.linalg.norm(f_ff))
        dot = float(np.dot(f_th, f_ff) / (nth * nff)) if (nth > 1e-6 and nff > 1e-6) else 1.0
        return (nth >= 0.8 and nff >= 0.8 and dot <= -0.35), nth, nff, dot

    def update_tracker(self, model: mujoco.MjModel, data: mujoco.MjData, tracker: Dict[str, Any]) -> None:
        ts = getattr(self, "_thread_state", None)
        sp = float(ts["unscrew_rad"]) if ts is not None else 0.0
        tracker["max_spin_rad"] = max(tracker["max_spin_rad"], sp)
        fb = hand_parts_forces_on_obj(model, data, "R_", tracker["body_bids"])
        fc = hand_parts_forces_on_obj(model, data, "R_", tracker["cap_bids"])
        for k, v in fb.items():
            tracker["peak_body_forces"][k] = round(max(tracker["peak_body_forces"].get(k, 0.0), v), 2)
        for k, v in fc.items():
            tracker["peak_cap_forces"][k] = round(max(tracker["peak_cap_forces"].get(k, 0.0), v), 2)
        ok_opp, _, _, dot = self._cap_pad_opposition(model, data, tracker["cap_bids"])
        if ok_opp:
            tracker["opposing_cap_pinch_steps"] += 1
            tracker["min_cap_opp_dot"] = min(tracker["min_cap_opp_dot"], dot)
            if sp > tracker["prev_spin_rad"]:
                tracker["pinched_spin_rad"] += (sp - tracker["prev_spin_rad"])
        tracker["prev_spin_rad"] = sp
        if sum(1 for k in ("MF", "RF", "LF", "PALM") if fb.get(k, 0.0) >= 0.8) >= 2 and ok_opp:
            tracker["stabilized_twist_steps"] += 1
        obj_bids = tracker["body_bids"] | tracker["cap_bids"]
        for ci in range(int(data.ncon)):
            c = data.contact[ci]
            if c.dist >= 0.0:
                continue
            b1, b2 = int(model.geom_bodyid[int(c.geom1)]), int(model.geom_bodyid[int(c.geom2)])
            if (b1 in obj_bids) != (b2 in obj_bids):
                hb = b2 if b1 in obj_bids else b1
                if (model.body(hb).name or "").startswith("R_"):
                    tracker["max_pen_mm"] = max(tracker["max_pen_mm"], -float(c.dist) * 1000.0)

    def check_success(self, model: mujoco.MjModel, data: mujoco.MjData, tracker: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
        ts = getattr(self, "_thread_state", None)
        detached = bool(ts["detached"]) if ts is not None else False
        spin_deg = math.degrees(tracker["max_spin_rad"])
        pinched_spin_deg = math.degrees(tracker["pinched_spin_rad"])
        p_b = data.xpos[tracker["body_bid"]].copy()
        p_c = data.xpos[tracker["cap_bid"]].copy()
        tz = float(tracker.get("table_z", 0.40))
        cap_z_above_table_mm = (float(p_c[2]) - tz) * 1000.0
        cap_xy_sep_mm = float(np.linalg.norm(p_c[:2] - p_b[:2])) * 1000.0
        cap_speed = float(np.linalg.norm(data.cvel[tracker["cap_bid"], 3:6]))
        cap_on_table = detached and (cap_z_above_table_mm <= 26.0) and (cap_xy_sep_mm >= 48.0) and (cap_speed <= 0.15)
        upright = float(data.xmat[tracker["body_bid"]].reshape(3, 3)[2, 2])
        p_cap = tracker["peak_cap_forces"]
        no_clip = tracker["max_pen_mm"] <= 4.0
        ok = (
            spin_deg >= 1000.0
            and detached
            and cap_on_table
            and upright >= 0.94
            and tracker["opposing_cap_pinch_steps"] >= 80
            and tracker["min_cap_opp_dot"] <= -0.55
            and pinched_spin_deg >= 200.0
            and tracker["stabilized_twist_steps"] >= 60
            and p_cap.get("TH", 0.0) >= 1.5
            and p_cap.get("FF", 0.0) >= 1.5
            and no_clip
        )
        return bool(ok), dict(
            cap_spin_deg=round(spin_deg, 1),
            pinched_spin_deg=round(pinched_spin_deg, 1),
            opposing_cap_pinch_steps=tracker["opposing_cap_pinch_steps"],
            stabilized_twist_steps=tracker["stabilized_twist_steps"],
            min_cap_opp_dot=round(tracker["min_cap_opp_dot"], 3),
            cap_detached=detached,
            cap_on_table=cap_on_table,
            bottle_upright=round(upright, 3),
            max_pen_mm=round(tracker["max_pen_mm"], 2),
        )


# ---------------------------------------------------------------------------
# Task 5: In-Hand Baoding Walnuts (Fixed Palm-Up Sharpa Wave, 22 DoF)
# ---------------------------------------------------------------------------
class InHandBaodingWalnutsTask(DexTask):
    task_id = "inhand_baoding_walnuts"
    title = "In-Hand Baoding Walnuts"
    hand_family = "sharpa_wave"
    robot_id = "sharpa_wave_right_fixed"
    robot_prefixes = ("R_",)
    camera_names = ("hero", "closeup", "top")
    primary_camera = "hero"
    max_steps = 1200
    substeps = 10

    def build_spec(self) -> mujoco.MjSpec:
        tz = 0.40
        spec = make_pbr_counter_spec(
            self.task_id, counter_tex="oak_wood", table_z=tz,
            table_center=(0.0, 0.0), table_half_xy=(0.45, 0.40),
            hero_cam=([0.24, -0.22, tz + 0.44], [-0.03, 0.00, tz + 0.14]),
            pip_cam=([-0.08, 0.01, tz + 0.40], [-0.08, 0.00, tz + 0.14]),
        )
        add_cam(spec, "top", [-0.08, 0.01, tz + 0.44], [-0.08, 0.00, tz + 0.14], fovy=36.0)

        attach_dex_hand(
            spec, "sharpa_wave", side="right", prefix="R_",
            base_pos=(0.02, 0.0, tz + 0.12),
            base_euler=(-0.14, -math.pi * 0.5 - 0.08, 0.0),
            movable_base=False, high_friction=False,
        )
        set_realistic_hand_friction(spec, "R_", mu=0.72)
        attach_panda_arm_mount(
            spec, "R_right_hand_C_MC", q7_deg=158.0, q6_deg=160.0, q5_deg=0.0, q4_deg=-120.0,
            arm_scale=0.72, include_link4=True,
        )

        tmp = spec.compile()
        td = mujoco.MjData(tmp)
        mujoco.mj_forward(tmp, td)
        palm_p = spos(tmp, td, "R_palm_center")

        S = 1.43
        spec.add_mesh(name="walnut_a_mesh", file=str(OBJECTS_DIR / "wenwan_walnut_a.stl"), scale=[S, S, S])
        spec.add_mesh(name="walnut_b_mesh", file=str(OBJECTS_DIR / "wenwan_walnut_b.stl"), scale=[S, S, S])

        wa = spec.worldbody.add_body(
            name="walnut_a", pos=[float(palm_p[0]) - 0.032, float(palm_p[1]) - 0.023, float(palm_p[2]) + 0.037]
        )
        wa.add_freejoint(name="walnut_a_freej")
        ga = wa.add_geom(
            name="walnut_a_geom", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="walnut_a_mesh",
            rgba=[0.50, 0.21, 0.08, 1.0], mass=0.042, condim=3, friction=[0.42, 0.004, 0.0001],
        )
        ga.solref = [0.006, 1.0]

        wb = spec.worldbody.add_body(
            name="walnut_b", pos=[float(palm_p[0]) - 0.042, float(palm_p[1]) + 0.023, float(palm_p[2]) + 0.037]
        )
        wb.add_freejoint(name="walnut_b_freej")
        gb = wb.add_geom(
            name="walnut_b_geom", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="walnut_b_mesh",
            rgba=[0.85, 0.56, 0.19, 1.0], mass=0.042, condim=3, friction=[0.42, 0.004, 0.0001],
        )
        gb.solref = [0.006, 1.0]
        return spec

    def init_sim(self, model: mujoco.MjModel, data: mujoco.MjData) -> Dict[str, Any]:
        mujoco.mj_resetData(model, data)
        self.tune_hand_servos(model)
        c0 = np.zeros(model.nu, dtype=float)
        for fn in ("index", "middle", "ring", "pinky"):
            c0[act_idx(model, f"R_right_{fn}_MCP_FE")] = 0.60
            c0[act_idx(model, f"R_right_{fn}_PIP")] = 0.54
            c0[act_idx(model, f"R_right_{fn}_DIP")] = 0.34
        c0[act_idx(model, "R_right_pinky_CMC")] = 0.26
        c0[act_idx(model, "R_right_thumb_CMC_FE")] = 0.56
        c0[act_idx(model, "R_right_thumb_CMC_AA")] = 0.30
        c0[act_idx(model, "R_right_thumb_MCP_FE")] = 0.36
        c0[act_idx(model, "R_right_thumb_IP")] = 0.32
        data.ctrl[:] = c0
        for _ in range(85):
            mujoco.mj_step(model, data)
        ba = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "walnut_a")
        bb = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "walnut_b")
        palm_p = spos(model, data, "R_palm_center")
        v0 = data.xpos[bb][:2] - data.xpos[ba][:2]
        ang0 = math.atan2(float(v0[1]), float(v0[0]))
        return {
            "ba": ba, "bb": bb, "palm_z0": float(palm_p[2]), "prev_ang": ang0,
            "cum_orbit_rad": 0.0, "total_abs_rad": 0.0, "peak_pos_rad": 0.0, "max_rev_pos_rad": 0.0,
            "peak_neg_rad": 0.0, "max_rev_neg_rad": 0.0, "max_orbit_deg": 0.0,
            "dropped": False, "total_steps": 0, "planar_steps": 0, "active_fingers": set(),
            "prev_ctrl": data.ctrl.copy(), "max_step_ctrl_delta": 0.0, "obj_bids": {ba, bb},
        }

    def update_tracker(self, model: mujoco.MjModel, data: mujoco.MjData, tracker: Dict[str, Any]) -> None:
        pa, pb = data.xpos[tracker["ba"]], data.xpos[tracker["bb"]]
        tracker["total_steps"] += 1
        if min(float(pa[2]), float(pb[2])) < tracker["palm_z0"] - 0.032:
            tracker["dropped"] = True
        v = pb[:2] - pa[:2]
        if float(np.linalg.norm(v)) >= 0.028 and abs(float(pa[2]) - float(pb[2])) <= 0.024:
            tracker["planar_steps"] += 1
            ang = math.atan2(float(v[1]), float(v[0]))
            d_ang = math.atan2(math.sin(ang - tracker["prev_ang"]), math.cos(ang - tracker["prev_ang"]))
            tracker["cum_orbit_rad"] += d_ang
            tracker["total_abs_rad"] += abs(d_ang)
            tracker["prev_ang"] = ang
            tracker["peak_pos_rad"] = max(tracker["peak_pos_rad"], tracker["cum_orbit_rad"])
            tracker["max_rev_pos_rad"] = max(tracker["max_rev_pos_rad"], tracker["peak_pos_rad"] - tracker["cum_orbit_rad"])
            tracker["peak_neg_rad"] = max(tracker["peak_neg_rad"], -tracker["cum_orbit_rad"])
            tracker["max_rev_neg_rad"] = max(tracker["max_rev_neg_rad"], tracker["peak_neg_rad"] - (-tracker["cum_orbit_rad"]))
            tracker["max_orbit_deg"] = max(tracker["max_orbit_deg"], abs(math.degrees(tracker["cum_orbit_rad"])))
        for k, v_f in finger_contact_forces_on_obj(model, data, "R_", tracker["obj_bids"]).items():
            if v_f >= 0.12:
                tracker["active_fingers"].add(k)
        tracker["max_step_ctrl_delta"] = max(tracker["max_step_ctrl_delta"], float(np.max(np.abs(data.ctrl - tracker["prev_ctrl"]))))
        tracker["prev_ctrl"] = data.ctrl.copy()

    def check_success(self, model: mujoco.MjModel, data: mujoco.MjData, tracker: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
        cum_rad = tracker["cum_orbit_rad"]
        orbit_deg = abs(math.degrees(cum_rad))
        mono_ratio = abs(cum_rad) / max(tracker["total_abs_rad"], 1e-6)
        max_rev_deg = math.degrees(tracker["max_rev_pos_rad"] if cum_rad >= 0.0 else tracker["max_rev_neg_rad"])
        planar_ratio = tracker["planar_steps"] / max(tracker["total_steps"], 1)
        ok = (
            (not tracker["dropped"])
            and orbit_deg >= 1080.0
            and mono_ratio >= 0.88
            and max_rev_deg <= 20.0
            and planar_ratio >= 0.90
            and len(tracker["active_fingers"]) >= 4
            and tracker["max_step_ctrl_delta"] <= 0.30
        )
        return bool(ok), dict(
            orbit_deg=round(orbit_deg, 1),
            monotonicity_ratio=round(mono_ratio, 3),
            max_reversal_deg=round(max_rev_deg, 1),
            planar_ratio=round(planar_ratio, 3),
            dropped=tracker["dropped"],
            active_fingers=sorted(tracker["active_fingers"]),
        )
