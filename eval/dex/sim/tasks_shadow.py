"""Self-contained ShadowHand flagship tasks (3 tasks: 88-key piano, calligraphy 'Yong', EMV bank card)."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import mujoco
import numpy as np

from .base import (
    DexTask,
    act_idx,
    add_cam,
    check_multifinger_opposition,
    check_thumb_opposition,
    contact_force_between_body_sets,
    finger_contact_forces_on_obj,
    set_realistic_hand_friction,
    spos,
)
from .hand_fleet import OBJECTS_DIR, attach_dex_hand, make_pbr_counter_spec, make_studio_floor_spec

# ---------------------------------------------------------------------------
# Task 1: 88-Key Concert Grand Piano (Dual Shadow Hand, 52 DoF)
# ---------------------------------------------------------------------------
_NOTE_NAMES = ["C", "Cs", "D", "Ds", "E", "F", "Fs", "G", "Gs", "A", "As", "B"]
_IS_BLACK_PC = {1, 3, 6, 8, 10}
_WHITE_PITCH = 0.0236
_WHITE_WIDTH = 0.0218
_WHITE_LEN = 0.148
_BLACK_WIDTH = 0.0126
_BLACK_LEN = 0.094
_PIANO_TABLE_Z = 0.24
_KEY_TOP_Z = _PIANO_TABLE_Z + 0.040
_HINGE_X = 0.440

_FUR_ELISE_TARGET_NOTES = [
    "E5", "Ds5", "B4", "D5", "C5", "A4", "C4", "E4", "Gs4",
    "A2", "E3", "A3", "E2", "Gs3",
]
_BLACK_TARGET_NOTES = {"Ds5", "Gs3", "Gs4"}


def _build_88key_layout() -> Tuple[Dict[str, Dict[str, Any]], float]:
    white_midis = [m for m in range(21, 109) if (m % 12) not in _IS_BLACK_PC]
    center_idx = 25.5
    layout: Dict[str, Dict[str, Any]] = {}
    w_y_by_midi: Dict[int, float] = {}
    for wi, midi in enumerate(white_midis):
        ky = (center_idx - float(wi)) * _WHITE_PITCH
        w_y_by_midi[midi] = ky
        nm = f"{_NOTE_NAMES[midi % 12]}{(midi // 12) - 1}"
        layout[nm] = {
            "midi": midi,
            "is_black": False,
            "y": ky,
            "strike_x": _HINGE_X - 0.100,
            "base_rgba": np.array([0.97, 0.96, 0.94, 1.0]),
        }
    for midi in range(21, 109):
        if (midi % 12) in _IS_BLACK_PC:
            by = 0.5 * (w_y_by_midi[midi - 1] + w_y_by_midi[midi + 1])
            nm = f"{_NOTE_NAMES[midi % 12]}{(midi // 12) - 1}"
            layout[nm] = {
                "midi": midi,
                "is_black": True,
                "y": by,
                "strike_x": _HINGE_X - 0.068,
                "base_rgba": np.array([0.09, 0.09, 0.11, 1.0]),
            }
    half_span = (len(white_midis) * 0.5 + 0.6) * _WHITE_PITCH
    return layout, half_span


class RoboPianistFurEliseTask(DexTask):
    task_id = "robopianist_fur_elise"
    title = "88-Key Concert Piano (Fur Elise)"
    hand_family = "shadow"
    robot_id = "shadow_bimanual_6dof"
    robot_prefixes = ("L_", "R_")
    camera_names = ("hero", "top")
    primary_camera = "hero"
    max_steps = 1100
    control_freq_hz = 20
    substeps = 25

    def __init__(self) -> None:
        self._layout: Dict[str, Dict[str, Any]] = {}
        self._tracker_ref: Dict[str, Any] = {}

    def build_spec(self) -> mujoco.MjSpec:
        spec = make_studio_floor_spec("robopianist_fur_elise", timestep=0.002)
        layout, half_span = _build_88key_layout()
        self._layout = layout

        spec.worldbody.add_geom(
            name="piano_stand", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.42, 0.0, (_PIANO_TABLE_Z - 0.010) * 0.5],
            size=[0.13, half_span + 0.03, (_PIANO_TABLE_Z - 0.010) * 0.5],
            rgba=[0.10, 0.10, 0.12, 1.0], condim=4,
        )
        spec.worldbody.add_geom(
            name="piano_keybed", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.365, 0.0, _PIANO_TABLE_Z - 0.004],
            size=[0.09, half_span + 0.02, 0.004],
            rgba=[0.15, 0.14, 0.15, 1.0], condim=4,
        )
        spec.worldbody.add_geom(
            name="piano_backboard", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.495, 0.0, _PIANO_TABLE_Z + 0.055],
            size=[0.030, half_span + 0.03, 0.055],
            rgba=[0.07, 0.07, 0.09, 1.0], condim=4,
        )
        spec.worldbody.add_geom(
            name="piano_felt_strip", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[_HINGE_X + 0.006, 0.0, _KEY_TOP_Z + 0.004],
            size=[0.005, half_span + 0.005, 0.004],
            rgba=[0.68, 0.10, 0.14, 1.0], contype=0, conaffinity=0,
        )
        for sy in (-1.0, 1.0):
            spec.worldbody.add_geom(
                name=f"piano_cheek_{'L' if sy > 0 else 'R'}", type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[0.38, sy * (half_span + 0.018), _PIANO_TABLE_Z + 0.032],
                size=[0.095, 0.015, 0.032], rgba=[0.08, 0.08, 0.10, 1.0], condim=4,
            )

        for kname, info in layout.items():
            kb = spec.worldbody.add_body(
                name=f"key_{kname}",
                pos=[_HINGE_X, info["y"], _KEY_TOP_Z + (0.0085 if info["is_black"] else -0.009)],
            )
            kb.add_joint(
                name=f"j_key_{kname}", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, -1, 0],
                range=[0.0, 0.135 if info["is_black"] else 0.145],
                limited=mujoco.mjtLimited.mjLIMITED_TRUE,
                stiffness=0.58, damping=0.022, springref=-0.055, armature=0.0006,
            )
            if info["is_black"]:
                kb.add_geom(
                    name=f"g_key_{kname}", type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=[-_BLACK_LEN * 0.5, 0.0, 0.0], size=[_BLACK_LEN * 0.5, _BLACK_WIDTH * 0.5, 0.0075],
                    mass=0.009, rgba=info["base_rgba"].tolist(),
                    contype=2, conaffinity=1, condim=4, friction=[0.45, 0.01, 0.003],
                )
            else:
                kb.add_geom(
                    name=f"g_key_{kname}", type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=[-_WHITE_LEN * 0.5, 0.0, 0.0], size=[_WHITE_LEN * 0.5, _WHITE_WIDTH * 0.5, 0.009],
                    mass=0.014, rgba=info["base_rgba"].tolist(),
                    contype=2, conaffinity=1, condim=4, friction=[0.45, 0.01, 0.003],
                )

        attach_dex_hand(
            spec, "shadow", side="left", prefix="L_",
            base_pos=(-0.050, 0.250, _KEY_TOP_Z + 0.056),
            base_euler=(math.pi, 0.0, 0.0), movable_base=True,
            base_xyz_range=(0.20, 0.45, 0.16), high_friction=True,
        )
        attach_dex_hand(
            spec, "shadow", side="right", prefix="R_",
            base_pos=(-0.050, -0.115, _KEY_TOP_Z + 0.056),
            base_euler=(math.pi, 0.0, 0.0), movable_base=True,
            base_xyz_range=(0.20, 0.45, 0.16), high_friction=True,
        )

        add_cam(spec, "hero", (-0.11, 0.02, _KEY_TOP_Z + 0.46), (0.35, 0.02, _KEY_TOP_Z + 0.01), fovy=44.0)
        add_cam(spec, "top", (0.30, 0.02, _KEY_TOP_Z + 0.72), (0.34, 0.02, _KEY_TOP_Z), fovy=48.0)
        return spec

    def init_sim(self, model: mujoco.MjModel, data: mujoco.MjData) -> Dict[str, Any]:
        mujoco.mj_resetData(model, data)
        hover = {
            "WRJ2": 0.0, "WRJ1": 0.02,
            "FFJ4": -0.02, "FFJ3": 0.12, "FFJ0": 0.55,
            "MFJ4": 0.00, "MFJ3": 0.12, "MFJ0": 0.55,
            "RFJ4": 0.02, "RFJ3": 0.12, "RFJ0": 0.55,
            "LFJ5": 0.04, "LFJ4": 0.08, "LFJ3": 0.16, "LFJ0": 0.50,
            "THJ5": -0.35, "THJ4": 0.15, "THJ3": 0.0, "THJ2": -0.45, "THJ1": -0.35,
        }
        for i in range(model.nu):
            aname = model.actuator(i).name
            for suffix, val in hover.items():
                if aname.endswith(f"_A_{suffix}"):
                    data.ctrl[i] = val
        for _ in range(160):
            mujoco.mj_step(model, data)

        key_qadr, key_gid = {}, {}
        for kn in self._layout:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"j_key_{kn}")
            gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"g_key_{kn}")
            key_qadr[kn] = int(model.jnt_qposadr[jid])
            key_gid[kn] = int(gid)
        self._tracker_ref = {
            "key_qadr": key_qadr,
            "key_gid": key_gid,
            "key_max_q": {kn: 0.0 for kn in key_qadr},
            "key_active": {kn: False for kn in key_qadr},
            "onset_notes": [],
            "left_finger_onsets": {"TH": 0, "FF": 0, "MF": 0, "RF": 0, "LF": 0},
            "right_finger_onsets": {"TH": 0, "FF": 0, "MF": 0, "RF": 0, "LF": 0},
        }
        return self._tracker_ref

    @staticmethod
    def _contact_finger_for_key(model: mujoco.MjModel, data: mujoco.MjData, key_gid: int) -> Tuple[str, str]:
        """Return (hand_side 'L'|'R'|'', finger_code 'TH'|'FF'|'MF'|'RF'|'LF'|'') pressing `key_gid`."""
        best_f = 0.0
        best_hf = ("", "")
        buf = np.zeros(6, dtype=float)
        for ci in range(int(data.ncon)):
            c = data.contact[ci]
            if int(c.geom1) == key_gid:
                og = int(c.geom2)
            elif int(c.geom2) == key_gid:
                og = int(c.geom1)
            else:
                continue
            bn = (model.body(int(model.geom_bodyid[og])).name or "").lower()
            if bn.startswith("l_"):
                side = "L"
            elif bn.startswith("r_"):
                side = "R"
            else:
                continue
            fc = ""
            if "th" in bn[2:] or "thumb" in bn:
                fc = "TH"
            elif "ff" in bn[2:] or "index" in bn:
                fc = "FF"
            elif "mf" in bn[2:] or "middle" in bn:
                fc = "MF"
            elif "rf" in bn[2:] or "ring" in bn:
                fc = "RF"
            elif "lf" in bn[2:] or "pinky" in bn:
                fc = "LF"
            if not fc:
                continue
            mujoco.mj_contactForce(model, data, ci, buf)
            fn = float(np.linalg.norm(buf[:3]))
            if fn >= best_f:
                best_f = fn
                best_hf = (side, fc)
        return best_hf

    def _apply_thread_coupling(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        tr = self._tracker_ref
        if not tr:
            return
        for kn, qadr in tr["key_qadr"].items():
            q = float(data.qpos[qadr])
            gid = tr["key_gid"][kn]
            if q > tr["key_max_q"][kn]:
                tr["key_max_q"][kn] = q
            if (not tr["key_active"][kn]) and q >= 0.044:
                tr["key_active"][kn] = True
                tr["onset_notes"].append(kn)
                side, fc = self._contact_finger_for_key(model, data, gid)
                if side == "L" and fc in tr["left_finger_onsets"]:
                    tr["left_finger_onsets"][fc] += 1
                elif side == "R" and fc in tr["right_finger_onsets"]:
                    tr["right_finger_onsets"][fc] += 1
            elif tr["key_active"][kn] and q <= 0.020:
                tr["key_active"][kn] = False
            if q > 0.032:
                glow = min(1.0, (q - 0.032) / 0.055)
                is_left = self._layout[kn]["midi"] < 60
                hi = np.array([0.14, 0.88, 0.78, 1.0]) if is_left else np.array([1.0, 0.62, 0.16, 1.0])
                model.geom_rgba[gid] = (1.0 - glow) * self._layout[kn]["base_rgba"] + glow * hi
            else:
                model.geom_rgba[gid] = self._layout[kn]["base_rgba"]

    def update_tracker(self, model: mujoco.MjModel, data: mujoco.MjData, tracker: Dict[str, Any]) -> None:
        self._apply_thread_coupling(model, data)

    def check_success(self, model: mujoco.MjModel, data: mujoco.MjData, tracker: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
        hit_set = {kn for kn, mq in tracker["key_max_q"].items() if mq >= 0.042}
        target_hits = [kn for kn in _FUR_ELISE_TARGET_NOTES if kn in hit_set]
        black_hits = [kn for kn in _BLACK_TARGET_NOTES if kn in hit_set]
        left_hits = [kn for kn in hit_set if self._layout[kn]["midi"] < 60]
        right_hits = [kn for kn in hit_set if self._layout[kn]["midi"] >= 60]
        stuck_keys = [kn for kn, qadr in tracker["key_qadr"].items() if float(data.qpos[qadr]) >= 0.030]
        l_fo = tracker["left_finger_onsets"]
        r_fo = tracker["right_finger_onsets"]
        l_active = sorted(f for f, c in l_fo.items() if c >= 1)
        r_active = sorted(f for f, c in r_fo.items() if c >= 1)
        l_tot = sum(l_fo.values())
        r_tot = sum(r_fo.values())
        max_l_share = (max(l_fo.values()) / l_tot) if l_tot > 0 else 1.0
        max_r_share = (max(r_fo.values()) / r_tot) if r_tot > 0 else 1.0
        multifinger_ok = (
            len(r_active) >= 4
            and len(l_active) >= 3
            and r_tot >= 12
            and l_tot >= 4
            and max_r_share <= 0.45
            and max_l_share <= 0.55
        )
        ok = (
            len(target_hits) >= 10
            and len(black_hits) >= 2
            and len(tracker["onset_notes"]) >= 24
            and len(left_hits) >= 2
            and len(right_hits) >= 6
            and len(stuck_keys) == 0
            and multifinger_ok
        )
        return bool(ok), {
            "target_unique_hits": len(target_hits),
            "target_unique_total": len(_FUR_ELISE_TARGET_NOTES),
            "black_hits": len(black_hits),
            "onset_count": len(tracker["onset_notes"]),
            "left_hand_hits": len(left_hits),
            "right_hand_hits": len(right_hits),
            "left_active_fingers": l_active,
            "right_active_fingers": r_active,
            "left_finger_onsets": dict(l_fo),
            "right_finger_onsets": dict(r_fo),
            "max_single_finger_share_L": round(max_l_share, 3),
            "max_single_finger_share_R": round(max_r_share, 3),
            "multifinger_ok": multifinger_ok,
            "stuck_keys": len(stuck_keys),
        }


# ---------------------------------------------------------------------------
# Task 2: Chinese Calligraphy 「永」 (Single Right Shadow Hand, 26 DoF)
# ---------------------------------------------------------------------------
def _quad_bezier(p0: List[float], p1: List[float], p2: List[float], n: int) -> np.ndarray:
    t = np.linspace(0.0, 1.0, n)[:, None]
    a, b, c = np.asarray(p0, float), np.asarray(p1, float), np.asarray(p2, float)
    return ((1.0 - t) ** 2) * a + 2.0 * (1.0 - t) * t * b + (t ** 2) * c


def _cubic_bezier(p0: List[float], p1: List[float], p2: List[float], p3: List[float], n: int) -> np.ndarray:
    t = np.linspace(0.0, 1.0, n)[:, None]
    a, b, c, d = [np.asarray(p, float) for p in (p0, p1, p2, p3)]
    return ((1 - t) ** 3) * a + 3 * ((1 - t) ** 2) * t * b + 3 * (1 - t) * (t ** 2) * c + (t ** 3) * d


def _line(p0: List[float], p1: List[float], n: int) -> np.ndarray:
    return np.linspace(np.asarray(p0, float), np.asarray(p1, float), n)


def build_yong_strokes_with_pressure() -> List[Dict[str, Any]]:
    s1_xy = _quad_bezier([-0.008, 0.093], [0.000, 0.086], [0.006, 0.076], 8)
    s1_p = np.array([0.08, 0.18, 0.34, 0.54, 0.74, 0.90, 1.00, 0.95])
    s2a_xy = _line([-0.026, 0.051], [0.002, 0.059], 8)
    s2a_p = np.array([0.42, 0.48, 0.54, 0.60, 0.68, 0.80, 0.94, 1.00])
    s2b_xy = _quad_bezier([0.002, 0.059], [0.004, 0.008], [0.001, -0.047], 18)[1:]
    s2b_p = np.array([0.96, 0.84, 0.72, 0.64, 0.58, 0.56, 0.55, 0.55, 0.56, 0.58, 0.60, 0.64, 0.70, 0.78, 0.88, 0.96, 1.00])
    s2c_xy = _quad_bezier([0.001, -0.047], [-0.007, -0.041], [-0.020, -0.028], 8)[1:]
    s2c_p = np.array([0.82, 0.62, 0.44, 0.28, 0.16, 0.08, 0.02])
    s2_xy, s2_p = np.vstack([s2a_xy, s2b_xy, s2c_xy]), np.concatenate([s2a_p, s2b_p, s2c_p])

    s3a_xy = _line([-0.055, 0.019], [-0.019, 0.027], 8)
    s3a_p = np.array([0.45, 0.50, 0.54, 0.60, 0.68, 0.80, 0.94, 1.00])
    s3b_xy = _quad_bezier([-0.019, 0.027], [-0.031, -0.003], [-0.062, -0.041], 16)[1:]
    s3b_p = np.array([0.92, 0.82, 0.74, 0.66, 0.60, 0.54, 0.48, 0.42, 0.36, 0.30, 0.23, 0.16, 0.10, 0.05, 0.01])
    s3_xy, s3_p = np.vstack([s3a_xy, s3b_xy]), np.concatenate([s3a_p, s3b_p])

    s4_xy = _quad_bezier([0.045, 0.048], [0.027, 0.035], [0.008, 0.021], 10)
    s4_p = np.array([0.95, 0.88, 0.76, 0.64, 0.52, 0.40, 0.28, 0.18, 0.08, 0.02])

    s5a_xy = _cubic_bezier([0.006, 0.024], [0.016, 0.006], [0.028, -0.019], [0.044, -0.034], 14)
    s5a_p = np.array([0.10, 0.18, 0.28, 0.38, 0.48, 0.56, 0.65, 0.74, 0.82, 0.89, 0.95, 0.99, 1.00, 1.00])
    s5b_xy = _quad_bezier([0.044, -0.034], [0.054, -0.038], [0.068, -0.036], 8)[1:]
    s5b_p = np.array([0.92, 0.76, 0.56, 0.38, 0.22, 0.10, 0.02])
    s5_xy, s5_p = np.vstack([s5a_xy, s5b_xy]), np.concatenate([s5a_p, s5b_p])

    return [
        {"name": "S1:Dot", "xy": s1_xy, "p": s1_p},
        {"name": "S2:Horiz-Vert-Hook", "xy": s2_xy, "p": s2_p},
        {"name": "S3:Horiz-Sweep", "xy": s3_xy, "p": s3_p},
        {"name": "S4:Short-Flick", "xy": s4_xy, "p": s4_p},
        {"name": "S5:Wave-Press", "xy": s5_xy, "p": s5_p},
    ]


class CalligraphyBrushYongTask(DexTask):
    task_id = "calligraphy_brush_yong"
    title = "Chinese Calligraphy 「永」"
    hand_family = "shadow"
    robot_id = "shadow_right_6dof"
    robot_prefixes = ("R_",)
    camera_names = ("hero", "closeup", "top")
    primary_camera = "hero"
    max_steps = 860
    substeps = 10

    _TOUCH_FINGERS = {
        "R_rh_A_WRJ2": -0.1500, "R_rh_A_WRJ1": -0.2200,
        "R_rh_A_FFJ4": -0.3491, "R_rh_A_FFJ3": 1.1054, "R_rh_A_FFJ0": 2.5000,
        "R_rh_A_MFJ4": -0.2541, "R_rh_A_MFJ3": 1.1227, "R_rh_A_MFJ0": 2.0930,
        "R_rh_A_RFJ4": -0.3491, "R_rh_A_RFJ3": 1.3500, "R_rh_A_RFJ0": 1.6090,
        "R_rh_A_LFJ5": 0.2434, "R_rh_A_LFJ4": 0.0943, "R_rh_A_LFJ3": 1.1886, "R_rh_A_LFJ0": 1.5914,
        "R_rh_A_THJ5": 0.5597, "R_rh_A_THJ4": 1.1941, "R_rh_A_THJ3": 0.0453, "R_rh_A_THJ2": -0.0488, "R_rh_A_THJ1": 0.0312,
    }
    _SQUEEZE_DXYZ = (0.00807, 0.00498, -0.02815)
    _SQUEEZE_FINGERS = {
        "R_rh_A_WRJ2": 0.1049, "R_rh_A_WRJ1": -0.2200,
        "R_rh_A_FFJ4": -0.3491, "R_rh_A_FFJ3": 1.0466, "R_rh_A_FFJ0": 2.4818,
        "R_rh_A_MFJ4": -0.2827, "R_rh_A_MFJ3": 1.2197, "R_rh_A_MFJ0": 1.9168,
        "R_rh_A_RFJ4": -0.3491, "R_rh_A_RFJ3": 1.3500, "R_rh_A_RFJ0": 1.5470,
        "R_rh_A_LFJ5": 0.2482, "R_rh_A_LFJ4": 0.0736, "R_rh_A_LFJ3": 1.2315, "R_rh_A_LFJ0": 1.6818,
        "R_rh_A_THJ5": 0.6768, "R_rh_A_THJ4": 1.1829, "R_rh_A_THJ3": 0.0627, "R_rh_A_THJ2": 0.0429, "R_rh_A_THJ1": 0.0725,
    }

    def build_spec(self) -> mujoco.MjSpec:
        tz = 0.40
        spec = make_pbr_counter_spec(
            self.task_id, counter_tex="walnut_wood", table_z=tz,
            table_center=(0.0, 0.0), table_half_xy=(0.58, 0.52),
            hero_cam=([-0.14, -0.44, tz + 0.34], [0.00, 0.02, tz + 0.06]),
            pip_cam=([0.00, 0.015, tz + 0.34], [0.00, 0.020, tz + 0.01]),
        )
        for c in spec.cameras:
            if c.name == "closeup":
                c.fovy = 42.0
        add_cam(spec, "top", [0.0, 0.01, tz + 0.56], [0.0, 0.02, tz + 0.02], fovy=46.0)

        spec.add_mesh(name="xuan_pad_mesh", file=str(OBJECTS_DIR / "real_notepad.stl"), scale=[1.0, 1.0, 0.15])
        spec.add_material(name="mat_xuan_paper", rgba=[0.97, 0.94, 0.87, 1.0], specular=0.04, shininess=0.06)
        b_pad = spec.worldbody.add_body(name="xuan_pad_body", pos=[0.0, 0.02, tz + 0.0001])
        b_pad.add_geom(
            name="xuan_pad_geom", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="xuan_pad_mesh",
            material="mat_xuan_paper", condim=4, friction=[0.42, 0.004, 0.001],
            solref=[0.004, 1.0], solimp=[0.97, 0.995, 0.0005, 0.5, 2.0],
        )

        spec.add_material(name="mat_sumi_ink", rgba=[0.04, 0.04, 0.05, 1.0], specular=0.14, shininess=0.20)
        tier_cfg = [("t0", 0.72, 200), ("t1", 1.05, 200), ("t2", 1.40, 220), ("t3", 1.75, 220), ("t4", 2.10, 200), ("t5", 2.45, 180)]
        for tname, sc, count in tier_cfg:
            mname = f"ink_mesh_{tname}"
            spec.add_mesh(name=mname, file=str(OBJECTS_DIR / "ink_dot.stl"), scale=[sc, sc, 1.0])
            for i in range(count):
                bi = spec.worldbody.add_body(name=f"ink_{tname}_{i}", mocap=True, pos=[0.0, 0.0, -1.0])
                bi.add_geom(
                    name=f"ink_{tname}_g_{i}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mname,
                    material="mat_sumi_ink", contype=0, conaffinity=0,
                )

        attach_dex_hand(
            spec, "shadow", side="right", prefix="R_",
            base_pos=(0.18, -0.20, tz + 0.12),
            base_euler=(-2.02820309, 0.05958918, 2.07296824),
            movable_base=True, base_xyz_range=(0.62, 0.62, 0.45), base_rot_range=1.57,
            high_friction=False, kp_base_pos=4500.0, kp_base_rot=1800.0,
        )
        set_realistic_hand_friction(spec, "R_", mu=1.22)

        spec.add_mesh(name="brush_handle_mesh", file=str(OBJECTS_DIR / "calligraphy_brush_handle.stl"))
        spec.add_mesh(name="brush_tip_mesh", file=str(OBJECTS_DIR / "calligraphy_brush_tip.stl"))
        spec.add_material(name="mat_bamboo_shaft", rgba=[0.74, 0.52, 0.24, 1.0], specular=0.45, shininess=0.55)
        spec.add_material(name="mat_brush_hair", rgba=[0.05, 0.05, 0.06, 1.0], specular=0.20, shininess=0.30)

        s0 = build_yong_strokes_with_pressure()[0]["xy"][0]
        b_brush = spec.worldbody.add_body(
            name="brush_root", pos=[float(s0[0]), float(s0[1]), tz + 0.0238], quat=[1.0, 0.0, 0.0, 0.0]
        )
        b_brush.add_freejoint(name="brush_freej")
        b_brush.add_geom(
            name="brush_handle_geom", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="brush_handle_mesh",
            material="mat_bamboo_shaft", mass=0.024, condim=4, friction=[1.18, 0.03, 0.006],
            solref=[0.008, 1.0], solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
        )
        b_brush.add_geom(
            name="brush_tip_geom", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="brush_tip_mesh",
            material="mat_brush_hair", mass=0.004, condim=4, priority=2, friction=[0.06, 0.002, 0.0003],
            solref=[0.018, 1.0], solimp=[0.85, 0.97, 0.003, 0.5, 2.0],
        )
        b_brush.add_site(name="brush_tip", pos=[0.0, 0.0, 0.001], size=[0.002])
        b_brush.add_site(name="brush_grip_zone", pos=[0.0, 0.0, 0.092], size=[0.003])
        return spec

    def init_sim(self, model: mujoco.MjModel, data: mujoco.MjData) -> Dict[str, Any]:
        mujoco.mj_resetData(model, data)
        for ai in range(model.nu):
            an = model.actuator(ai).name
            if "WRJ" in an:
                model.actuator_gainprm[ai, 0] = 45.0
                model.actuator_biasprm[ai, 1] = -45.0
                model.actuator_biasprm[ai, 2] = -2.2
                model.actuator_forcerange[ai] = [-25.0, 25.0]
            elif "A_b" not in an and model.actuator_biastype[ai] == mujoco.mjtBias.mjBIAS_AFFINE:
                if model.actuator_trntype[ai] == mujoco.mjtTrn.mjTRN_TENDON:
                    model.actuator_gainprm[ai, 0] = 4.5
                    model.actuator_biasprm[ai, 1] = -4.5
                    model.actuator_biasprm[ai, 2] = -0.02
                    model.actuator_forcerange[ai] = [-4.5, 4.5]
                else:
                    model.actuator_gainprm[ai, 0] = 5.5
                    model.actuator_biasprm[ai, 1] = -5.5
                    model.actuator_biasprm[ai, 2] = -0.26
                    model.actuator_forcerange[ai] = [-4.2, 4.2]
        mujoco.mj_forward(model, data)
        brush_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "brush_root")
        b_mnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "R_mount")
        p_brush0 = data.xpos[brush_bid].copy()
        bx_init, by_init, bz_init = float(p_brush0[0]) + 0.02964, float(p_brush0[1]) - 0.07549, 0.03851
        for jn, val in [("R_A_bx", bx_init), ("R_A_by", by_init), ("R_A_bz", bz_init)]:
            ai = act_idx(model, jn)
            data.ctrl[ai] = val
            data.qpos[int(model.jnt_qposadr[int(model.actuator_trnid[ai, 0])])] = val
        for an, val in self._TOUCH_FINGERS.items():
            ai = act_idx(model, an)
            data.ctrl[ai] = val
            if model.actuator_trntype[ai] == mujoco.mjtTrn.mjTRN_JOINT:
                data.qpos[int(model.jnt_qposadr[int(model.actuator_trnid[ai, 0])])] = val
            elif model.actuator_trntype[ai] == mujoco.mjtTrn.mjTRN_TENDON:
                tid = int(model.actuator_trnid[ai, 0])
                for w in range(int(model.tendon_adr[tid]), int(model.tendon_adr[tid]) + int(model.tendon_num[tid])):
                    data.qpos[int(model.jnt_qposadr[int(model.wrap_objid[w])])] = 0.5 * val
        mujoco.mj_forward(model, data)
        for _ in range(14):
            mujoco.mj_step(model, data)

        lo, hi = model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1]
        idx_b = [act_idx(model, f"R_A_b{a}") for a in ("x", "y", "z", "rx", "ry", "rz")]
        bbr = np.zeros(3, dtype=float)
        bxyz_rot = np.zeros(3, dtype=float)
        d_th_f = np.zeros(3, dtype=float)
        sdx, sdy, sdz = self._SQUEEZE_DXYZ
        for k in range(1, 31):
            sq = 0.5 * (1.0 - math.cos(math.pi * min(1.0, k / 20.0)))
            dz_lift = 0.004 * max(0.0, (k - 20) / 10.0)
            z_b = data.xmat[brush_bid].reshape(3, 3)[:, 2]
            e_r = np.array([z_b[1], -z_b[0], 0.0], dtype=float)
            om = data.cvel[brush_bid][:3].copy()
            om[2] = 0.0
            d_raw = np.clip(0.90 * e_r - 0.06 * om, -0.025, 0.025)
            d_th_f = 0.40 * d_th_f + 0.60 * d_raw
            p_piv = spos(model, data, "brush_grip_zone")
            bxyz_rot = bxyz_rot + np.cross(d_th_f, data.xpos[b_mnt] - p_piv)
            bbr = np.clip(bbr + d_th_f, [-0.65, -0.65, -0.55], [0.65, 0.65, 0.55])
            c = np.zeros(model.nu, dtype=float)
            c[idx_b[0]] = bx_init + sdx * sq + bxyz_rot[0]
            c[idx_b[1]] = by_init + sdy * sq + bxyz_rot[1]
            c[idx_b[2]] = bz_init + sdz * sq + dz_lift + bxyz_rot[2]
            c[idx_b[3]], c[idx_b[4]], c[idx_b[5]] = bbr[0], bbr[1], bbr[2]
            for an, v0 in self._TOUCH_FINGERS.items():
                c[act_idx(model, an)] = (1.0 - sq) * v0 + sq * self._SQUEEZE_FINGERS[an]
            data.ctrl[:] = np.clip(c, lo, hi)
            for _ in range(int(self.substeps)):
                mujoco.mj_step(model, data)

        tier_counts = [("t0", 200), ("t1", 200), ("t2", 220), ("t3", 220), ("t4", 200), ("t5", 180)]
        pools = {
            tname: [int(model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"ink_{tname}_{i}")]) for i in range(cnt)]
            for tname, cnt in tier_counts
        }
        up0 = float(data.xmat[brush_bid].reshape(3, 3)[2, 2])
        return {
            "brush_bids": {brush_bid},
            "pad_bids": {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "xuan_pad_body")},
            "ink_pools": pools,
            "ink_used": {k: 0 for k, _ in tier_counts},
            "ink_buckets": {"fine": 0, "medium": 0, "bold": 0},
            "ink_pts": [],
            "paper_z": 0.4013,
            "upright_opp_steps": 0,
            "min_opp_dot": 1.0,
            "min_brush_upright": up0,
            "max_brush_tilt_deg": math.degrees(math.acos(float(np.clip(up0, -1.0, 1.0)))),
            "lift_episodes": 0,
            "in_air_after_ink": False,
            "cur_air_max_mm": 0.0,
            "peak_brush_forces": {},
            "last_pad_force": 0.0,
            "smooth_pad_force": 0.0,
            "touch_streak": 0,
        }

    def update_tracker(self, model: mujoco.MjModel, data: mujoco.MjData, tracker: Dict[str, Any]) -> None:
        tip = spos(model, data, "brush_tip")
        brush_bid = next(iter(tracker["brush_bids"]))
        up = float(data.xmat[brush_bid].reshape(3, 3)[2, 2])
        tilt_deg = math.degrees(math.acos(float(np.clip(up, -1.0, 1.0))))
        tracker["min_brush_upright"] = min(tracker["min_brush_upright"], up)
        tracker["max_brush_tilt_deg"] = max(tracker["max_brush_tilt_deg"], tilt_deg)
        f_pad = contact_force_between_body_sets(model, data, tracker["brush_bids"], tracker["pad_bids"])
        tracker["last_pad_force"] = f_pad
        f_hand = finger_contact_forces_on_obj(model, data, "R_", tracker["brush_bids"])
        for k, v in f_hand.items():
            tracker["peak_brush_forces"][k] = round(max(tracker["peak_brush_forces"].get(k, 0.0), v), 2)
        opp_ok, opp_dot, _, _, _ = check_thumb_opposition(
            model, data, "R_", tracker["brush_bids"], min_th_n=0.4, min_fg_n=0.4, min_fingers=2, max_dot=-0.35
        )
        mf_ok, mf_dot, _ = check_multifinger_opposition(
            model, data, "R_", tracker["brush_bids"], min_finger_n=0.4, min_fingers=3, max_dot=-0.35
        )
        tracker["min_opp_dot"] = min(tracker["min_opp_dot"], opp_dot, mf_dot)
        in_pad = (-0.088 <= tip[0] <= 0.088) and (-0.098 <= tip[1] <= 0.138)
        touching_paper = (f_pad >= 0.018) and (abs(float(tip[2]) - tracker["paper_z"]) <= 0.008) and in_pad

        if touching_paper:
            if tracker["in_air_after_ink"] and tracker["cur_air_max_mm"] >= 16.0:
                tracker["lift_episodes"] += 1
            tracker["in_air_after_ink"] = False
            tracker["cur_air_max_mm"] = 0.0
            tracker["touch_streak"] += 1
            tracker["smooth_pad_force"] = (
                min(f_pad, 0.35) if tracker["touch_streak"] == 1 else (0.70 * tracker["smooth_pad_force"] + 0.30 * f_pad)
            )
            press_depth_mm = max(0.0, (tracker["paper_z"] - float(tip[2])) * 1000.0)
            p_phys = float(np.clip(0.60 * (tracker["smooth_pad_force"] / 0.55) + 0.40 * (press_depth_mm / 1.4), 0.0, 1.0))
            ti = int(min(5, math.floor(p_phys * 6.0)))
            tier = f"t{ti}"
            bucket = "fine" if ti <= 1 else ("medium" if ti <= 3 else "bold")
            pts = tracker["ink_pts"]
            min_sp = 0.0012 if ti <= 1 else (0.0014 if ti <= 3 else 0.0016)
            if (not pts) or (float(np.linalg.norm(tip[:2] - pts[-1])) >= min_sp):
                u_cnt = tracker["ink_used"][tier]
                pool = tracker["ink_pools"][tier]
                if u_cnt < len(pool):
                    data.mocap_pos[pool[u_cnt]] = [float(tip[0]), float(tip[1]), tracker["paper_z"] + 0.00040 + 0.00003 * ti]
                    tracker["ink_used"][tier] = u_cnt + 1
                    tracker["ink_buckets"][bucket] += 1
                pts.append(tip[:2].copy())
            if (opp_ok or mf_ok) and up >= 0.80:
                tracker["upright_opp_steps"] += 1
        elif len(tracker["ink_pts"]) >= 3:
            tracker["touch_streak"] = 0
            tracker["smooth_pad_force"] = 0.0
            lift_mm = (float(tip[2]) - tracker["paper_z"]) * 1000.0
            if lift_mm >= 5.0:
                tracker["in_air_after_ink"] = True
                tracker["cur_air_max_mm"] = max(tracker["cur_air_max_mm"], lift_mm)
        else:
            tracker["touch_streak"] = 0
            tracker["smooth_pad_force"] = 0.0

    @staticmethod
    def _match_yong_template(pts: np.ndarray) -> Tuple[List[float], float, float]:
        """Similarity-invariant bidirectional matcher against the 5-stroke 「永」 template.

        Allows a fair uniform scale (0.70..1.45) and centered translation on the Xuan paper
        (since TASK.md specifies the character 「永」 without giving secret millimeter coords),
        while enforcing BOTH forward per-stroke coverage AND reverse ink precision so
        scribbles or filled blobs cannot cheat.
        """
        strokes = [sp["xy"] for sp in build_yong_strokes_with_pressure()]
        if len(pts) < 20:
            return [0.0] * len(strokes), 999.0, 0.0
        tpl_all = np.vstack(strokes)
        tpl_min, tpl_max = tpl_all.min(axis=0), tpl_all.max(axis=0)
        tpl_c = 0.5 * (tpl_min + tpl_max)
        tpl_span = np.maximum(tpl_max - tpl_min, 1e-4)

        pts_min, pts_max = pts.min(axis=0), pts.max(axis=0)
        pts_c = 0.5 * (pts_min + pts_max)
        pts_span = pts_max - pts_min
        # Reject tiny dots or out-of-proportion scribbles
        if not (0.055 <= pts_span[0] <= 0.165 and 0.065 <= pts_span[1] <= 0.190):
            return [0.0] * len(strokes), 999.0, 0.0

        s0 = float(np.clip(0.5 * (pts_span[0] / tpl_span[0] + pts_span[1] / tpl_span[1]), 0.70, 1.45))
        d0 = np.clip(pts_c - tpl_c, -0.045, 0.045)

        best_score = -1e9
        best_res: Tuple[List[float], float, float] = ([0.0] * len(strokes), 999.0, 0.0)
        # Try identity first + small similarity search around bounding-box alignment
        candidates = [(1.0, 0.0, 0.0)]
        for ds in (0.90, 1.00, 1.10):
            s = float(np.clip(s0 * ds, 0.70, 1.45))
            for ox in (-0.008, 0.0, 0.008):
                for oy in (-0.008, 0.0, 0.008):
                    candidates.append((s, float(d0[0] + ox), float(d0[1] + oy)))

        for s, dx, dy in candidates:
            shift = np.array([dx, dy], dtype=float)
            aligned_strokes = [(st - tpl_c) * s + tpl_c + shift for st in strokes]
            aligned_all = np.vstack(aligned_strokes)
            tol = 0.012 * max(1.0, s)
            covs, all_d = [], []
            for st in aligned_strokes:
                d = np.linalg.norm(st[:, None, :] - pts[None, :, :], axis=-1).min(axis=1)
                covs.append(float(np.mean(d <= tol)))
                all_d.append(d)
            mean_err_mm = float(np.mean(np.concatenate(all_d))) * 1000.0
            d_rev = np.linalg.norm(pts[:, None, :] - aligned_all[None, :, :], axis=-1).min(axis=1)
            ink_prec = float(np.mean(d_rev <= (tol + 0.002)))
            score = min(covs) + 0.5 * float(np.mean(covs)) + 0.8 * ink_prec - 0.02 * mean_err_mm
            if score > best_score:
                best_score = score
                best_res = (covs, mean_err_mm, ink_prec)
        return best_res

    def check_success(self, model: mujoco.MjModel, data: mujoco.MjData, tracker: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
        tip = spos(model, data, "brush_tip")
        final_lift_mm = (float(tip[2]) - tracker["paper_z"]) * 1000.0
        lifts = tracker["lift_episodes"]
        pts = np.array(tracker["ink_pts"], dtype=float) if tracker["ink_pts"] else np.zeros((0, 2))
        covs, mean_err, ink_prec = self._match_yong_template(pts)
        brush_bid = next(iter(tracker["brush_bids"]))
        up_now = float(data.xmat[brush_bid].reshape(3, 3)[2, 2])
        pf = tracker["peak_brush_forces"]
        grip_ok = (pf.get("TH", 0.0) >= 0.4) and (sum(1 for k in ("FF", "MF", "RF", "LF") if pf.get(k, 0.0) >= 0.4) >= 2)
        iu = tracker["ink_buckets"]
        pressure_modulated = iu["fine"] >= 8 and iu["medium"] >= 12 and iu["bold"] >= 8
        vertical_ok = tracker["max_brush_tilt_deg"] < 3.0
        ok = (
            len(pts) >= 120
            and all(c >= 0.78 for c in covs)
            and ink_prec >= 0.82
            and mean_err <= 8.0
            and lifts >= 4
            and final_lift_mm >= 16.0
            and tracker["upright_opp_steps"] >= 60
            and tracker["min_opp_dot"] <= -0.35
            and grip_ok
            and up_now >= 0.99863
            and vertical_ok
            and pressure_modulated
        )
        return bool(ok), dict(
            ink_dots=len(pts),
            ink_tiers=dict(iu),
            stroke_covs=[round(c, 3) for c in covs],
            ink_precision=round(ink_prec, 3),
            mean_err_mm=round(mean_err, 2),
            inter_stroke_lifts=lifts,
            final_lift_mm=round(final_lift_mm, 1),
            max_brush_tilt_deg=round(tracker["max_brush_tilt_deg"], 2),
            vertical_ok=vertical_ok,
        )


# ---------------------------------------------------------------------------
# Task 3: Table-Edge EMV Bank Card Slide & Thumb-Index Pinch (Single Shadow Hand, 26 DoF)
# ---------------------------------------------------------------------------
class TableEdgeCardSlidePinchTask(DexTask):
    task_id = "table_edge_card_slide_pinch"
    title = "Table-Edge EMV Card Slide & Pinch"
    hand_family = "shadow"
    robot_id = "shadow_right_6dof"
    robot_prefixes = ("R_",)
    camera_names = ("hero", "closeup", "top")
    primary_camera = "hero"
    max_steps = 280
    substeps = 10

    def build_spec(self) -> mujoco.MjSpec:
        tz = 0.40
        self._table_edge_x = 0.0
        spec = make_pbr_counter_spec(
            self.task_id, counter_tex="walnut_wood", table_z=tz,
            table_center=(-0.24, 0.0), table_half_xy=(0.24, 0.34),
            hero_cam=([0.14, -0.44, tz + 0.24], [0.00, 0.0, tz + 0.04]),
            pip_cam=([0.05, -0.22, tz + 0.11], [0.01, 0.0, tz + 0.01]),
        )
        add_cam(spec, "top", [-0.02, -0.02, tz + 0.50], [-0.02, 0.0, tz + 0.02], fovy=42.0)

        attach_dex_hand(
            spec, "shadow", side="right", prefix="R_",
            base_pos=(0.20, 0.0, 0.78), base_euler=(0.0, math.pi * 0.5, 0.0),
            movable_base=True, base_xyz_range=(0.75, 0.50, 0.65), base_rot_range=1.95,
            high_friction=False, kp_base_pos=4200.0, kp_base_rot=1600.0,
        )
        set_realistic_hand_friction(spec, "R_", mu=0.82)
        for b in spec.bodies:
            if (b.name or "").startswith("R_"):
                for g in b.geoms:
                    if int(g.contype) != 0 or int(g.conaffinity) != 0:
                        g.condim = 3
                        g.friction = [0.82, 0.005, 0.0001]
        for b in [spec.worldbody] + list(spec.bodies):
            if (b.name or "").startswith("R_"):
                continue
            for g in b.geoms:
                if int(g.contype) != 0 or int(g.conaffinity) != 0:
                    g.condim = 3
                    g.friction = [0.14, 0.002, 0.0001]
                    g.priority = 2
                    g.solref = [0.002, 1.0]
                    g.solimp = [0.99, 0.999, 0.0002, 0.5, 2.0]

        spec.add_mesh(name="keycard_mesh", file=str(OBJECTS_DIR / "real_keycard.stl"))
        spec.add_mesh(name="bankcard_vis_mesh", file=str(OBJECTS_DIR / "real_bank_card.obj"))
        bc_tex = spec.add_texture(
            name="bankcard_tex", type=mujoco.mjtTexture.mjTEXTURE_2D,
            file=str(OBJECTS_DIR / "real_bank_card_tex.png"),
        )
        bc_mat = spec.add_material(name="bankcard_mat", specular=0.45, shininess=0.55, reflectance=0.06)
        bc_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB.value] = bc_tex.name

        cb = spec.worldbody.add_body(name="card_root", pos=[-0.065, 0.0, tz + 0.0002])
        cb.add_freejoint(name="card_freej")
        cb.add_geom(
            name="card_vis_geom", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="bankcard_vis_mesh",
            material="bankcard_mat", contype=0, conaffinity=0, mass=0.0, group=1,
        )
        gc = cb.add_geom(
            name="card_geom", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="keycard_mesh",
            rgba=[0.0, 0.0, 0.0, 0.0], mass=0.018, condim=3, group=3, friction=[0.82, 0.005, 0.0001],
        )
        gc.solref = [0.002, 1.0]
        gc.solimp = [0.99, 0.999, 0.0002, 0.5, 2.0]
        return spec

    def init_sim(self, model: mujoco.MjModel, data: mujoco.MjData) -> Dict[str, Any]:
        mujoco.mj_resetData(model, data)
        self.tune_hand_servos(model)
        data.ctrl[:] = 0.0
        for _ in range(40):
            mujoco.mj_step(model, data)
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "card_root")
        return {
            "bid": bid, "x0": float(data.xpos[bid][0]), "z0": float(data.xpos[bid][2]),
            "max_slide_mm": 0.0, "max_lift_mm": 0.0, "min_slide_z_drop_mm": 0.0,
            "max_table_pen_mm": 0.0,
            "pinch_lift_steps": 0, "min_opp_dot": 1.0,
            "peak_th_tip_n": 0.0, "peak_ff_tip_n": 0.0, "max_other_lift_n": 0.0,
            "slid_past_edge": False, "best_pinch_xy_mm": 999.0,
        }

    def update_tracker(self, model: mujoco.MjModel, data: mujoco.MjData, tracker: Dict[str, Any]) -> None:
        p = data.xpos[tracker["bid"]]
        slide_mm = (float(p[0]) - tracker["x0"]) * 1000.0
        lift_mm = (float(p[2]) - tracker["z0"]) * 1000.0
        tracker["max_slide_mm"] = max(tracker["max_slide_mm"], slide_mm)
        tracker["max_lift_mm"] = max(tracker["max_lift_mm"], lift_mm)
        if float(p[0]) <= self._table_edge_x - 0.025:
            tracker["min_slide_z_drop_mm"] = min(tracker["min_slide_z_drop_mm"], lift_mm)
        if float(p[0]) >= self._table_edge_x - 0.025:
            tracker["slid_past_edge"] = True
        for ci in range(data.ncon):
            con = data.contact[ci]
            b1, b2 = int(model.geom_bodyid[con.geom1]), int(model.geom_bodyid[con.geom2])
            if b1 == tracker["bid"]:
                ob = b2
            elif b2 == tracker["bid"]:
                ob = b1
            else:
                continue
            oname = (model.body(ob).name or "").lower()
            if not oname.startswith("r_") and float(con.dist) < 0.0:
                tracker["max_table_pen_mm"] = max(
                    tracker["max_table_pen_mm"], -float(con.dist) * 1000.0
                )
        if lift_mm >= 35.0:
            f_th_vec, f_ff_vec = np.zeros(3), np.zeros(3)
            p_th_sum, p_ff_sum = np.zeros(3), np.zeros(3)
            w_th, w_ff, f_other = 0.0, 0.0, 0.0
            cf = np.zeros(6)
            for ci in range(data.ncon):
                con = data.contact[ci]
                b1, b2 = int(model.geom_bodyid[con.geom1]), int(model.geom_bodyid[con.geom2])
                if b1 == tracker["bid"]:
                    hb, sign = b2, -1.0
                elif b2 == tracker["bid"]:
                    hb, sign = b1, 1.0
                else:
                    continue
                hname = (model.body(hb).name or "").lower()
                if not hname.startswith("r_"):
                    continue
                mujoco.mj_contactForce(model, data, ci, cf)
                if cf[0] < 0.05:
                    continue
                n_world = np.array(con.frame[:3], dtype=float) * sign * float(cf[0])
                if "thdistal" in hname or "thmiddle" in hname:
                    f_th_vec += n_world
                    p_th_sum += np.array(con.pos, dtype=float) * float(cf[0])
                    w_th += float(cf[0])
                elif "ffdistal" in hname or "ffmiddle" in hname:
                    f_ff_vec += n_world
                    p_ff_sum += np.array(con.pos, dtype=float) * float(cf[0])
                    w_ff += float(cf[0])
                else:
                    f_other += float(cf[0])
            n_th, n_ff = float(np.linalg.norm(f_th_vec)), float(np.linalg.norm(f_ff_vec))
            tracker["peak_th_tip_n"] = max(tracker["peak_th_tip_n"], n_th)
            tracker["peak_ff_tip_n"] = max(tracker["peak_ff_tip_n"], n_ff)
            tracker["max_other_lift_n"] = max(tracker["max_other_lift_n"], f_other)
            if n_th >= 1.2 and n_ff >= 1.2 and f_other < 0.4 and w_th > 0 and w_ff > 0:
                dot = float(np.dot(f_th_vec, f_ff_vec) / (n_th * n_ff))
                tracker["min_opp_dot"] = min(tracker["min_opp_dot"], dot)
                xy_off_mm = float(np.linalg.norm(((p_th_sum / w_th) - (p_ff_sum / w_ff))[:2]) * 1000.0)
                tracker["best_pinch_xy_mm"] = min(tracker["best_pinch_xy_mm"], xy_off_mm)
                if dot <= -0.65 and xy_off_mm <= 12.0:
                    tracker["pinch_lift_steps"] += 1

    def check_success(self, model: mujoco.MjModel, data: mujoco.MjData, tracker: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
        bid = tracker["bid"]
        cur_lift = (float(data.xpos[bid][2]) - tracker["z0"]) * 1000.0
        card_flat = abs(float(data.xmat[bid].reshape(3, 3)[2, 2]))
        card_speed = float(np.linalg.norm(data.cvel[bid][3:6]))
        no_table_clip = (
            tracker["min_slide_z_drop_mm"] >= -0.8
            and tracker["max_table_pen_mm"] <= 3.0
        )
        best_xy = float(tracker["best_pinch_xy_mm"])
        held_steady = (cur_lift >= 65.0) and (card_flat >= 0.85) and (card_speed <= 0.10)
        ok = (
            no_table_clip
            and tracker["slid_past_edge"]
            and tracker["max_slide_mm"] >= 35.0
            and tracker["max_lift_mm"] >= 80.0
            and held_steady
            and tracker["pinch_lift_steps"] >= 12
            and tracker["min_opp_dot"] <= -0.65
            and best_xy <= 12.0
            and tracker["max_other_lift_n"] < 0.5
        )
        return bool(ok), dict(
            max_slide_mm=round(tracker["max_slide_mm"], 1),
            max_lift_mm=round(tracker["max_lift_mm"], 1),
            cur_lift_mm=round(cur_lift, 1),
            no_table_clip=no_table_clip,
            max_table_pen_mm=round(tracker["max_table_pen_mm"], 2),
            pinch_lift_steps=tracker["pinch_lift_steps"],
            min_opp_dot=round(tracker["min_opp_dot"], 3),
            best_pinch_xy_mm=round(best_xy, 1),
            max_other_lift_n=round(tracker["max_other_lift_n"], 2),
        )
