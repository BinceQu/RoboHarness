"""Core DexTask base class, zero-oracle evaluator, RGB-D renderer, contact physics helpers, and video recorder."""
from __future__ import annotations

import json
import math
import os
import subprocess
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np
from PIL import Image

from .hand_fleet import export_dex_robot_only_xml


def add_cam(spec: mujoco.MjSpec, name: str, pos: Sequence[float], target: Sequence[float], fovy: float = 42.0) -> None:
    p = np.asarray(pos, dtype=float)
    t = np.asarray(target, dtype=float)
    fwd = t - p
    fwd /= (np.linalg.norm(fwd) + 1e-12)
    up_ref = np.array([0.0, 0.0, 1.0]) if abs(float(fwd[2])) < 0.96 else np.array([0.0, 1.0, 0.0])
    right = np.cross(fwd, up_ref)
    right /= (np.linalg.norm(right) + 1e-12)
    up = np.cross(right, fwd)
    spec.worldbody.add_camera(name=name, pos=p.tolist(), xyaxes=list(right) + list(up), fovy=float(fovy))


def set_realistic_hand_friction(spec: mujoco.MjSpec, prefix: str, mu: float = 0.55) -> None:
    def _walk(body) -> None:
        if (body.name or "").startswith(prefix):
            for g in body.geoms:
                is_col = (int(g.contype) != 0) or (int(g.conaffinity) != 0) or (int(g.group) == 3)
                if is_col and int(g.group) not in (1, 2):
                    g.condim = 4
                    g.friction = [float(mu), 0.006, 0.0008]
                    g.solref = [0.008, 1.0]
                    g.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]
        for ch in body.bodies:
            _walk(ch)

    _walk(spec.worldbody)


def act_idx(model: mujoco.MjModel, name: str) -> int:
    aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
    if aid < 0:
        raise KeyError(f"Actuator not found: {name}")
    return int(aid)


def spos(model: mujoco.MjModel, data: mujoco.MjData, name: str) -> np.ndarray:
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name)
    return data.site_xpos[sid].copy()


def get_camera_K_Twc(
    model: mujoco.MjModel, data: mujoco.MjData, cam_name: str, width: int, height: int
) -> Tuple[np.ndarray, np.ndarray]:
    cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
    assert cid >= 0, f"Camera not found: {cam_name}"
    fovy = float(model.cam_fovy[cid])
    fy = 0.5 * height / math.tan(math.radians(fovy) * 0.5)
    fx = fy
    cx = (width - 1) * 0.5
    cy = (height - 1) * 0.5
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    R_mj = data.cam_xmat[cid].reshape(3, 3).copy()
    R_cv = R_mj @ np.diag([1.0, -1.0, -1.0])
    T_wc = np.eye(4, dtype=np.float64)
    T_wc[:3, :3] = R_cv
    T_wc[:3, 3] = data.cam_xpos[cid]
    return K, T_wc


def render_cam_rgbd(renderer: mujoco.Renderer, data: mujoco.MjData, cam_name: str) -> Tuple[np.ndarray, np.ndarray]:
    renderer.disable_depth_rendering()
    renderer.update_scene(data, camera=cam_name)
    rgb = np.ascontiguousarray(renderer.render(), dtype=np.uint8)
    renderer.enable_depth_rendering()
    renderer.update_scene(data, camera=cam_name)
    depth = np.ascontiguousarray(renderer.render(), dtype=np.float32)
    renderer.disable_depth_rendering()
    return rgb, depth


def contact_force_between_body_sets(
    model: mujoco.MjModel, data: mujoco.MjData, bodies_a: set, bodies_b: set
) -> float:
    total = 0.0
    buf = np.zeros(6, dtype=float)
    for ci in range(int(data.ncon)):
        c = data.contact[ci]
        b1 = int(model.geom_bodyid[int(c.geom1)])
        b2 = int(model.geom_bodyid[int(c.geom2)])
        if (b1 in bodies_a and b2 in bodies_b) or (b2 in bodies_a and b1 in bodies_b):
            mujoco.mj_contactForce(model, data, ci, buf)
            total += float(np.linalg.norm(buf[:3]))
    return total


def finger_contact_forces_on_obj(
    model: mujoco.MjModel, data: mujoco.MjData, hand_prefix: str, obj_body_ids: set
) -> Dict[str, float]:
    kw_map = {
        "TH": ("th", "thumb"),
        "FF": ("ff", "index"),
        "MF": ("mf", "middle"),
        "RF": ("rf", "ring"),
        "LF": ("lf", "pinky"),
    }
    fbids = {k: set() for k in kw_map}
    for b in range(model.nbody):
        bn = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or "").lower()
        if not bn.startswith(hand_prefix.lower()):
            continue
        for fc, kws in kw_map.items():
            if any(k in bn for k in kws):
                fbids[fc].add(b)
                break
    out = {k: 0.0 for k in kw_map}
    fbuf = np.zeros(6, dtype=float)
    for ci in range(data.ncon):
        con = data.contact[ci]
        b1, b2 = int(model.geom_bodyid[con.geom1]), int(model.geom_bodyid[con.geom2])
        for fc, bset in fbids.items():
            if (b1 in bset and b2 in obj_body_ids) or (b2 in bset and b1 in obj_body_ids):
                mujoco.mj_contactForce(model, data, ci, fbuf)
                out[fc] += abs(float(fbuf[0]))
    return {k: round(v, 2) for k, v in out.items()}


def hand_parts_forces_on_obj(
    model: mujoco.MjModel, data: mujoco.MjData, hand_prefix: str, obj_bids: set
) -> Dict[str, float]:
    out = {"TH": 0.0, "FF": 0.0, "MF": 0.0, "RF": 0.0, "LF": 0.0, "PALM": 0.0}
    buf = np.zeros(6, dtype=float)
    for ci in range(int(data.ncon)):
        c = data.contact[ci]
        b1 = int(model.geom_bodyid[int(c.geom1)])
        b2 = int(model.geom_bodyid[int(c.geom2)])
        hb = b1 if (b2 in obj_bids and b1 not in obj_bids) else (b2 if (b1 in obj_bids and b2 not in obj_bids) else -1)
        if hb < 0:
            continue
        bn = model.body(hb).name or ""
        if not bn.startswith(hand_prefix):
            continue
        mujoco.mj_contactForce(model, data, ci, buf)
        fn = float(np.linalg.norm(buf[:3]))
        u = bn.upper()
        if "TH" in u or "THUMB" in u:
            out["TH"] += fn
        elif "FF" in u or "INDEX" in u:
            out["FF"] += fn
        elif "MF" in u or "MIDDLE" in u:
            out["MF"] += fn
        elif "RF" in u or "RING" in u:
            out["RF"] += fn
        elif "LF" in u or "PINKY" in u:
            out["LF"] += fn
        elif "PALM" in u or "HAND" in u:
            out["PALM"] += fn
    return {k: round(v, 3) for k, v in out.items()}


def check_thumb_opposition(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    hand_prefix: str,
    obj_body_ids: set,
    min_th_n: float = 1.5,
    min_fg_n: float = 1.5,
    min_fingers: int = 2,
    max_dot: float = -0.35,
) -> Tuple[bool, float, float, float, int]:
    kw_map = {
        "TH": ("th", "thumb"),
        "FF": ("ff", "index"),
        "MF": ("mf", "middle"),
        "RF": ("rf", "ring"),
        "LF": ("lf", "pinky"),
    }
    fbids = {k: set() for k in kw_map}
    for b in range(model.nbody):
        bn = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or "").lower()
        if not bn.startswith(hand_prefix.lower()):
            continue
        for fc, kws in kw_map.items():
            if any(k in bn for k in kws):
                fbids[fc].add(b)
                break
    f_th = np.zeros(3, dtype=float)
    f_fg = np.zeros(3, dtype=float)
    fg_norms = {"FF": 0.0, "MF": 0.0, "RF": 0.0, "LF": 0.0}
    fbuf = np.zeros(6, dtype=float)
    for ci in range(int(data.ncon)):
        con = data.contact[ci]
        b1, b2 = int(model.geom_bodyid[con.geom1]), int(model.geom_bodyid[con.geom2])
        if (b1 in obj_body_ids) == (b2 in obj_body_ids):
            continue
        mujoco.mj_contactForce(model, data, ci, fbuf)
        f_on_g2_world = con.frame.reshape(3, 3).T @ fbuf[:3]
        if b2 in obj_body_ids:
            hb, f_on_obj = b1, f_on_g2_world
        else:
            hb, f_on_obj = b2, -f_on_g2_world
        for fc, bset in fbids.items():
            if hb in bset:
                if fc == "TH":
                    f_th += f_on_obj
                else:
                    f_fg += f_on_obj
                    fg_norms[fc] += float(np.linalg.norm(f_on_obj))
                break
    th_n = float(np.linalg.norm(f_th))
    fg_n = float(np.linalg.norm(f_fg))
    n_fg = sum(1 for v in fg_norms.values() if v >= 0.5)
    opp_dot = float(np.dot(f_th, f_fg) / (th_n * fg_n)) if (th_n >= 1e-6 and fg_n >= 1e-6) else 1.0
    ok = (th_n >= min_th_n) and (fg_n >= min_fg_n) and (n_fg >= min_fingers) and (opp_dot <= max_dot)
    return ok, opp_dot, th_n, fg_n, n_fg


def check_multifinger_opposition(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    hand_prefix: str,
    obj_body_ids: set,
    min_finger_n: float = 0.4,
    min_fingers: int = 3,
    max_dot: float = -0.35,
) -> Tuple[bool, float, int]:
    """True if >= min_fingers distinct fingers apply >= min_finger_n on the object
    and at least one pair of active fingers applies opposing forces (dot <= max_dot).
    Handles balanced 5-finger cylindrical grips (e.g. calligraphy) where individual
    fingers surround the shaft and their vector sum cancels by design."""
    kw_map = {
        "TH": ("th", "thumb"),
        "FF": ("ff", "index"),
        "MF": ("mf", "middle"),
        "RF": ("rf", "ring"),
        "LF": ("lf", "pinky"),
    }
    fbids = {k: set() for k in kw_map}
    for b in range(model.nbody):
        bn = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or "").lower()
        if not bn.startswith(hand_prefix.lower()):
            continue
        for fc, kws in kw_map.items():
            if any(k in bn for k in kws):
                fbids[fc].add(b)
                break
    f_vecs = {k: np.zeros(3, dtype=float) for k in kw_map}
    fbuf = np.zeros(6, dtype=float)
    for ci in range(int(data.ncon)):
        con = data.contact[ci]
        b1, b2 = int(model.geom_bodyid[con.geom1]), int(model.geom_bodyid[con.geom2])
        if (b1 in obj_body_ids) == (b2 in obj_body_ids):
            continue
        mujoco.mj_contactForce(model, data, ci, fbuf)
        f_on_g2_world = con.frame.reshape(3, 3).T @ fbuf[:3]
        if b2 in obj_body_ids:
            hb, f_on_obj = b1, f_on_g2_world
        else:
            hb, f_on_obj = b2, -f_on_g2_world
        for fc, bset in fbids.items():
            if hb in bset:
                f_vecs[fc] += f_on_obj
                break
    active = [(k, v, float(np.linalg.norm(v))) for k, v in f_vecs.items() if float(np.linalg.norm(v)) >= min_finger_n]
    min_dot = 1.0
    for i in range(len(active)):
        for j in range(i + 1, len(active)):
            d = float(np.dot(active[i][1], active[j][1]) / (active[i][2] * active[j][2]))
            if d < min_dot:
                min_dot = d
    return (len(active) >= min_fingers and min_dot <= max_dot), min_dot, len(active)


class DexTask:
    """Base interface for self-contained dexterous manipulation tasks."""

    task_id: str = ""
    title: str = ""
    hand_family: str = "shadow"
    robot_id: str = "shadow_right_6dof"
    robot_prefixes: Tuple[str, ...] = ("R_",)
    camera_names: Tuple[str, ...] = ("hero", "closeup", "top")
    primary_camera: str = "hero"
    max_steps: int = 500
    control_freq_hz: int = 20
    substeps: int = 10
    instruction: str = ""

    @staticmethod
    def tune_hand_servos(model: mujoco.MjModel) -> None:
        for ai in range(model.nu):
            an = model.actuator(ai).name
            if "A_b" in an or "WRJ" in an:
                continue
            if model.actuator_biastype[ai] == mujoco.mjtBias.mjBIAS_AFFINE:
                kp = float(model.actuator_gainprm[ai, 0])
                if 0.0 < kp < 5.0:
                    model.actuator_gainprm[ai, 0] = 5.5
                    model.actuator_biasprm[ai, 1] = -5.5
                    model.actuator_biasprm[ai, 2] = min(float(model.actuator_biasprm[ai, 2]), -0.26)
                    lo_f, hi_f = float(model.actuator_forcerange[ai, 0]), float(model.actuator_forcerange[ai, 1])
                    if hi_f > lo_f and hi_f < 4.5:
                        model.actuator_forcerange[ai] = [-4.5, 4.5]

    def build_spec(self) -> mujoco.MjSpec:
        raise NotImplementedError

    def init_sim(self, model: mujoco.MjModel, data: mujoco.MjData) -> Dict[str, Any]:
        raise NotImplementedError

    def update_tracker(self, model: mujoco.MjModel, data: mujoco.MjData, tracker: Dict[str, Any]) -> None:
        return None

    def check_success(self, model: mujoco.MjModel, data: mujoco.MjData, tracker: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
        raise NotImplementedError


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.parent / f".{path.name}.{uuid.uuid4().hex[:8]}.tmp"
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_png(path: Path, rgb: np.ndarray) -> None:
    tmp = path.parent / f".{path.name}.{uuid.uuid4().hex[:8]}.tmp"
    Image.fromarray(np.ascontiguousarray(rgb, dtype=np.uint8), mode="RGB").save(tmp, format="PNG", compress_level=1)
    os.replace(tmp, path)


def _atomic_write_npy(path: Path, arr: np.ndarray) -> None:
    tmp = path.parent / f".{path.name}.{uuid.uuid4().hex[:8]}.tmp"
    with tmp.open("wb") as f:
        np.save(f, np.ascontiguousarray(arr, dtype=np.float32))
    os.replace(tmp, path)


def write_perception_snapshot(
    obs: Dict[str, Any], workspace_dir: Path, *, done: bool = False, write_cameras: bool = True
) -> Dict[str, Any]:
    ext_dir = workspace_dir / "perception" / "exteroception"
    pro_dir = workspace_dir / "perception" / "proprioception"
    ext_dir.mkdir(parents=True, exist_ok=True)
    pro_dir.mkdir(parents=True, exist_ok=True)

    cams_manifest: Dict[str, Any] = {}
    if write_cameras and obs.get("cameras"):
        for cname, cdict in obs["cameras"].items():
            safe = cname.replace("/", "_")
            rgb = cdict.get("rgb")
            depth = cdict.get("depth")
            entry: Dict[str, Any] = {
                "K": np.asarray(cdict["K"], dtype=np.float64).tolist(),
                "T_wc": np.asarray(cdict["T_wc"], dtype=np.float64).tolist(),
                "camera_name": cname,
            }
            if rgb is not None:
                rgb_rel = f"perception/exteroception/{safe}_rgb.png"
                _atomic_write_png(workspace_dir / rgb_rel, rgb)
                entry["rgb_relpath"] = rgb_rel
                entry["resolution"] = [int(rgb.shape[0]), int(rgb.shape[1])]
            if depth is not None:
                dep_rel = f"perception/exteroception/{safe}_depth.npy"
                _atomic_write_npy(workspace_dir / dep_rel, depth)
                entry["depth_relpath"] = dep_rel
            cams_manifest[cname] = entry
        _atomic_write_text(
            ext_dir / "cameras.json",
            json.dumps({"step_index": int(obs["step_index"]), "cameras": cams_manifest}, indent=2) + "\n",
        )

    manifest = {
        "step_index": int(obs["step_index"]),
        "max_steps": int(obs["max_steps"]),
        "done": bool(done),
        "cameras": cams_manifest,
        "proprio": obs.get("proprio", {}),
    }
    _atomic_write_text(
        pro_dir / "state.json",
        json.dumps(
            {
                "step_index": manifest["step_index"],
                "max_steps": manifest["max_steps"],
                "done": manifest["done"],
                "proprio": manifest["proprio"],
            },
            indent=2,
        ) + "\n",
    )
    return manifest


class SimpleVideoRecorder:
    """Lightweight 24fps H.264 MP4 recorder capturing the hero camera on every control step."""

    def __init__(self, model: mujoco.MjModel, cam_name: str = "hero", width: int = 640, height: int = 480, fps: int = 24) -> None:
        self.cam_name = cam_name
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.renderer = mujoco.Renderer(model, height=self.height, width=self.width)
        self.frames: List[np.ndarray] = []

    def capture(self, data: mujoco.MjData) -> None:
        self.renderer.update_scene(data, camera=self.cam_name)
        self.frames.append(np.ascontiguousarray(self.renderer.render(), dtype=np.uint8))

    def save(self, out_path: Path) -> Path:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.frames:
            return out_path
        cmd = [
            "ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{self.width}x{self.height}", "-r", str(self.fps), "-i", "-",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart",
            str(out_path), "-loglevel", "error",
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        assert proc.stdin is not None
        for fr in self.frames:
            proc.stdin.write(fr.tobytes())
        proc.stdin.close()
        proc.wait()
        return out_path

    def close(self) -> None:
        try:
            self.renderer.close()
        except Exception:
            pass


class DexEpisodeEvaluator:
    """Zero-Oracle MuJoCo evaluator exposing strictly robot proprioception + RGB-D."""

    def __init__(self, task: DexTask, img_w: int = 384, img_h: int = 288) -> None:
        self.task = task
        self.img_w = int(img_w)
        self.img_h = int(img_h)
        self.spec = task.build_spec()
        self.model = self.spec.compile()
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height=self.img_h, width=self.img_w)

        self.tracker = task.init_sim(self.model, self.data)
        self._steps = 0
        self._terminated_reason: Optional[str] = None
        self._success = False
        self._final_metrics: Dict[str, Any] = {}
        self._agent_summary = ""

        self.ro_meta = export_dex_robot_only_xml(
            self.model, robot_prefixes=task.robot_prefixes, model_name=f"{task.robot_id}_robot_only"
        )
        self._robot_joint_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn)
            for jn in self.ro_meta["joints"]
            if mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn) >= 0
        ]
        self._robot_site_names = [
            sn for sn in self.ro_meta["sites"]
            if any(k in sn for k in ("tip_", "palm_center", "pad_site"))
        ]

        act_names = [self.model.actuator(i).name for i in range(int(self.model.nu))]
        act_low = [round(float(self.model.actuator_ctrlrange[i, 0]), 5) for i in range(int(self.model.nu))]
        act_high = [round(float(self.model.actuator_ctrlrange[i, 1]), 5) for i in range(int(self.model.nu))]
        has_wrist_base = any(n.endswith(("A_bx", "A_by", "A_bz")) for n in act_names)
        is_bimanual = len(tuple(task.robot_prefixes)) >= 2
        controller_name = (
            "JOINT_POSITION"
            if not has_wrist_base
            else ("BIMANUAL_JOINT_POSITION_WITH_BASE_POSE" if is_bimanual else "JOINT_POSITION_WITH_BASE_POSE")
        )
        self.robot_spec: Dict[str, Any] = {
            "benchmark": "roboharness_dex_v1",
            "robot_name": task.robot_id,
            "hand_family": task.hand_family,
            "has_wrist_base": bool(has_wrist_base),
            "is_bimanual": bool(is_bimanual),
            "controller": controller_name,
            "control_freq_hz": int(task.control_freq_hz),
            "substeps": int(task.substeps),
            "timestep_s": float(self.model.opt.timestep),
            "action_dim": int(self.model.nu),
            "action_names": act_names,
            "action_low": act_low,
            "action_high": act_high,
            "cameras": list(task.camera_names),
            "primary_camera": task.primary_camera,
            "max_steps": int(task.max_steps),
            "key_sites": list(self._robot_site_names),
        }
        self.language_instruction = task.instruction

    def get_proprio(self) -> Dict[str, Any]:
        qpos_map, qvel_map, qpos_vec = {}, {}, []
        for jid in self._robot_joint_ids:
            jn = self.model.joint(jid).name
            qv = round(float(self.data.qpos[int(self.model.jnt_qposadr[jid])]), 5)
            qpos_map[jn] = qv
            qpos_vec.append(qv)
            qvel_map[jn] = round(float(self.data.qvel[int(self.model.jnt_dofadr[jid])]), 5)
        sites_world = {}
        for sn in self._robot_site_names:
            sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, sn)
            if sid >= 0:
                sites_world[sn] = [round(float(v), 5) for v in self.data.site_xpos[sid]]
        return {
            "ctrl": [round(float(v), 5) for v in self.data.ctrl],
            "qpos": qpos_vec,
            "joint_pos": qpos_map,
            "joint_vel": qvel_map,
            "sites_world": sites_world,
        }

    def get_agent_obs(self, *, capture: bool = True) -> Dict[str, Any]:
        cams: Dict[str, Any] = {}
        if capture:
            for cname in self.task.camera_names:
                if mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, cname) < 0:
                    continue
                rgb, depth = render_cam_rgbd(self.renderer, self.data, cname)
                K, T_wc = get_camera_K_Twc(self.model, self.data, cname, self.img_w, self.img_h)
                cams[cname] = {"camera_name": cname, "rgb": rgb, "depth": depth, "K": K, "T_wc": T_wc}
        return {
            "step_index": int(self._steps),
            "max_steps": int(self.task.max_steps),
            "cameras": cams,
            "proprio": self.get_proprio(),
        }

    def _agent_step(self, action: Sequence[float], *, capture: bool = True) -> Tuple[Dict[str, Any], bool]:
        if self._terminated_reason:
            return self.get_agent_obs(capture=capture), True
        arr = np.asarray(action, dtype=np.float64).reshape(-1)
        if arr.shape[0] != int(self.model.nu):
            raise ValueError(f"Expected action dim {self.model.nu}, got {arr.shape[0]}")
        lo, hi = self.model.actuator_ctrlrange[:, 0], self.model.actuator_ctrlrange[:, 1]
        self.data.ctrl[:] = np.clip(arr, lo, hi)
        for _ in range(int(self.task.substeps)):
            mujoco.mj_step(self.model, self.data)
            if hasattr(self.task, "_apply_thread_coupling"):
                self.task._apply_thread_coupling(self.model, self.data)
        self.task.update_tracker(self.model, self.data, self.tracker)
        self._steps += 1

        ok, metrics = self.task.check_success(self.model, self.data, self.tracker)
        self._final_metrics = metrics
        if ok:
            self._success = True
            self._terminated_reason = "success"
        elif self._steps >= int(self.task.max_steps):
            self._terminated_reason = "max_steps"

        done = bool(self._terminated_reason)
        return self.get_agent_obs(capture=bool(capture or done)), done

    def _mark_agent_finished(self, summary: str = "") -> None:
        self._agent_summary = str(summary)
        ok, metrics = self.task.check_success(self.model, self.data, self.tracker)
        self._final_metrics = metrics
        if ok:
            self._success = True
        if not self._terminated_reason:
            self._terminated_reason = "agent_finish"

    def close(self) -> None:
        try:
            self.renderer.close()
        except Exception:
            pass
