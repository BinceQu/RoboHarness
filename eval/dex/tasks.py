"""Registry of ONLY the 5 flagship dexterous tasks (3 ShadowHand + 2 SharpaWave).

Resolves simulator assets portably via `ROBOCODER_ROOT` (or sibling `../RoboCoder`)
so RoboHarness never hardcodes machine-specific `/mnt` or `/home` paths.
"""
from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class FlagshipTaskEntry:
    task_id: str
    harness: str
    hand_family: str
    action_dim: int
    prompt_relpath: str
    backend_task_id: str
    summary: str


FLAGSHIP_TASKS: Dict[str, FlagshipTaskEntry] = {
    "robopianist_fur_elise": FlagshipTaskEntry(
        task_id="robopianist_fur_elise",
        harness="ShadowHand",
        hand_family="shadow",
        action_dim=52,
        prompt_relpath="prompt/ShadowHand/robopianist_fur_elise.txt",
        backend_task_id="flagship_01_robopianist",
        summary="Dual 26-DoF Shadow Hands playing Beethoven's Fur Elise on an 88-key hinged concert grand piano.",
    ),
    "calligraphy_brush_yong": FlagshipTaskEntry(
        task_id="calligraphy_brush_yong",
        harness="ShadowHand",
        hand_family="shadow",
        action_dim=26,
        prompt_relpath="prompt/ShadowHand/calligraphy_brush_yong.txt",
        backend_task_id="dex_L3_07_calligraphy_brush_yong",
        summary="Single 26-DoF Shadow Hand writing 5-stroke calligraphy 'Yong' on thin Xuan paper with vertical brush (< 3 deg).",
    ),
    "table_edge_card_slide_pinch": FlagshipTaskEntry(
        task_id="table_edge_card_slide_pinch",
        harness="ShadowHand",
        hand_family="shadow",
        action_dim=26,
        prompt_relpath="prompt/ShadowHand/table_edge_card_slide_pinch.txt",
        backend_task_id="dex_L2_02_table_edge_card_slide_pinch",
        summary="Single 26-DoF Shadow Hand sliding a flat EMV bank card over the table edge and thumb-index pinching it.",
    ),
    "single_hand_bottle_unscrew": FlagshipTaskEntry(
        task_id="single_hand_bottle_unscrew",
        harness="SharpaWave",
        hand_family="sharpa_wave",
        action_dim=28,
        prompt_relpath="prompt/SharpaWave/single_hand_bottle_unscrew.txt",
        backend_task_id="dex_L3_01_single_hand_bottle_unscrew",
        summary="Single 28-DoF Sharpa Wave hand bracing a threaded mineral-water bottle and unscrewing its cap >= 1000 deg.",
    ),
    "inhand_baoding_walnuts": FlagshipTaskEntry(
        task_id="inhand_baoding_walnuts",
        harness="SharpaWave",
        hand_family="sharpa_wave",
        action_dim=22,
        prompt_relpath="prompt/SharpaWave/inhand_baoding_walnuts.txt",
        backend_task_id="dex_L2_03_inhand_baoding_walnuts",
        summary="Fixed palm-up 22-DoF Sharpa Wave hand rotating two 46 mm wenwan walnuts >= 1080 deg with zero wrist motion.",
    ),
}


def list_flagship_tasks() -> List[Dict[str, Any]]:
    return [
        {
            "task_id": e.task_id,
            "harness": e.harness,
            "hand_family": e.hand_family,
            "action_dim": e.action_dim,
            "prompt_relpath": e.prompt_relpath,
            "summary": e.summary,
        }
        for e in FLAGSHIP_TASKS.values()
    ]


def get_task_spec(task_id: str) -> FlagshipTaskEntry:
    if task_id not in FLAGSHIP_TASKS:
        raise KeyError(f"Unknown flagship task {task_id!r}. Valid: {sorted(FLAGSHIP_TASKS)}")
    return FLAGSHIP_TASKS[task_id]


def resolve_robocoder_root() -> Path:
    env_root = os.environ.get("ROBOCODER_ROOT")
    candidates: List[Path] = []
    if env_root:
        candidates.append(Path(env_root).expanduser().resolve())
    candidates.append((REPO_ROOT.parent / "RoboCoder").resolve())
    for cand in candidates:
        if (cand / "factory_v4" / "dex_curriculum_v1").is_dir():
            return cand
    raise RuntimeError(
        "Could not locate simulation backend `factory_v4/dex_curriculum_v1`. "
        "Set `ROBOCODER_ROOT=/path/to/RoboCoder` before launching live MuJoCo episodes."
    )


def _ensure_backend_paths() -> Path:
    root = resolve_robocoder_root()
    for rel in (
        "factory_v4/dex_curriculum_v1",
        "factory_v4/dex_suite",
        "factory_v4/shadow_dex_demos",
    ):
        p = str(root / rel)
        if p not in sys.path:
            sys.path.insert(0, p)
    return root


def _build_robopianist_task():
    """Wrap the 88-key dual-ShadowHand RoboPianist scene into the zero-oracle DexTask protocol."""
    _ensure_backend_paths()
    import mujoco
    import numpy as np
    from dex_task_base import DexTask, add_lookat_camera
    import flagship_01_robopianist as rp

    FUR_ELISE_TARGET_NOTES = [
        "E5", "Ds5", "B4", "D5", "C5", "A4", "C4", "E4", "Gs4",
        "A2", "E3", "A3", "E2", "Gs3",
    ]
    BLACK_TARGET_NOTES = {"Ds5", "Gs3", "Gs4"}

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
            prompt_path = REPO_ROOT / FLAGSHIP_TASKS["robopianist_fur_elise"].prompt_relpath
            self.instruction = prompt_path.read_text(encoding="utf-8").strip()
            self._layout: Dict[str, Dict[str, Any]] = {}

        def build_spec(self) -> mujoco.MjSpec:
            spec = rp.make_base_spec("robopianist_fur_elise", timestep=0.002, studio_floor=True)
            spec.visual.headlight.diffuse = [0.65, 0.65, 0.68]
            spec.visual.headlight.ambient = [0.30, 0.30, 0.32]

            layout, half_span = rp.build_88key_layout()
            self._layout = layout

            spec.worldbody.add_geom(
                name="piano_stand",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[0.42, 0.0, (rp.TABLE_Z - 0.010) * 0.5],
                size=[0.13, half_span + 0.03, (rp.TABLE_Z - 0.010) * 0.5],
                rgba=[0.10, 0.10, 0.12, 1.0],
                condim=4,
            )
            spec.worldbody.add_geom(
                name="piano_keybed",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[0.365, 0.0, rp.TABLE_Z - 0.004],
                size=[0.09, half_span + 0.02, 0.004],
                rgba=[0.15, 0.14, 0.15, 1.0],
                condim=4,
            )
            spec.worldbody.add_geom(
                name="piano_backboard",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[0.495, 0.0, rp.TABLE_Z + 0.055],
                size=[0.030, half_span + 0.03, 0.055],
                rgba=[0.07, 0.07, 0.09, 1.0],
                condim=4,
            )
            spec.worldbody.add_geom(
                name="piano_felt_strip",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[rp.HINGE_X + 0.006, 0.0, rp.KEY_TOP_Z + 0.004],
                size=[0.005, half_span + 0.005, 0.004],
                rgba=[0.68, 0.10, 0.14, 1.0],
                contype=0,
                conaffinity=0,
            )
            for sy in (-1.0, 1.0):
                spec.worldbody.add_geom(
                    name=f"piano_cheek_{'L' if sy > 0 else 'R'}",
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=[0.38, sy * (half_span + 0.018), rp.TABLE_Z + 0.032],
                    size=[0.095, 0.015, 0.032],
                    rgba=[0.08, 0.08, 0.10, 1.0],
                    condim=4,
                )

            for kname, info in layout.items():
                kb = spec.worldbody.add_body(
                    name=f"key_{kname}",
                    pos=[rp.HINGE_X, info["y"], rp.KEY_TOP_Z + (0.0085 if info["is_black"] else -0.009)],
                )
                kb.add_joint(
                    name=f"j_key_{kname}",
                    type=mujoco.mjtJoint.mjJNT_HINGE,
                    axis=[0, -1, 0],
                    range=[0.0, 0.135 if info["is_black"] else 0.145],
                    limited=mujoco.mjtLimited.mjLIMITED_TRUE,
                    stiffness=0.58,
                    damping=0.022,
                    springref=-0.055,
                    armature=0.0006,
                )
                if info["is_black"]:
                    kb.add_geom(
                        name=f"g_key_{kname}",
                        type=mujoco.mjtGeom.mjGEOM_BOX,
                        pos=[-rp.BLACK_LEN * 0.5, 0.0, 0.0],
                        size=[rp.BLACK_LEN * 0.5, rp.BLACK_WIDTH * 0.5, 0.0075],
                        mass=0.009,
                        rgba=info["base_rgba"].tolist(),
                        contype=2,
                        conaffinity=1,
                        condim=4,
                        friction=[0.45, 0.01, 0.003],
                    )
                else:
                    kb.add_geom(
                        name=f"g_key_{kname}",
                        type=mujoco.mjtGeom.mjGEOM_BOX,
                        pos=[-rp.WHITE_LEN * 0.5, 0.0, 0.0],
                        size=[rp.WHITE_LEN * 0.5, rp.WHITE_WIDTH * 0.5, 0.009],
                        mass=0.014,
                        rgba=info["base_rgba"].tolist(),
                        contype=2,
                        conaffinity=1,
                        condim=4,
                        friction=[0.45, 0.01, 0.003],
                    )

            rp.attach_shadow_hand(
                spec,
                side="left",
                prefix="L_",
                base_pos=(-0.050, 0.250, rp.KEY_TOP_Z + 0.056),
                base_euler=(math.pi, 0.0, 0.0),
                movable_base=True,
                base_xyz_range=(0.20, 0.45, 0.16),
                high_friction=True,
            )
            rp.attach_shadow_hand(
                spec,
                side="right",
                prefix="R_",
                base_pos=(-0.050, -0.115, rp.KEY_TOP_Z + 0.056),
                base_euler=(math.pi, 0.0, 0.0),
                movable_base=True,
                base_xyz_range=(0.20, 0.45, 0.16),
                high_friction=True,
            )

            add_lookat_camera(spec, "hero", pos=(-0.11, 0.02, rp.KEY_TOP_Z + 0.46), target=(0.35, 0.02, rp.KEY_TOP_Z + 0.01), fovy=44.0)
            add_lookat_camera(spec, "top", pos=(0.30, 0.02, rp.KEY_TOP_Z + 0.72), target=(0.34, 0.02, rp.KEY_TOP_Z), fovy=48.0)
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

            key_qadr: Dict[str, int] = {}
            key_gid: Dict[str, int] = {}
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
            }
            return self._tracker_ref

        def _apply_thread_coupling(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
            tr = getattr(self, "_tracker_ref", None)
            if not tr:
                return
            for kn, qadr in tr["key_qadr"].items():
                q = float(data.qpos[qadr])
                if q > tr["key_max_q"][kn]:
                    tr["key_max_q"][kn] = q
                if (not tr["key_active"][kn]) and q >= 0.044:
                    tr["key_active"][kn] = True
                    tr["onset_notes"].append(kn)
                elif tr["key_active"][kn] and q <= 0.020:
                    tr["key_active"][kn] = False
                gid = tr["key_gid"][kn]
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
            target_hits = [kn for kn in FUR_ELISE_TARGET_NOTES if kn in hit_set]
            black_hits = [kn for kn in BLACK_TARGET_NOTES if kn in hit_set]
            left_hits = [kn for kn in hit_set if self._layout[kn]["midi"] < 60]
            right_hits = [kn for kn in hit_set if self._layout[kn]["midi"] >= 60]
            stuck_keys = [kn for kn, qadr in tracker["key_qadr"].items() if float(data.qpos[qadr]) >= 0.030]
            ok = (
                len(target_hits) >= 10
                and len(black_hits) >= 2
                and len(tracker["onset_notes"]) >= 24
                and len(left_hits) >= 2
                and len(right_hits) >= 6
                and len(stuck_keys) == 0
            )
            return bool(ok), {
                "target_unique_hits": len(target_hits),
                "target_unique_total": len(FUR_ELISE_TARGET_NOTES),
                "black_hits": len(black_hits),
                "onset_count": len(tracker["onset_notes"]),
                "left_hand_hits": len(left_hits),
                "right_hand_hits": len(right_hits),
                "stuck_keys": len(stuck_keys),
            }

    return RoboPianistFurEliseTask()


def load_backend_task(task_id: str):
    """Instantiate the MuJoCo `DexTask` object for one of the 5 flagship tasks."""
    entry = get_task_spec(task_id)
    if task_id == "robopianist_fur_elise":
        return _build_robopianist_task()
    _ensure_backend_paths()
    from stage_levelA_workspaces import CURRICULUM_REGISTRY

    task = CURRICULUM_REGISTRY[entry.backend_task_id]()
    # Align public instruction with RoboHarness prompt file
    prompt_path = REPO_ROOT / entry.prompt_relpath
    if prompt_path.is_file():
        task.instruction = prompt_path.read_text(encoding="utf-8").strip()
    return task
