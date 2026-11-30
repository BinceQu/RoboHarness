"""Load a new layout into ONE env of a running RoboDojo EvalEnv (same rigid object set); the others keep running.

The replacement's objects, robot, episode flags and reward state are reset. Stability validation uses
private episode flags so running neighbors cannot be ended by an initial-layout check. Settling still
advances shared physics and can move neighboring objects; this is not physics isolation.
reload_env_scene respawns rigid objects here (scene manager device is not CUDA); articulations are pooled and the layout
manager renumbers inst names on every load, so only articulation-free layouts can be loaded (simulate.want_refill).

DLSS keeps a temporal history: a teleported object leaves a semi-transparent ghost at its old place in every
later frame of a static camera (120 renders did not clear it; re-creating render products hung Kit). Moving the
env's cameras 100 m away for a few renders and back (a camera cut) clears it in 0.3 s without touching any other
env or render setting.
"""
from copy import deepcopy

import torch

from env.robot_manager.control_manager import ControlSeq
# Kit can replace sys.path after startup. Load this sibling by its exact path.
import importlib.util as _importlib_util
from pathlib import Path as _Path
_stability_spec = _importlib_util.spec_from_file_location(
    '_rdlive_refill_stability', _Path(__file__).with_name('refill_stability.py'))
_stability_module = _importlib_util.module_from_spec(_stability_spec)
_stability_spec.loader.exec_module(_stability_module)
check_refill_layout_stability = _stability_module.check_refill_layout_stability

PER_ENV_LISTS = ('check_list', 'final_check_list', 'query_list', 'trigger_check_list', 'trigger_query_list',
                 'score_list', 'score_achieved', 'score_meta', 'score_trigger_meta', 'final_score_list',
                 'final_score_achieved', 'final_score_meta', 'score_completed_count', 'final_score_completed_count')


class ObjectSetMismatch(RuntimeError):
    pass


def refill(env, idx, layout_id):
    """Load layout_id into env idx only; returns False if the new scene fails the stability check.
    Raises ObjectSetMismatch if the layout's rigid set differs (the env is then unusable: callers end the slot)."""
    sm, lm, rm, rw = env.scene_manager, env.scene_manager.layout_manager, env.robot_manager, env.reward_manager
    info = env.seed_manager.get_seed_scene_info(layout_id)
    pooled = set(sm._rigid_and_dynamic_objects[idx]) | set(sm._articulation_objects[idx])
    env._abort_video_writers([idx])
    env.env_seeds[idx] = layout_id
    lm.set_saved_layout(idx, info)
    sm.update_env_seeds(env.env_seeds)
    sm._set_env_seed(idx)
    sm.reload_env_scene(idx)  # new config; lights/ground/room/table, geometry respawn; rigid/art pooled -> offscreen
    for obj in sm.pending_initialization:
        obj.initialize()
    sm.pending_initialization.clear()
    cfg = sm.config[f'env{idx}']
    for typ, coll in (('Rigid', sm._rigid_and_dynamic_objects[idx]), ('Dynamic', sm._rigid_and_dynamic_objects[idx]),
                      ('Articulation', sm._articulation_objects[idx])):
        for cat, insts in (cfg.get(typ) or {}).items():
            if sm.is_global_config_key(cat):
                continue
            for inst in insts:
                name = inst['inst_name']
                if name not in coll:
                    raise ObjectSetMismatch(f'{name} not in the pooled set {sorted(pooled)}')
                obj = coll[name]
                obj.default_pos = tuple(inst.get('default_pos', obj.default_pos))
                obj.default_ori = tuple(inst.get('default_ori', obj.default_ori))
    sm.sim.sim_step()
    sm.apply_saved_poses([idx])  # 40 global physics steps; other envs hold their joint targets
    ids = torch.tensor([idx], device=sm.device, dtype=torch.int32)
    for key in rm.robot_key:
        pos = key.data.default_joint_pos[idx:idx + 1].clone(); vel = key.data.default_joint_vel[idx:idx + 1].clone()
        key.write_joint_state_to_sim(pos, vel, env_ids=ids)
        key.set_joint_position_target(pos, env_ids=ids)
        key.set_joint_velocity_target(vel, env_ids=ids)
    rm.control_manager.control_queue[idx] = ControlSeq()
    keep_prev = deepcopy(rm.control_manager.prev_control)
    rm.control_manager.prev_control[idx] = {}
    for _ in range(100):
        env.sim_step(render=False)
    rm.set_robot_init_state()  # recomputes prev_control for all envs from current joints
    for j in range(env.num_envs):
        if j != idx:
            rm.control_manager.prev_control[j] = keep_prev[j]
    for robot in rm.robot_list:
        rm.robot_origin_endpose[idx][robot.arm_name] = deepcopy(rm.get_delta_endpose(robot)[idx])
    _ok, unstable = check_refill_layout_stability(env, idx)
    print(f'[refill] stability slot {idx}: stable={_ok}, unstable={unstable}; episode flags restored', flush=True)
    env.success[idx] = True; env.end_flag[idx] = False; env.take_action_cnt[idx] = 0
    env.unstable_envs.discard(idx)
    snap = {a: deepcopy(getattr(rw, a)) for a in PER_ENV_LISTS if hasattr(rw, a)}
    for a in snap:
        cur = getattr(rw, a)
        cur[idx] = 0 if a.endswith('_count') else (
            {'mode': None, 'gradient': []} if a.endswith('_meta') and a != 'score_trigger_meta' else
            (None if a == 'score_trigger_meta' else []))
    rw._gated_score_lst = None
    env.run_reward()
    for a, s in snap.items():
        cur = getattr(rw, a)
        for j in range(env.num_envs):
            if j != idx:
                cur[j] = s[j]
    fp = rw.func_parser
    fp.pre_state[idx] = {}; fp.robot_origin_endpose[idx] = {}; fp.joint_ratio_transition_state[idx] = {}
    saved = [deepcopy(fp.pre_state[j]) for j in range(env.num_envs)], [deepcopy(fp.robot_origin_endpose[j]) for j in range(env.num_envs)]
    fp.init_state()
    for j in range(env.num_envs):
        if j != idx:
            fp.pre_state[j] = saved[0][j]; fp.robot_origin_endpose[j] = saved[1][j]
    if hasattr(env, 'get_score'):
        env.get_score()
    if int(idx) in {int(u) for u in unstable}:
        env.unstable_envs.add(idx)
        return False
    return True


def camera_cut(env, idx, frames_away=3, frames_back=3):
    """Clear the DLSS history of env idx (see module doc); other envs' cameras are not moved."""
    saved = []
    for cam in env.camera_manager.cameras_xform[idx]:
        pos, ori = cam.get_local_pose()
        saved.append((cam, pos, ori))
        far = pos.clone() if hasattr(pos, 'clone') else pos.copy()
        far[2] = far[2] + 100.0
        cam.set_local_pose(far, ori)
    for _ in range(frames_away):
        env.render()
    for cam, pos, ori in saved:
        cam.set_local_pose(pos, ori)
    for _ in range(frames_back):
        env.render()
