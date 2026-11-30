from __future__ import annotations

import math
from typing import Any

import numpy as np

from tools.close_gripper import close_gripper
from tools.util.geometry import finite_vector
from tools.util.motion_common import _head_snapshot, _set_result
from tools.util.v2_macros import HAND_ABOVE_GRASP_M, TABLE_Z, ik_reach, servo_to, stage_report


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f'{name} must be a finite number')
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f'{name} must be a finite number')
    return out


def _side_grasp_poses(center: np.ndarray, direction: np.ndarray, distance: float,
                      approach_lift: float, lift: float):
    direction = np.asarray([direction[0], direction[1], 0.], dtype=float)
    direction /= np.linalg.norm(direction)
    # Local X = horizontal fingers. Local Y = horizontal jaw-closing axis.
    yaw = math.atan2(direction[1], direction[0])
    quat = np.array([math.cos(yaw/2), 0., 0., math.sin(yaw/2)])
    grasp = np.r_[center - HAND_ABOVE_GRASP_M * direction, quat]
    pre = grasp.copy()
    pre[:3] -= distance * direction
    above = pre.copy()
    above[2] += approach_lift
    lifted = grasp.copy()
    lifted[2] += lift
    return [('above_pregrasp', above), ('pregrasp', pre), ('grasp', grasp), ('lift', lifted)]


def side_grasp_container(ctx, arm: str, center_world: list, radius_m: float,
                         image_id: str, session_id: str, approach_xy: list | None = None,
                         approach_distance_m: float = 0.10, approach_lift_m: float = 0.10,
                         lift_m: float = 0.07, max_steps: int = 180, mode: str = 'plan'):
    """Side-grasp an upright cylindrical container after measuring its body center.

    center_world is the center of the body at the intended grasp height, in world
    XYZ metres (not a visible surface click). Estimate it from the current head
    RGB-D frame. radius_m is the body's maximum radius at that height. approach_xy
    points from the hand toward the container; its default [0,1] is front to back.
    Start with an open, empty hand above the table. The default mode plans only.

    Execute approaches horizontally with horizontal jaws, closes, then lifts.
    Check the next head/wrist frame to confirm that the container rose. Endpoint
    IK, estimated tabletop clearance and a blocked gripper do not certify contact
    or collision-free paths; inspect the scene and all waypoints before execution.
    """
    stages = []
    used = 0
    try:
        if arm not in ('left', 'right'):
            raise ValueError('arm must be left or right')
        if mode not in ('plan', 'execute'):
            raise ValueError('mode must be plan or execute')
        if not str(session_id).strip() or not str(image_id).strip():
            raise ValueError('session_id and fresh head image_id are required')
        capture = _head_snapshot(ctx, {'session_id': session_id, 'image_id': image_id})
        if int(capture.sequence) != int(ctx.world._official_adapter.status()['sequence']):
            raise ValueError('head image is stale; capture and remeasure the container')
        center = finite_vector(center_world, 3, 'center_world')
        direction = finite_vector(approach_xy if approach_xy is not None else [0., 1.], 2, 'approach_xy')
        if float(np.linalg.norm(direction)) < 1e-6:
            raise ValueError('approach_xy must be nonzero')
        radius = _number(radius_m, 'radius_m')
        distance = _number(approach_distance_m, 'approach_distance_m')
        approach_lift = _number(approach_lift_m, 'approach_lift_m')
        lift = _number(lift_m, 'lift_m')
        if not .01 <= radius <= .04:
            raise ValueError('body radius must be 0.01..0.04 m for the X5 open gripper')
        if not radius + .055 <= distance <= .25:
            raise ValueError('approach distance must clear the estimated body and fingertips')
        if not .06 <= approach_lift <= .25 or not .03 <= lift <= .20:
            raise ValueError('approach_lift_m must be 0.06..0.25 and lift_m 0.03..0.20')
        if center[2] < TABLE_Z + .035:
            raise ValueError('grasp center is too close to the tabletop for a horizontal hand')
        if isinstance(max_steps, bool) or int(max_steps) != float(max_steps) or not 60 <= int(max_steps) <= 400:
            raise ValueError('max_steps must be an integer in 60..400')
        max_steps = int(max_steps)
        if float(ctx.world.gripper_qpos_list(arm)[0]) < .95:
            raise ValueError('open the empty gripper before planning a side grasp')
        poses = _side_grasp_poses(center, direction, distance, approach_lift, lift)
        current = finite_vector(ctx.world.eef_pose_list(arm), 7, 'current hand pose')
        if current[2] < TABLE_Z + .10:
            raise ValueError('raise the empty hand above the table before side-grasp planning')
        checks = [{'stage': name, **ik_reach(ctx, arm, pose)} for name, pose in poses]
        public_plan = {'arm': arm, 'body_center_m': np.round(center, 4).tolist(),
                       'radius_m': radius, 'waypoints': [
                           {'stage': name, 'hand_pose': np.round(pose, 4).tolist()}
                           for name, pose in poses], 'ik_checks': checks}
        if not all(check['reachable'] for check in checks):
            _set_result(ctx, 'side_grasp_container', {'ok': False, 'error': 'at least one waypoint is unreachable',
                                                       'plan': public_plan, 'action_steps': 0})
            yield ctx.world.hold_action()
            return
        if mode == 'plan':
            _set_result(ctx, 'side_grasp_container', {'ok': True, 'mode': mode, 'plan': public_plan,
                        'action_steps': 0, 'warning': 'IK checks endpoints only; inspect the path and object size.'})
            yield ctx.world.hold_action()
            return
    except (TypeError, ValueError, KeyError) as exc:
        _set_result(ctx, 'side_grasp_container', {'ok': False, 'error': str(exc), 'action_steps': 0})
        yield ctx.world.hold_action()
        return

    def fail(error):
        _set_result(ctx, 'side_grasp_container', {'ok': False, 'error': error, 'action_steps': used,
                    'arm': arm, 'plan': public_plan, 'stages': stages, 'object_lift_verified': False})

    for name, pose in poses[:3]:
        if used >= max_steps - 35:
            fail('insufficient action budget before closing; inspect the current hand pose')
            yield ctx.world.hold_action()
            return
        before = np.asarray(ctx.world.eef_pose_list(arm), dtype=float)
        tracking = yield from servo_to(ctx, arm, pose, max_steps=min(60, max_steps-used-35),
                                       pos_tol=.004, ori_tol_deg=3.,
                                       speed='free' if name == 'above_pregrasp' else 'precise')
        used += int(tracking['action_steps'])
        stages.append(stage_report(name, tracking, before, ctx, arm))
        reached = float(np.linalg.norm(np.asarray(ctx.world.eef_pose_list(arm), dtype=float)[:3] - pose[:3]))
        # 11-07 liquid: a pregrasp 37 cm in front of the shoulder reported joint_tracking_blocked 5 mm from its
        # goal; the grasp then worked. Judge the approach by where the hand is.
        if not tracking.get('converged') and reached > .006:
            fail(f'{name} stopped {reached * 100:.1f} cm from its goal ({tracking["stop_reason"]}); inspect before retrying')
            yield ctx.world.hold_action()
            return
    yield from close_gripper(ctx, arm=arm)
    closed = dict(ctx.result or {})
    used += int(closed.get('action_steps', 0))
    aperture = float(ctx.world.gripper_qpos_list(arm)[0])
    stages.append({'stage': 'close', 'steps': int(closed.get('action_steps', 0)),
                   'gripper_qpos_after': aperture, 'holding_status': closed.get('holding_status')})
    if not closed.get('holding') or aperture <= .01:
        fail('the gripper did not report a blocked close; inspect before lifting')
        yield ctx.world.hold_action()
        return
    before = np.asarray(ctx.world.eef_pose_list(arm), dtype=float)
    tracking = yield from servo_to(ctx, arm, poses[3][1], max_steps=max(1, min(60, max_steps-used)),
                                   pos_tol=.005, ori_tol_deg=3., speed='hold', abort_if_dropped=True)
    used += int(tracking['action_steps'])
    stages.append(stage_report('lift', tracking, before, ctx, arm))
    now = float(ctx.world.gripper_qpos_list(arm)[0])
    if not tracking.get('converged') or now < aperture - .02 or now <= .01:
        fail('lift did not converge or the aperture changed; inspect for a missed/slipped grasp')
        yield ctx.world.hold_action()
        return
    _set_result(ctx, 'side_grasp_container', {'ok': True, 'arm': arm, 'action_steps': used,
                'stages': stages, 'gripper_qpos_before_lift': aperture, 'gripper_qpos_after_lift': now,
                'object_lift_verified': False,
                'warning': 'A blocked close does not prove a grasp: visually confirm the object rose with the hand.'})
    yield ctx.world.hold_action()


if __name__ == '__main__':
    from tools.util.cli import run_cli
    run_cli('side_grasp_container', side_grasp_container)
