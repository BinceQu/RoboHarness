"""Batch raw RGB-D unprojection in the workspace; no motion or object oracle.

Run: python tools/pointcloud.py '{"cam":"wrist","stride":4}'
In a scratch script, capture(robot, cam, stride=4) returns xy and xyz arrays.
Points include robot pixels and use raw axial depth, without to_world's local
median or surface warnings. Inspect the RGB image and choose the surface yourself.
"""
import inspect
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def validate(cam, stride):
    if cam not in ('left', 'right', 'wrist'):
        raise ValueError("cam must be left, right or wrist")
    if type(stride) is not int or not 1 <= stride <= 512:
        raise ValueError("stride must be an integer from 1 to 512")


def unproject(depth, camera, *, stride=4):
    """Return valid raw pixel xy and world xyz, using the camera-to-world pose.

    Uses the same pinhole convention as native DepthView.back_project. It does
    not perform Spot's median filtering, object segmentation or robot rejection.
    """
    validate(camera.name, stride)
    depth = np.asarray(depth)
    if depth.shape != (camera.height, camera.width) or depth.ndim != 2:
        raise ValueError("depth shape must match camera height and width")
    rotation = np.asarray(camera.rotation, dtype=float)
    position = np.asarray(camera.position, dtype=float)
    if rotation.shape != (3, 3) or position.shape != (3,) or not (
            np.isfinite(rotation).all() and np.isfinite(position).all()):
        raise ValueError("camera must have a finite 3D position and 3x3 rotation")
    k = getattr(camera, 'k', None)
    if k is not None:
        k = np.asarray(k, dtype=float)
        if k.shape != (3, 3) or not np.isfinite(k).all():
            raise ValueError("camera intrinsics must be a finite 3x3 matrix")
        fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
    else:
        fx = float(camera.focal_px)
        fy = getattr(camera, 'fy_px', None)
        fy = fx if fy is None else float(fy)
        cx, cy = camera.center_px
    if not np.isfinite([fx, fy, cx, cy]).all() or fx <= 0 or fy <= 0:
        raise ValueError("camera focal lengths must be finite and positive")
    yy, xx = np.mgrid[0:camera.height:stride, 0:camera.width:stride]
    d = depth[yy, xx].astype(float)
    good = np.isfinite(d) & (d > 0)
    xx, yy, d = xx[good], yy[good], d[good]
    local = np.stack([(xx - cx) / fx * d, -(yy - cy) / fy * d, -d], axis=1)
    xyz = local @ rotation.T + position
    return np.stack([xx, yy], axis=1), xyz


def capture(robot, cam, *, stride=4):
    """Read state/camera/depth/state once each, then unproject all pixels locally.

    The session control lock must already be held by connect(). State step must
    agree before/after the reads. Reacquire after any subsequent robot movement.
    """
    validate(cam, stride)
    before = robot.state().step
    camera = robot.camera(cam)
    workspace = getattr(robot, '_workspace', None)
    camera_feedback = (workspace.last_feedback or {}).get('full_feedback_file') if workspace else None
    depth = robot.depth(cam)
    depth_feedback = (workspace.last_feedback or {}).get('full_feedback_file') if workspace else None
    after = robot.state().step
    if before != after:
        raise RuntimeError("observation step changed; do not combine mismatched camera/depth")
    xy, xyz = unproject(depth, camera, stride=stride)
    return {'xy': xy, 'xyz': xyz, 'cam': cam, 'step': after, 'stride': stride,
            'source_camera_feedback': camera_feedback, 'source_depth_feedback': depth_feedback,
            'raw_axial_depth': True, 'includes_robot_pixels': True}


def main():
    if sys.argv[1:] == ['--schema']:
        print(json.dumps({'name': 'pointcloud', 'required': ['cam'],
            'parameters': {'cam': {'enum': ['left', 'right', 'wrist']}, 'stride': {'default': 4}},
            'description': __doc__, 'units': 'metres; fixed start frame; xy=(column,row)',
            'result': 'array_file NPZ with xy and xyz; provenance_file JSON with source feedback',
            'physics_steps': 0, 'surface_filtering': 'none; includes robot pixels'}, indent=2))
        return
    try:
        if len(sys.argv) != 2:
            raise ValueError("pass one JSON object with cam and optional stride, or --schema")
        params = json.loads(sys.argv[1])
        if not isinstance(params, dict):
            raise ValueError("arguments must be a JSON object")
        inspect.signature(capture).bind(None, **params)
        validate(params['cam'], params.get('stride', 4))
        # Import only after validation: --schema and invalid arguments never open a session.
        from tools.runtime import connect
        with connect(feedback=False) as robot:
            value = capture(robot, **params)
            xy, xyz = value.pop('xy'), value.pop('xyz')
            directory = robot._workspace.record
            path = directory / 'pointcloud.npz'
            np.savez(path, xy=xy, xyz=xyz)
            provenance = directory / 'pointcloud.json'
            value.update(array_file=str(path), points=len(xyz), physical_steps=0,
                         point_source='raw depth with measured camera calibration')
            provenance.write_text(json.dumps(value, indent=2) + '\n')
            print(json.dumps({**value, 'provenance_file': str(provenance)}))
    except Exception as exc:
        print(json.dumps({'tool': 'pointcloud', 'error': {'type': type(exc).__name__, 'message': str(exc)},
                          'schema_command': 'python tools/pointcloud.py --schema'}))
        raise SystemExit(1) from None


if __name__ == '__main__':
    main()
