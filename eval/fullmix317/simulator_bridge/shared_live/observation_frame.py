"""Adapt batched camera-to-world transforms to RoboDojo's existing env-local EEF frame.

RobotManager.get_real_endpose defaults to is_relative=True, but the camera
manager returns absolute USD world extrinsics. Single-environment origins are
zero; multi-environment origins must be subtracted exactly once at transport.
"""
import numpy as np

def local_observation(observation, origin):
    origin=np.asarray(origin,dtype=np.float64).reshape(3)
    for camera in observation['vision'].values():
        for key in ('extrinsic_matrix','extrinsics_matrix'):
            if key in camera:
                matrix=np.asarray(camera[key],dtype=np.float64).copy()
                if matrix.shape!=(4,4) or not np.isfinite(matrix).all():
                    raise ValueError('Invalid camera-to-world transform')
                matrix[:3,3]-=origin
                camera[key]=matrix
    return observation
