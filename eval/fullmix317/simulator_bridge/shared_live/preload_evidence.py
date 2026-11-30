"""Keep actual initial observations and case/RNG metadata before model release."""
from pathlib import Path
import hashlib
import json

from common import now, write


def plain(value):
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if hasattr(value, 'tolist'):
        return value.tolist()
    return value


def save_initial(batch, manifest, env, observations):
    import numpy as np
    from PIL import Image
    folder = batch / 'initial'
    folder.mkdir(exist_ok=True)
    cases = []
    for row in manifest['cases']:
        slot = row['slot']
        obs = observations.get(slot)
        record = {k: row[k] for k in ('case_id', 'official_seed', 'official_layout_id', 'layout_sha256')}
        record.update(slot=slot, actual_rng_seed=int(env.env_seeds[slot]),
                      model_role=row.get('model_role',manifest['model_role']),
                      asset_sha256=row.get('asset_sha256'),
                      actual_eval_seed=int(env.get_eval_seed(slot)), active=obs is not None)
        if obs is not None:
            record['observation_metadata'] = plain({k:v for k,v in obs.items() if k != 'vision'})
            record['cameras'] = {}
            for name, camera in obs['vision'].items():
                meta = {}
                for key, value in camera.items():
                    array = np.asarray(value)
                    if key in ('rgb', 'color') and array.ndim == 3:
                        path = folder / f'slot-{slot}-{name}.png'
                        Image.fromarray(array.astype(np.uint8)[...,:3]).save(path)
                        meta['image'] = str(path)
                        meta['image_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
                        meta['rgb_std'] = float(array.std())
                    elif array.size < 100:
                        meta[key] = plain(value)
                record['cameras'][name] = meta
        cases.append(record)
    write(batch / 'initial-identity.json', {'at':now(), 'round_id':manifest['round_id'],
          'task':manifest['task'], 'role':manifest['model_role'], 'cases':cases,
          'simulation_tick':int(env.sim.unwrapped._sim_step_counter),
          'action_counts':list(env.take_action_cnt), 'model_requests':0})
