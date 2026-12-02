"""Separate a batched case key from its source layout and environment RNG."""
from pathlib import Path
import hashlib


def normalized_cases(config):
    rows = config.get('case_specs')
    if rows is None:
        return None
    if len(rows) != int(config['num_envs']):
        raise ValueError('case_specs must specify every environment')
    result = {}
    for row in rows:
        key = int(row['case_key'])
        if key in result:
            raise ValueError('Duplicate case key')
        path = Path(row['layout_path'])
        if hashlib.sha256(path.read_bytes()).hexdigest() != row['layout_sha256']:
            raise ValueError('Case layout hash mismatch')
        result[key] = dict(case_key=key, eval_seed=int(row['eval_seed']),
                           layout_id=int(row['layout_id']), rng_seed=int(row['rng_seed']),
                           scene_layout=str(path), layout_sha256=str(row['layout_sha256']))
    return result


def reset_rng_seeds(case_specs, keys):
    return [case_specs[int(key)]['rng_seed'] for key in keys]
