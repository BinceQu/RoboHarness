"""Scenario selection for the isolated official instance-zero evaluation."""

from hashlib import sha256
import json
import os
from pathlib import Path

SELECTION = 'official_seed012_instance0_harness_v2'


def _layouts_root() -> Path:
    if os.environ.get('ROBOHARNESS_LAYOUTS'):
        return Path(os.environ['ROBOHARNESS_LAYOUTS'])
    plan_path = Path(__file__).resolve().parent / 'PLAN.json'
    if plan_path.is_file():
        try:
            plan = json.loads(plan_path.read_text())
            if plan.get('layouts'):
                return Path(plan['layouts'])
        except (OSError, ValueError):
            pass
    return Path(__file__).resolve().parent / 'simulator/Assets/Eval_Layout/RoboDojo/arx_x5'


def check_case(row):
    seed = row['official_seed']
    task = row['task']
    path = _layouts_root() / str(seed) / f'{task}_0.json'
    if (type(seed) is not int or seed not in (0, 1, 2) or row['seed'] != seed
            or row['selection_policy'] != SELECTION or row['source'] != 'official_layout'
            or row['case_id'] != f'{task}:seed{seed}:layout0' or row['official_layout_id'] != 0
            or row['layout_id'] != 300000 + 1000 * seed or row['case_key'] != 100000000 + seed
            or row['layout_path'] != str(path) or row.get('is_fixed_scoring') is not True
            or row.get('heldout_test') is not True or row.get('eligible_for_sft') is not False
            or row.get('refillable') is not False or row.get('hint_enabled') is not False):
        raise ValueError('Finaltest requires the frozen seed 0/1/2 official instance-zero case')
    if sha256(path.read_bytes()).hexdigest() != row['layout_sha256']:
        raise ValueError(f'Official layout changed: {path}')
