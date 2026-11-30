import json
import time
import hashlib
import os
from pathlib import Path
import tempfile
import csv
from decimal import Decimal
from datetime import datetime
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
# RDLIVE_HARNESS (11-07 pour campaign): a frozen harness/template snapshot; unset = the live worktree.
HARNESS = Path(os.environ.get('RDLIVE_HARNESS', Path(__file__).resolve().parents[1]))
TEMPLATE = HARNESS.parent / 'ARX_X5_V2'
PYTHON = Path(os.environ.get('ROBODOJO_EVALUATOR_PYTHON', Path(os.environ.get('CONDA_PREFIX', '/usr')) / 'bin/python'))
# One code tree serves multiple campaigns; override paths via RDLIVE_* environment variables.
CAMPAIGN = Path(os.environ.get('RDLIVE_CAMPAIGN', ROOT / 'deployment/live200'))
LOCAL = Path(os.environ.get('RDLIVE_LOCAL', Path.home() / '.cache/roboharness-live'))  # per-host SSD: workspaces, Kit caches
# Optional command wrapper prefix for host-specific namespaces.
WRAP = os.environ.get('RDLIVE_WRAP', '').split()
UNIT_PREFIX = os.environ.get('RDLIVE_UNIT_PREFIX', 'rdlive200')
# Tasks owned by another campaign (task_owner.json: {task: campaign}); each campaign runs only its own.
def task_owner():
    return read(ROOT / 'deployment/task_owner.json')
ROUTER = os.environ.get('ROBOHARNESS_SUMMARY_URL', 'http://127.0.0.1:8001')
MODEL = 'Qwen3.8-Flash-Next'

def check_case(row):
    heldout={(r['task_name'],int(r['seed']),int(r['layout_id'])) for r in csv.DictReader((HARNESS/'subset_seeds_126.csv').open())} if (HARNESS/'subset_seeds_126.csv').is_file() else set()
    fixed_second = row.get('selection_policy') == 'user_seed012_second_v1'
    if fixed_second:
        if (int(row['official_seed']) not in (0,1,2) or int(row['official_layout_id']) != 1
                or int(row['layout_id']) != 300000+1000*int(row['official_seed'])+1):
            raise ValueError('Fixed scoring must use the exact second layout at each official seed')
        if not str(row['layout_path']).endswith(f"/{row['official_seed']}/{row['task']}_1.json"):
            raise ValueError('Fixed scoring layout path mismatch')
        if ((row['task'],int(row['official_seed']),1) in heldout
                and not row.get('training_excluded')):
            raise ValueError('Legacy heldout overlap requires explicit training exclusion')
    if row['source']=='official_layout' and not fixed_second and (row['layout_id']==0 or (row['task'],row['seed'],row['layout_id']) in heldout):
        raise ValueError('Forbidden user test instance / first official layout')
    if row.get('heldout_test'):
        raise ValueError('Held-out instance is forbidden')
    # Official layouts used as object-set cases (user 11-04): never our 126 held-out cases, never the five layouts
    # a local quick sweep evaluates (seed 0, ids 0-4); the synthetic id must encode exactly this official file.
    if row['source']=='objset' and 'official_seed' in row:
        seed,lid=int(row['official_seed']),int(row['official_layout_id'])
        if not fixed_second and ((row['task'],seed,lid) in heldout or (seed==0 and lid<5)):
            raise ValueError('Forbidden test instance (held-out or quick-sweep layout)')
        if row['layout_id']!=300000+1000*seed+lid or not str(row['layout_path']).endswith(f"/{seed}/{row['task']}_{lid}.json"):
            raise ValueError('Object-set row does not match its official layout file')
    if digest(row['layout_path'])!=row['layout_sha256']:
        raise ValueError('Layout content changed')

def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()

def read(path, default=None):
    # A writer without an atomic rename (or NFS close-to-open lag) can expose an empty or
    # partial file for a moment; one torn read of the case inventory crashed a whole host.
    for attempt in range(20):
        try:
            return json.loads(Path(path).read_text())
        except FileNotFoundError:
            return {} if default is None else default
        except (json.JSONDecodeError, PermissionError):  # NFS showed EACCES mid-replace once (11-04)
            if attempt == 19:
                raise
            time.sleep(0.25)

def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False) as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write('\n')
    Path(f.name).replace(path)

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def case_results():
    """Best official score per (base_task, case_id): existing valid results plus this campaign."""
    inventory = read(ROOT / 'deliverables/robodojo-case-priority.json')
    best = {}
    for row in inventory['scored_runs']:
        if not row.get('excluded_for_data') and not row.get('heldout_test'):
            key = (row['base_task'], row['case_id'])
            best[key] = max(best.get(key, 0), float(row['score']))
    for path in (CAMPAIGN / 'batches').glob('*/results/slot-*.json'):
        if (path.parent.parent/'invalidated.json').exists():
            continue
        row = read(path)
        if row.get('state') == 'complete':
            key = (row['base_task'], row['case_id'])
            best[key] = max(best.get(key, 0), float(row['score']))
    return best

def tested_counts():
    """Distinct cases with an official score per task (user 11-04: offload a task after 10 tested)."""
    counts = {}
    for task, _ in case_results():
        counts[task] = counts.get(task, 0) + 1
    return counts

def scores():
    best = case_results()
    totals = {}
    for (task, _), score in best.items():
        totals[task] = totals.get(task, Decimal(0)) + Decimal(str(score))
    return {task: float(total) for task, total in totals.items()}

def memory_available_gib():
    values = dict(line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())
    return int(values['MemAvailable'].split()[0]) / 1024**2
