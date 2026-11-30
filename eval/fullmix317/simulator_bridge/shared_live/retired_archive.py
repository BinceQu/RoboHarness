"""Retain unscored and failed workspace data before releasing a retired host."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from archive_copy import copy_tree_verified

REBUILDABLE = ('.venv', '.python', '__pycache__', '.pytest_cache', '.runtime/compile', '.runtime/cache')

def unit_released(name):
    try:
        result = subprocess.run(['systemctl','--user','show',name+'.service','-p','ActiveState',
                                 '-p','MainPID','-p','ControlGroup'],capture_output=True,text=True,timeout=10)
        values = dict(line.split('=',1) for line in result.stdout.splitlines() if '=' in line)
        if values.get('ActiveState') not in ('inactive','failed') or values.get('MainPID') != '0':
            return False
        group = values.get('ControlGroup')
        if group:
            root = Path('/sys/fs/cgroup') / group.lstrip('/')
            if root.exists() and any(p.read_text().split() for p in root.rglob('cgroup.procs')):
                return False
        return True
    except (OSError,ValueError,subprocess.TimeoutExpired):
        return False

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def tracked_alive(record):
    if not record or not record.get('pid'):
        return False
    try:
        st = Path(f"/proc/{int(record['pid'])}/stat").read_text().rsplit(')',1)[1].split()
        return st[0] not in ('Z','X') and st[19] == str(record.get('start_ticks',record.get('start')))
    except (OSError,ValueError,IndexError):
        return False

def archive_retired_workspace(batch, row, campaign, local):
    batch,campaign,local = Path(batch),Path(campaign),Path(local)
    source = Path(row['workspace'])
    agent = Path(row['agent_dir'])
    if (batch.parent != campaign/'batches' or local.resolve() not in source.resolve().parents
            or source.is_symlink() or source.parent.name != row['run_id']
            or (campaign/'agents').resolve() not in agent.resolve().parents
            or agent.name != row['run_id']):
        raise RuntimeError('Retired workspace identity or ownership mismatch')
    manifest_hash = sha(batch/'manifest.json')
    manifest = json.loads((batch/'manifest.json').read_text())
    if not any(all(r.get(k)==row.get(k) for k in ('run_id','case_id','workspace','agent_dir'))
               for r in manifest.get('cases',[])+manifest.get('history',[])):
        raise RuntimeError('Workspace no longer belongs to this manifest')
    children = json.loads((batch/'children.json').read_text()) if (batch/'children.json').exists() else {}
    if not unit_released(batch.name) or any(tracked_alive(p) for p in children.values() if isinstance(p,dict)):
        raise RuntimeError('Retired host still owns live processes')
    target = agent/'workspace'
    if target.is_symlink():
        raise RuntimeError('Archive target is a symlink')
    for directory,dirs,names in os.walk(source,followlinks=False):
        dirs[:]=[name for name in dirs if not any(
            (Path(directory)/name).relative_to(source)==Path(x)
            or Path(x) in (Path(directory)/name).relative_to(source).parents for x in REBUILDABLE)]
        for name in dirs+names:
            p=Path(directory)/name
            if any(p.relative_to(source)==Path(x) or Path(x) in p.relative_to(source).parents for x in REBUILDABLE):
                continue
            if p.is_symlink() and local.resolve() in p.resolve().parents and source.resolve() not in p.resolve().parents:
                raise RuntimeError('Cross-workspace private link needs explicit archive; source retained')
    metrics = copy_tree_verified(source,target,exclude=REBUILDABLE,preserve_links=True)
    if manifest_hash != sha(batch/'manifest.json') or not unit_released(batch.name):
        raise RuntimeError('Host ownership changed during archive; source retained')
    receipt = {'at':time.time(),'case_id':row['case_id'],'run_id':row['run_id'],
               'source':str(source),'destination':str(target),'manifest_sha256':manifest_hash,
               'excluded_rebuildable':list(REBUILDABLE),**metrics}
    temp = agent/'workspace-archive.json.tmp'
    temp.write_text(json.dumps(receipt,indent=2)+'\n')
    temp.replace(agent/'workspace-archive.json')
    return receipt

def remove_private_workspace(source):
    source = Path(source)
    if source.is_symlink() or not source.is_dir():
        raise ValueError(f'Expected a private directory: {source}')

    def make_owner_writable(directory):
        mode = directory.stat().st_mode
        if mode & 0o700 != 0o700:
            directory.chmod(mode | 0o700)

    def raise_walk_error(error):
        raise error

    make_owner_writable(source)
    for directory, names, _ in os.walk(source, followlinks=False, onerror=raise_walk_error):
        for name in names:
            child = Path(directory) / name
            if not child.is_symlink():
                make_owner_writable(child)
    shutil.rmtree(source)
    try:source.parent.rmdir()
    except OSError:pass
