"""Share real admission evidence between the authorized RoboDojo campaigns.

Old supervisors already read their campaign's admission files on every guard
check. Hidden evidence directories expose the *original* files of the other known
campaigns without rewriting timestamps, manifests, children, or scores. New
supervisors read all those real campaign directories directly.
"""
from pathlib import Path
from contextlib import contextmanager
import fcntl, json, os, uuid

EXPERIMENTS = tuple(c for c in os.environ.get('ROBOHARNESS_GUARD_CAMPAIGNS', '').split(',') if c)
HOSTS = tuple(h for h in os.environ.get('ROBOHARNESS_GUARD_HOSTS', 'local').split(',') if h)
LINK_PREFIX = '.rdguard-'
VIEW_OWNER = 'cross_campaign_guard_20261109'


class AdmissionLockBusy(Exception):
    """Another launcher holds the real host-wide GPU admission lock."""


@contextmanager
def nonblocking_launch_lock(path):
    """Keep the original lock file and exclusive critical section, without waiting."""
    with Path(path).open('a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise AdmissionLockBusy('Shared GPU admission lock busy') from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def campaigns_for(campaign):
    campaign = Path(campaign)
    if (campaign.name not in HOSTS or campaign.parent.name != 'campaigns'
            or campaign.parent.parent.name not in EXPERIMENTS):
        return (campaign,)
    base = campaign.parent.parent.parent
    return tuple(base / name / 'campaigns' / campaign.name for name in EXPERIMENTS
                 if (base / name / 'campaigns' / campaign.name).is_dir())


def admission_files(campaign):
    """Yield original admission files once, with the current host kept fixed."""
    for source in campaigns_for(campaign):
        for batch in (source / 'batches').iterdir():
            if batch.name.startswith(LINK_PREFIX) or batch.is_symlink() or not batch.is_dir():
                continue
            admitted = batch / 'admitted.json'
            if admitted.is_file():
                yield admitted


def sync_legacy_views(campaign, extra_batch=None):
    """Publish evidence-only views of current/pending batches before admission.

    No links to arbitrary experiments or other hosts are permitted. Links left
    by a completed batch are harmless: the existing guard verifies the actual
    simulator PID and start ticks before treating it as a live contributor.
    """
    campaigns = campaigns_for(campaign)
    if len(campaigns) < 2:
        return {'created': 0, 'checked': 0, 'sources': 0}
    sources = set()
    for source in campaigns:
        status = source / 'worker-status.json'
        try:
            rows = json.loads(status.read_text()).get('rows', [])
        except (OSError, ValueError):
            rows = []
        for row in rows:
            if row.get('batch') and (row.get('alive') or row.get('state') in
                                     ('queued', 'loading', 'running')):
                sources.add(Path(row['batch']))
    # A stale worker sample must not hide a still-live contributor.
    for admitted in admission_files(campaign):
        try:
            child=json.loads((admitted.parent/'children.json').read_text()).get('simulator',{})
            stat=(Path('/proc')/str(child['pid'])/'stat').read_text().rsplit(')',1)[1].split()
            if stat[0]!='Z' and int(stat[19])==int(child['start_ticks']):sources.add(admitted.parent)
        except (OSError,ValueError,KeyError):
            pass
    if extra_batch is not None:
        sources.add(Path(extra_batch))
    checked = created = valid = 0
    for batch in sorted(sources):
        source = batch.parent.parent
        if source not in campaigns or batch.parent != source / 'batches':
            raise ValueError('Guard admission source outside authorized host campaigns')
        if batch.is_symlink() or not (batch / 'manifest.json').is_file():
            continue
        manifest = json.loads((batch / 'manifest.json').read_text())
        if manifest.get('id') != batch.name:
            raise ValueError('Guard admission manifest identity mismatch')
        valid += 1
        for target in campaigns:
            if target == source:
                continue
            link = target / 'batches' / (LINK_PREFIX + source.parent.parent.name + '-' + batch.name)
            if link.is_symlink():
                if link.readlink() != batch:
                    raise ValueError('Existing guard link has a different target')
                # Convert the first deployment's directory alias to a view that
                # cannot expose another campaign's results or controls to scans.
                link.unlink()
            elif link.exists():
                marker=link/'guard-view.json'
                if not marker.is_file() or json.loads(marker.read_text())!={'owner':VIEW_OWNER,'source':str(batch)}:
                    raise ValueError('Guard view path is occupied by an unrelated directory')
                expected={'admitted.json','manifest.json','children.json','guard-view.json'}
                if {p.name for p in link.iterdir()}!=expected:
                    raise ValueError('Unexpected files in guard evidence view')
                for name in expected-{'guard-view.json'}:
                    if not (link/name).is_symlink() or (link/name).readlink()!=batch/name:
                        raise ValueError('Guard evidence link target mismatch')
                checked += 1
                continue
            temporary=link.with_name(link.name+'.'+uuid.uuid4().hex+'.tmp')
            temporary.mkdir()
            for name in ['admitted.json','manifest.json','children.json']:
                (temporary/name).symlink_to(batch/name)
            (temporary/'guard-view.json').write_text(json.dumps({'owner':VIEW_OWNER,'source':str(batch)}))
            temporary.replace(link)
            created += 1
            checked += 1
    return {'created': created, 'checked': checked, 'sources': valid}

_sync_original_views=sync_legacy_views
def sync_cached_guard_views(campaign,extra_batch=None):
    result=_sync_original_views(campaign,extra_batch)
    if extra_batch is None:return result
    batch=Path(extra_batch)
    if batch.parent.parent.parent.parent.name not in EXPERIMENTS:
        # batch = root/campaigns/host/batches/id
        if batch.parents[3].name not in EXPERIMENTS: return result
    manifest=json.loads((batch/'manifest.json').read_text())
    if manifest.get('id') != batch.name: raise ValueError('Guard identity mismatch')
    for target in campaigns_for(campaign):
        if target==Path(campaign):continue
        link=target/'batches'/batch.name
        expected={'owner':VIEW_OWNER,'source':str(batch)}
        if link.exists():
            if not (link/'guard-view.json').is_file() or json.loads((link/'guard-view.json').read_text())!=expected:raise ValueError('Guard compatibility path occupied')
            continue
        temporary=link.with_name('.rdguard-compat-'+uuid.uuid4().hex+'.tmp');temporary.mkdir()
        for name in ['admitted.json','manifest.json','children.json']:(temporary/name).symlink_to(batch/name)
        (temporary/'guard-view.json').write_text(json.dumps(expected));temporary.replace(link)
    return result
sync_legacy_views=sync_cached_guard_views
