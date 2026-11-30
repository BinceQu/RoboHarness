"""Use the existing cross-experiment launch lock and GPU reservations."""
import importlib.util
from functools import lru_cache

from common import HARNESS, CAMPAIGN
from disk_resource_guard import admission_guard
from guard_campaigns import sync_legacy_views, nonblocking_launch_lock, AdmissionLockBusy


@lru_cache(maxsize=1)
def load_guard():
    spec = importlib.util.spec_from_file_location(
        '_rdlive_shared_gpu_guard', HARNESS / 'gpu_safety.py')
    guard = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(guard)
    guard.launch_lock = lambda: nonblocking_launch_lock(guard.LOCK)
    return guard


def guarded_launch(unit, gpu, need_gib, floor_gib, start):
    guard = load_guard()
    try:
        with guard.launch_lock():
            resource_wait = admission_guard(CAMPAIGN)
            if resource_wait:
                return False, resource_wait
            state = guard.gpu_state()
            allowed, reason = guard.can_launch(
                gpu, need_gib + max(0.0, floor_gib - guard.FLOOR_GIB), state)
            if not allowed:
                return False, reason
            try:
                sync_legacy_views(CAMPAIGN, CAMPAIGN/'batches'/str(unit).removesuffix('.service'))
            except Exception as exc:
                return False, 'Cross-campaign guard evidence unavailable: '+str(exc)
            guard.reserve(unit, gpu, need_gib)
            start()
            return True, reason
    except AdmissionLockBusy:
        return False, 'Shared GPU admission lock busy'
