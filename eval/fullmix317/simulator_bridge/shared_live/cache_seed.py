"""Copy optional accelerator caches into a backend's private writable cache."""
import shutil


def copy_cache_seed(previous, cache, include_nv=True):
    names = ['shadercache', 'ogn_generated', 'Kit']
    if include_nv:
        names.append('nv_shadercache')
    for name in names:
        if (previous/name).is_dir() and not (cache/name).exists():
            shutil.copytree(previous/name, cache/name)
    for name in ('cacheindex.dat', 'smallcachedata_0', 'largecachedata_0'):
        source = previous/'DerivedDataCache'/name
        target = cache/'DerivedDataCache'/name
        if source.is_file() and not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
