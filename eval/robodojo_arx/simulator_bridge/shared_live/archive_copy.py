"""Archive workspace trees while verifying retained data and preserving link metadata."""
import hashlib
import os
from pathlib import Path
import shutil

def file_digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def copy_tree_verified(source,destination,exclude=(),preserve_links=False):
    source,destination=Path(source),Path(destination)
    exclusions={Path(p) for p in exclude}
    def omitted(relative):
        return relative in exclusions or any(p in exclusions for p in relative.parents)
    broken=[];links=[]
    if preserve_links:
        for directory,dirs,names in os.walk(source,followlinks=False):
            dirs[:]=[n for n in dirs if not omitted((Path(directory)/n).relative_to(source))]
            for name in dirs+names:
                path=Path(directory)/name;relative=path.relative_to(source)
                if omitted(relative) or not path.is_symlink():continue
                raw=os.readlink(path);adjusted=raw
                if os.path.isabs(raw) and (Path(raw)==source or source in Path(raw).parents):
                    adjusted=os.path.relpath(destination/Path(raw).relative_to(source),(destination/relative).parent)
                dest=destination/relative
                if dest.is_symlink():
                    if os.readlink(dest) not in (raw,adjusted):raise RuntimeError(f'Conflicting archived link: {relative}')
                    dest.unlink()
                elif dest.exists():raise RuntimeError(f'Archive contains data at source link: {relative}')
                links.append((relative,raw,adjusted))
    def ignore(directory,names):
        skipped=[]
        for name in names:
            path=Path(directory)/name;relative=path.relative_to(source)
            if omitted(relative):skipped.append(name)
            elif not preserve_links and path.is_symlink() and not path.exists():
                broken.append((relative,os.readlink(path)));skipped.append(name)
        return skipped
    shutil.copytree(source,destination,dirs_exist_ok=True,ignore=ignore,symlinks=preserve_links)
    for relative,raw,adjusted in links:
        dest=destination/relative
        if not dest.is_symlink() or os.readlink(dest)!=raw:raise RuntimeError(f'Archive link differs: {relative}')
        if raw!=adjusted:dest.unlink();dest.symlink_to(adjusted)
    for relative,target in broken:
        dest=destination/relative;dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.is_symlink():
            if os.readlink(dest)==target:continue
            raise RuntimeError(f'Conflicting archived link: {dest}')
        if dest.exists():raise RuntimeError(f'Archive contains data at dangling source link: {dest}')
        dest.symlink_to(target)
    files=byte_count=0;digest=hashlib.sha256()
    for directory,dirs,names in os.walk(source,followlinks=not preserve_links):
        dirs[:]=[n for n in dirs if not omitted((Path(directory)/n).relative_to(source))]
        for name in sorted(names):
            src=Path(directory)/name;relative=src.relative_to(source);dst=destination/relative
            if omitted(relative):continue
            if src.is_symlink() and not src.exists():
                target=next((a for r,raw,a in links if r==relative),os.readlink(src))
                if not dst.is_symlink() or os.readlink(dst)!=target:raise RuntimeError(f'Dangling link archive differs: {relative}')
                continue
            if not src.is_file():raise RuntimeError(f'Unsupported workspace artifact: {relative}')
            before=src.stat();checksum=file_digest(src)
            if not dst.is_file() or dst.stat().st_size!=before.st_size or file_digest(dst)!=checksum:
                raise RuntimeError(f'Archive checksum differs: {relative}')
            after=src.stat()
            if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):
                raise RuntimeError(f'Source changed while archiving: {relative}')
            files+=1;byte_count+=before.st_size
            digest.update(str(relative).encode()+b'\0'+checksum.encode()+b'\n')
    return {'files':files,'bytes':byte_count,'manifest_sha256':digest.hexdigest(),
            'dangling_links_preserved':len(broken)+sum(not (source/r).exists() for r,_,_ in links),
            'symlinks_preserved':len(links)}
