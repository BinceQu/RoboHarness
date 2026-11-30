"""Verify one immutable tool/skill revision in every freshly prepared slot."""
import hashlib
from pathlib import Path


def fingerprint(workspace):
    root = Path(workspace)
    files = [root/'README.md', root/'AGENTS.md']
    for name in ('tools', 'skills'):
        files.extend(p for p in (root/name).rglob('*')
                     if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc')
    result = {}
    for path in sorted(files):
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError('Tool snapshot contains an external symlink')
        result[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def verify(manifest):
    expected = manifest.get('tool_code_sha256')
    if not expected:
        raise ValueError('Missing prepared tool revision')
    for row in manifest['cases']:
        if fingerprint(row['workspace']) != expected:
            raise ValueError('Prepared workspace code changed: ' + row['run_id'])
