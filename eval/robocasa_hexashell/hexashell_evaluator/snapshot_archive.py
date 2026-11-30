"""Lossless storage for large evaluator-only MuJoCo initial model snapshots.

An archive is verified against the original bytes before the expanded file is
removed. The receipt records both hashes. Old raw snapshots remain readable;
callers must prove that an old run is dead before packing its files. Nothing in
this module observes or advances a running simulator.
"""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


def fingerprint(path):
    digest, size = hashlib.sha256(), 0
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
            size += len(block)
    return {'sha256': digest.hexdigest(), 'bytes': size}


def unpack_fingerprint(archive, output=None):
    digest, size = hashlib.sha256(), 0
    process = subprocess.Popen(['zstd', '-q', '-d', '-c', '--', str(archive)],
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for block in iter(lambda: process.stdout.read(1024 * 1024), b''):
            digest.update(block)
            size += len(block)
            if output is not None:
                output.write(block)
        error = process.stderr.read()
        if process.wait():
            raise ValueError('Snapshot archive cannot be decoded: ' + error.decode(errors='replace')[:500])
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        process.stdout.close()
        process.stderr.close()
    return {'sha256': digest.hexdigest(), 'bytes': size}


def identity(path):
    value = Path(path).stat()
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns


def compress_fingerprint(path, temporary):
    """Hash the exact bytes fed to zstd, using one NAS read of the large file."""
    digest, size = hashlib.sha256(), 0
    with temporary.open('xb') as output:
        process = subprocess.Popen(['zstd', '-q', '-T1', '-3', '-c'], stdin=subprocess.PIPE,
                                   stdout=output, stderr=subprocess.PIPE)
        try:
            with path.open('rb') as original:
                for block in iter(lambda: original.read(1024 * 1024), b''):
                    digest.update(block)
                    size += len(block)
                    process.stdin.write(block)
            process.stdin.close()
            error = process.stderr.read()
            if process.wait(timeout=180):
                raise ValueError('Snapshot compression failed: ' + error.decode(errors='replace')[:500])
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            if not process.stdin.closed:
                process.stdin.close()
            process.stderr.close()
    return {'sha256': digest.hexdigest(), 'bytes': size}


def pack_snapshot(path):
    path = Path(path)
    if not shutil.which('zstd'):
        return {'compressed': False, 'raw': fingerprint(path)}
    archive = path.with_suffix(path.suffix + '.zst')
    receipt_path = path.with_suffix(path.suffix + '.archive.json')
    temporary = archive.with_suffix(archive.suffix + '.part')
    if path.is_symlink() or archive.is_symlink() or receipt_path.is_symlink():
        raise ValueError('Snapshot storage cannot use symlinks')
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        if fingerprint(archive) != receipt['archive'] or unpack_fingerprint(archive) != receipt['original']:
            raise ValueError('Existing snapshot archive changed')
        if path.exists():
            if fingerprint(path) != receipt['original']:
                raise ValueError('Expanded snapshot changed after packing')
            path.unlink()
        return receipt
    if archive.exists() or temporary.exists():
        raise ValueError('Partial snapshot archive requires review')
    before = identity(path)
    original = compress_fingerprint(path, temporary)
    if unpack_fingerprint(temporary) != original or identity(path) != before:
        raise ValueError('Snapshot bytes changed; keep expanded original')
    with temporary.open('rb') as stream:
        os.fsync(stream.fileno())
    temporary.replace(archive)
    receipt = {'format': 'lossless-mujoco-model-zstd-v1', 'original': original,
               'archive': fingerprint(archive), 'full_decompressed_byte_hash_verified': True}
    temp_receipt = receipt_path.with_suffix(receipt_path.suffix + '.tmp')
    with temp_receipt.open('x') as stream:
        json.dump(receipt, stream, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temp_receipt.replace(receipt_path)
    # A valid, durable archive and receipt exist before removing the expanded
    # copy. A crash before this unlink merely leaves two identical copies.
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    if identity(path) != before:
        raise ValueError('Snapshot changed before unlink; retain both copies')
    path.unlink()
    return receipt


@contextmanager
def model_path(path, *, directory=None):
    """Yield the exact original .mjb path for MuJoCo, including packed runs."""
    path = Path(path)
    if path.exists():
        yield path
        return
    archive = path.with_suffix(path.suffix + '.zst')
    receipt = json.loads(path.with_suffix(path.suffix + '.archive.json').read_text())
    if fingerprint(archive) != receipt['archive']:
        raise ValueError('Snapshot archive hash mismatch')
    descriptor, name = tempfile.mkstemp(suffix='.mjb', dir=directory)
    restored = Path(name)
    try:
        with os.fdopen(descriptor, 'wb') as stream:
            actual = unpack_fingerprint(archive, stream)
        if actual != receipt['original']:
            raise ValueError('Restored snapshot hash mismatch')
        yield restored
    finally:
        restored.unlink(missing_ok=True)
