#!/usr/bin/env python3
"""Assemble a non-destructive RoboDojo simulator overlay for FullMix317 campaigns.

Links large untouched RoboDojo directories (`Assets`, `XPolicyLab`, `env_cfg`,
`third_party`), copies only the patched subtrees (`env`, `src`, `task`, `utils`)
and applies `simulator_bridge/patches/robodojo_fullmix317.patch`, and installs
the clean `shared_live/` and `shared_sync/` bridge modules.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
BRIDGE = HERE / 'simulator_bridge'
PATCH = BRIDGE / 'patches' / 'robodojo_fullmix317.patch'
OVERLAY = BRIDGE / 'overlay'
LINK_DIRS = ('Assets', 'XPolicyLab', 'env_cfg', 'third_party')
PATCHED_DIRS = ('env', 'src', 'task', 'utils')


def materialize_simulator(robodojo: Path, out: Path) -> Path:
    robodojo = robodojo.resolve()
    out = out.resolve()
    for required in ('env', 'env_cfg', 'src', 'task', 'utils'):
        if not (robodojo / required).exists():
            raise FileNotFoundError(f'Invalid RoboDojo checkout ({robodojo}): missing {required}')
    if out.exists():
        raise FileExistsError(f'Refusing to overwrite existing simulator directory: {out}')
    out.mkdir(parents=True)

    for name in LINK_DIRS:
        src = robodojo / name
        if src.exists():
            (out / name).symlink_to(src.resolve())

    for name in PATCHED_DIRS:
        shutil.copytree(
            robodojo / name,
            out / name,
            symlinks=True,
            ignore=shutil.ignore_patterns('__pycache__', '*.pyc'),
        )

    for src in OVERLAY.rglob('*'):
        if src.is_file():
            dst = out / src.relative_to(OVERLAY)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    subprocess.run(
        ['patch', '-p1', '--batch', '--forward', '-i', str(PATCH)],
        cwd=out,
        check=True,
        capture_output=True,
        text=True,
    )

    for name in ('shared_live', 'shared_sync'):
        shutil.copytree(
            BRIDGE / name,
            out / name,
            ignore=shutil.ignore_patterns('__pycache__', '*.pyc'),
        )
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--robodojo', type=Path, required=True, help='Path to upstream RoboDojo checkout')
    ap.add_argument('--out', type=Path, required=True, help='Target simulator overlay directory')
    args = ap.parse_args()
    result = materialize_simulator(args.robodojo, args.out)
    print(result)


if __name__ == '__main__':
    main()
