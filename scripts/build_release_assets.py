#!/usr/bin/env python3
"""Build reproducible release archives (.tar.gz, .zip, and SHA256SUMS.txt) from Git tags."""

from __future__ import annotations

import argparse
import hashlib
import io
from pathlib import Path
import subprocess
import tarfile
import zipfile


ROOT = Path(__file__).resolve().parents[1]


def git_archive_entries(ref: str, paths: list[str]) -> list[tuple[tarfile.TarInfo, bytes]]:
    raw = subprocess.check_output(
        ["git", "-C", str(ROOT), "archive", "--format=tar", ref, "--", *paths]
    )
    entries: list[tuple[tarfile.TarInfo, bytes]] = []
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as tf:
        for member in tf.getmembers():
            data = b""
            if member.isfile():
                extracted = tf.extractfile(member)
                data = extracted.read() if extracted is not None else b""
            entries.append((member, data))
    return entries


def strip_prefix(name: str, strip: str) -> str:
    if not strip:
        return name
    prefix = strip.rstrip("/") + "/"
    if name == strip.rstrip("/"):
        return ""
    if name.startswith(prefix):
        return name[len(prefix):]
    return name


def write_archives(
    out_dir: Path,
    base_name: str,
    ref: str,
    specs: list[tuple[str, str]],
    *,
    formats: tuple[str, ...] = ("tar.gz", "zip"),
) -> list[Path]:
    """Package git paths into deterministic .tar.gz / .zip archives.

    Each spec is (git_path, remap_prefix_to_strip).
    """
    collected: list[tuple[tarfile.TarInfo, bytes, str]] = []
    seen: set[str] = set()
    for git_path, strip in specs:
        for member, data in git_archive_entries(ref, [git_path]):
            rel = strip_prefix(member.name, strip)
            if not rel:
                continue
            arcname = f"{base_name}/{rel}"
            if arcname in seen:
                continue
            seen.add(arcname)
            collected.append((member, data, arcname))

    if not collected:
        raise ValueError(f"Empty archive {base_name} from {ref} ({specs})")

    created: list[Path] = []
    if "tar.gz" in formats:
        tgz_path = out_dir / f"{base_name}.tar.gz"
        with tarfile.open(tgz_path, "w:gz", compresslevel=6) as tf:
            for member, data, arcname in collected:
                info = tarfile.TarInfo(name=arcname)
                info.size = len(data) if member.isfile() else 0
                info.mode = member.mode
                info.mtime = member.mtime
                info.type = member.type
                if member.issym() or member.islnk():
                    info.linkname = member.linkname
                tf.addfile(info, io.BytesIO(data) if member.isfile() else None)
        created.append(tgz_path)

    if "zip" in formats:
        zip_path = out_dir / f"{base_name}.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            for member, data, arcname in collected:
                if member.isdir():
                    continue
                if member.issym():
                    zi = zipfile.ZipInfo(arcname)
                    zi.create_system = 3
                    zi.external_attr = (0o120777 << 16)
                    zf.writestr(zi, member.linkname.encode("utf-8"))
                elif member.isfile():
                    zi = zipfile.ZipInfo(arcname)
                    zi.create_system = 3
                    zi.external_attr = ((member.mode & 0o777) | 0o100000) << 16
                    zf.writestr(zi, data)
        created.append(zip_path)

    return created


def build_v1(ref: str, out_dir: Path) -> list[Path]:
    files: list[Path] = []
    files += write_archives(
        out_dir,
        "roboharness-v1-claude-code-plugin",
        ref,
        [("harness/claude_code", "harness/claude_code"), ("LICENSE", ""), ("THIRD_PARTY_NOTICES.md", "")],
    )
    files += write_archives(
        out_dir,
        "roboharness-v1-codex-plugin",
        ref,
        [("harness/codex", "harness/codex"), ("LICENSE", ""), ("THIRD_PARTY_NOTICES.md", "")],
    )
    files += write_archives(
        out_dir,
        "roboharness-v1-prompts-and-configs",
        ref,
        [("prompt", ""), ("tasks", ""), ("configs", "")],
        formats=("tar.gz",),
    )
    return files


def build_v2_0(ref: str, out_dir: Path) -> list[Path]:
    files: list[Path] = []
    files += write_archives(
        out_dir,
        "roboharness-v2-workspace-R1_pro",
        ref,
        [("harness/v2/R1_pro", "harness/v2/R1_pro"), ("LICENSE", "")],
        formats=("tar.gz",),
    )
    files += write_archives(
        out_dir,
        "roboharness-v2-workspace-ARX_X5",
        ref,
        [("harness/v2/ARX_X5", "harness/v2/ARX_X5"), ("LICENSE", "")],
        formats=("tar.gz",),
    )
    files += write_archives(
        out_dir,
        "roboharness-v1-claude-code-plugin",
        ref,
        [("harness/v1/claude_code", "harness/v1/claude_code"), ("LICENSE", "")],
        formats=("tar.gz",),
    )
    files += write_archives(
        out_dir,
        "roboharness-v1-codex-plugin",
        ref,
        [("harness/v1/codex", "harness/v1/codex"), ("LICENSE", "")],
        formats=("tar.gz",),
    )
    return files


def build_v2_1(ref: str, out_dir: Path) -> list[Path]:
    files: list[Path] = []
    files += write_archives(
        out_dir,
        "roboharness-workspace-R1_pro",
        ref,
        [("harness/R1_pro", "harness/R1_pro"), ("prompt/R1_pro", "prompt"), ("LICENSE", ""), ("THIRD_PARTY_NOTICES.md", "")],
    )
    files += write_archives(
        out_dir,
        "roboharness-workspace-ARX_X5_Agent-dev",
        ref,
        [("harness/ARX_X5_Agent-dev", "harness/ARX_X5_Agent-dev"), ("prompt/ARX_X5_Agent-dev", "prompt"), ("LICENSE", ""), ("THIRD_PARTY_NOTICES.md", "")],
    )
    files += write_archives(
        out_dir,
        "roboharness-workspace-Panda_HexaShell_port",
        ref,
        [("harness/Panda_HexaShell_port", "harness/Panda_HexaShell_port"), ("prompt/Panda_HexaShell_port", "prompt"), ("LICENSE", ""), ("THIRD_PARTY_NOTICES.md", "")],
    )
    files += write_archives(
        out_dir,
        "roboharness-v1-claude-code-plugin",
        ref,
        [("legacy/agent_harness/claude_code", "legacy/agent_harness/claude_code"), ("LICENSE", ""), ("THIRD_PARTY_NOTICES.md", "")],
    )
    files += write_archives(
        out_dir,
        "roboharness-v1-codex-plugin",
        ref,
        [("legacy/agent_harness/codex", "legacy/agent_harness/codex"), ("LICENSE", ""), ("THIRD_PARTY_NOTICES.md", "")],
    )
    files += write_archives(
        out_dir,
        "roboharness-paper-evaluators-and-configs",
        ref,
        [
            ("eval/behavior_r1pro", ""),
            ("eval/fullmix317", ""),
            ("eval/robocasa_hexashell", ""),
            ("configs", ""),
            ("scripts", ""),
            ("LICENSE", ""),
            ("THIRD_PARTY_NOTICES.md", ""),
        ],
        formats=("tar.gz",),
    )
    return files


BUILDERS = {
    "v1": build_v1,
    "v2.0": build_v2_0,
    "v2.1": build_v2_1,
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", choices=tuple(BUILDERS), required=True)
    ap.add_argument("--ref", required=True, help="Git tag or commit SHA to package")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    files = BUILDERS[args.profile](args.ref, out_dir)
    sums = []
    for f in sorted(files):
        digest = hashlib.sha256(f.read_bytes()).hexdigest()
        sums.append(f"{digest}  {f.name}")
        print(f"  {f.name:48s} {f.stat().st_size / 1024:8.1f} KB  {digest[:12]}")
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
