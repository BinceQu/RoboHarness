"""Create an independent episode copy of the ShadowHand workspace."""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


def create(destination: str | os.PathLike[str], session_id: str, task: str = "") -> Path:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", session_id):
        raise ValueError("session_id must be 1..64 safe characters")
    template = Path(__file__).resolve().parent
    target = Path(destination).absolute()
    if target.exists() or target.is_relative_to(template):
        raise ValueError("Choose a new destination outside the template")
    os.umask(0o077)

    def ignore(directory: str, names: list[str]) -> set[str]:
        return {
            n
            for n in names
            if n in {".runtime", ".session.json", "__pycache__", ".pytest_cache", "scratch"}
            or (Path(directory) == template and n in {"perception", "tool_call_history", "dependencies"})
        }

    shutil.copytree(template, target, symlinks=True, ignore=ignore)

    for path in target.rglob("*"):
        if path.is_symlink():
            link = os.readlink(path)
            if os.path.isabs(link) and (
                link == str(template) or link.startswith(str(template) + "/")
            ):
                new = str(target) + link[len(str(template)) :]
                path.unlink()
                path.symlink_to(os.path.relpath(new, path.parent))
            if not path.resolve().is_relative_to(target.resolve()):
                raise ValueError(f"Workspace symlink escapes: {path}")

    venv_dir = target / ".venv"
    if venv_dir.is_dir():
        for path in [venv_dir / "pyvenv.cfg", *list((venv_dir / "bin").iterdir())]:
            if path.is_file() and not path.is_symlink():
                try:
                    text = path.read_text()
                except UnicodeDecodeError:
                    continue
                path.write_text(text.replace(str(template), str(target)))

    config = {
        "session_id": session_id,
        "task": task,
        "harness": "ShadowHand",
        "created_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
    }
    (target / ".session.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    for directory in [
        ".runtime",
        "tool_call_history",
        "perception/proprioception",
        "perception/exteroception",
        "scripts",
        "worklog",
    ]:
        (target / directory).mkdir(parents=True, exist_ok=True)

    for directory in ["perception", "tool_call_history"]:
        readme = template / directory / "README.md"
        if readme.is_file():
            shutil.copy2(readme, target / directory / "README.md")

    (target / ".runtime/state.json").write_text(
        json.dumps({"counter": 0, "latest_image_id": None, "images": {}}, indent=2) + "\n",
        encoding="utf-8",
    )
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", required=True)
    parser.add_argument("--id", required=True)
    parser.add_argument("--task", default="")
    args = parser.parse_args()
    print(create(args.destination, args.id, args.task))
