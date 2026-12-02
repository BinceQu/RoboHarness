"""Freeze workspace and evaluator code per run and verify pinned native sources."""
import hashlib
from importlib import metadata
import json
from pathlib import Path
import platform
import shutil
import sys

HERE = Path(__file__).resolve().parent
VENDOR = HERE / "native_vendor"


def resolve_template() -> Path:
    sibling = HERE.parent / "HexaShell_Panda"
    if sibling.is_dir():
        return sibling
    repo_ws = HERE.parents[2] / "harness/Panda_HexaShell_port"
    if repo_ws.is_dir():
        return repo_ws
    raise FileNotFoundError("Cannot locate Panda_HexaShell_port workspace template")


def resolve_pi_agent() -> Path:
    sibling = HERE.parent / "pi_agent"
    if sibling.is_dir():
        return sibling
    fallback = HERE.parents[2] / "eval/robodojo_arx/runtime/pi_agent"
    if fallback.is_dir():
        return fallback
    raise FileNotFoundError("Cannot locate pi_agent runtime directory")


def _resolve_pinned_file(name: str, source: Path | None) -> Path:
    if source is not None:
        candidate = source / name
        if candidate.exists():
            return candidate
    if name.startswith("third_party/robosuite/robosuite/"):
        import robosuite
        rel = name[len("third_party/robosuite/robosuite/"):]
        return Path(robosuite.__file__).resolve().parent / rel
    if (VENDOR / name).exists():
        return VENDOR / name
    return resolve_template() / name


def verify_native(source=None):
    src = Path(source).resolve() if source is not None else None
    pins = json.loads((HERE / "native_sources.json").read_text())
    for name, expected in pins["files"].items():
        path = _resolve_pinned_file(name, src)
        if not path.is_file() or path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"native source changed: {name} ({path})")
    for name, expected in pins["packages"].items():
        if metadata.version(name) != expected:
            raise ValueError(f"native package changed: {name}, expected {expected}")
    return pins


def attach_native_hexashell(source=None):
    """Verify pinned sources and expose hexashell.benches.robocasa.sim without an external submodule."""
    src = Path(source).resolve() if source is not None else None
    verify_native(src)
    roots = [src] if src is not None else [VENDOR, resolve_template()]
    for root in reversed(roots):
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
    package = sys.modules.get("hexashell")
    if package is not None:
        import hexashell.benches as benches
        import hexashell.benches.robocasa as casa
        for root in roots:
            for mod, sub in ((package, "hexashell"), (benches, "hexashell/benches"), (casa, "hexashell/benches/robocasa")):
                d = root / sub
                if d.is_dir() and str(d) not in mod.__path__:
                    mod.__path__.append(str(d))


def freeze_code(run):
    destination = Path(run) / "runtime_code"
    destination.mkdir()
    ws_ignore = shutil.ignore_patterns(
        ".venv", "__pycache__", "*.pyc", "*.nbc", "*.nbi",
        "dependencies", "provenance", "prompts",
    )
    code_ignore = shutil.ignore_patterns(".venv", "__pycache__", "*.pyc", "*.nbc", "*.nbi")
    shutil.copytree(resolve_template(), destination / "HexaShell_Panda", ignore=ws_ignore)
    shutil.copytree(HERE, destination / "hexashell_evaluator", ignore=code_ignore)
    shutil.copytree(resolve_pi_agent(), destination / "pi_agent", ignore=code_ignore)
    files = {
        p.relative_to(destination).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(destination.rglob("*"))
        if p.is_file()
    }
    (Path(run) / "code_receipt.json").write_text(json.dumps({
        "files": files,
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
    }, indent=2) + "\n")
    return destination
