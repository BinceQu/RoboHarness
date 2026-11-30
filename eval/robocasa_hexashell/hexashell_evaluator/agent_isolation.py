"""Filesystem boundary for the native pi process, without changing its tools.

Replaces the generic launcher's root bind with an explicit runtime allowlist:
system libraries, Pi/Node binaries, this episode's workspace, Pi home/session
directories, public hooks/extensions, and the private Unix domain socket.
"""
from pathlib import Path
import json
import os
import subprocess

SYSTEM = ("/usr", "/bin", "/sbin", "/lib", "/lib64", "/etc")
USER_RUNTIME = (".local/opt", ".local/share/uv/python", ".local/bin", ".cargo/bin")
PUBLIC_HOOKS = ("robot_workspace.ts", "workspace_hooks.py")
PUBLIC_EXTENSIONS = ("pi_entry.mjs", "pi_signals.mjs", "length_recovery.ts",
                     "task_continuation.ts", "bash_timeout.ts", "summary_limit.ts")


def isolated_command(command, workspace, case, launcher_dir, extension_dir):
    workspace, case = Path(workspace).resolve(), Path(case).resolve()
    launcher_dir, extension_dir = Path(launcher_dir).resolve(), Path(extension_dir).resolve()
    if len(command) < 10 or command[:4] != ["bwrap", "--dev-bind", "/", "/"]:
        raise ValueError("native pi must use its expected bwrap launch; no shared-root fallback")
    if command[4] != "--bind" or command[6] != "/tmp":
        raise ValueError("native pi private tmp launch changed")
    scratch = Path(command[5]).resolve()
    if not scratch.is_relative_to(workspace / ".runtime/tmp") or not scratch.is_dir():
        raise ValueError("private tmp must belong to this workspace")
    if case == workspace or case.is_relative_to(workspace) or workspace.is_relative_to(case):
        raise ValueError("agent bookkeeping and workspace must be separate sibling directories")
    binding = json.loads((workspace / ".session.json").read_text())
    sock = Path(binding["socket"])
    if (not sock.is_absolute() or sock.parent != Path("/var/tmp")
            or not sock.name.startswith("hexagent-") or not sock.is_socket()):
        raise ValueError("expected this episode's short private socket")

    prefix = ["bwrap", "--die-with-parent", "--unshare-pid", "--as-pid-1",
              "--proc", "/proc", "--dev", "/dev"]
    ro_binds = []
    for name in SYSTEM:
        path = Path(name)
        if path.exists():
            ro_binds.append(str(path))
    for relative in USER_RUNTIME:
        path = Path.home() / relative
        if path.exists():
            ro_binds.append(str(path))
    for env_key in ("ROBOT_PI_ROOT", "ROBOT_PI_NODE_BIN"):
        val = os.environ.get(env_key, "").strip()
        if val and Path(val).exists():
            ro_binds.append(str(Path(val).resolve()))
    for extra in os.environ.get("ROBOT_SANDBOX_RO_PATHS", "").split(os.pathsep):
        if extra and Path(extra).exists():
            ro_binds.append(str(Path(extra).resolve()))
    seen_ro = set()
    for p in ro_binds:
        if p not in seen_ro:
            seen_ro.add(p)
            prefix += ["--ro-bind", p, p]

    writable = [workspace, case / "pi-home", case / "pi-sessions"]
    for path in writable:
        if not path.is_dir():
            raise ValueError(f"missing initialized agent directory: {path}")
        prefix += ["--bind", str(path), str(path)]

    # Bind workspace/.venv target (if symlink) and its pyvenv.cfg base Python dir.
    venv_path = workspace / ".venv"
    if venv_path.exists():
        target = venv_path.resolve()
        if venv_path.is_symlink():
            if not (target / "bin/python").is_file():
                raise ValueError(f"workspace .venv target missing python: {target}")
            prefix += ["--ro-bind", str(target), str(target)]
        cfg = target / "pyvenv.cfg"
        if cfg.is_file():
            for line in cfg.read_text(errors="ignore").splitlines():
                if line.startswith("home"):
                    base_bin = Path(line.split("=", 1)[1].strip())
                    base_root = base_bin.parent if base_bin.name == "bin" else base_bin
                    if base_root.exists() and str(base_root) not in seen_ro:
                        seen_ro.add(str(base_root))
                        prefix += ["--ro-bind", str(base_root), str(base_root)]

    for directory, names in [(launcher_dir, PUBLIC_HOOKS), (extension_dir, PUBLIC_EXTENSIONS)]:
        for name in names:
            path = directory / name
            if not path.is_file() or path.is_symlink():
                raise ValueError(f"missing regular public pi hook: {path}")
            prefix += ["--ro-bind", str(path), str(path)]
    prefix += ["--ro-bind", str(sock), str(sock)]
    return prefix + command[4:]


class IsolatedSubprocess:
    """Local dependency adapter for just one imported launcher module."""
    PIPE = subprocess.PIPE

    def __init__(self, workspace, case, launcher_dir, extension_dir):
        self.paths = workspace, case, launcher_dir, extension_dir

    def Popen(self, command, *args, **kwargs):
        return subprocess.Popen(isolated_command(command, *self.paths), *args, **kwargs)
