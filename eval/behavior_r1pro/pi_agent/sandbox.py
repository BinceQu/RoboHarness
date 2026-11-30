"""Allow-list bubblewrap sandbox for one R1_pro agent session.

Visible: the case workspace (rw), its harness evidence dir (rw), a private
home/tmp (rw), the shared read-only workspace Python bound *inside* the
workspace at .venv (and optional .python), the pi/node install and this runtime
(ro), system libraries (ro) and GPU device nodes. Not visible: other workspaces,
other users' files, host processes (new pid namespace) and host network (new
net namespace; model traffic reaches host trace proxies via unix-socket relays).
"""
from __future__ import annotations

import glob
from pathlib import Path

SYSTEM_RO = [
    "/usr", "/etc/ld.so.cache", "/etc/ld.so.conf", "/etc/ld.so.conf.d",
    "/etc/passwd", "/etc/group", "/etc/nsswitch.conf", "/etc/localtime",
    "/etc/alternatives", "/etc/fonts", "/etc/ssl/certs", "/etc/glvnd",
    "/etc/vulkan", "/etc/mime.types",
]
MERGED_USR = {"/bin": "usr/bin", "/lib": "usr/lib", "/lib64": "usr/lib64", "/sbin": "usr/sbin", "/lib32": "usr/lib32"}


def command(*, workspace: Path, evidence: Path, home: Path, tmp: Path, shared_env: Path,
            readonly: list[Path], writable: list[Path], env: dict[str, str], argv: list[str]) -> list[str]:
    args = [
        "bwrap", "--die-with-parent", "--new-session", "--unshare-pid", "--unshare-ipc",
        "--unshare-uts", "--unshare-net", "--unshare-cgroup-try", "--hostname", "r1pro-sandbox",
        "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/dev/shm", "--ro-bind", "/sys", "/sys",
    ]
    for link, target in MERGED_USR.items():
        p = Path(link)
        if p.is_symlink():
            args += ["--symlink", target, link]
        elif p.exists():
            args += ["--ro-bind", link, link]
    for path in SYSTEM_RO:
        if Path(path).exists():
            args += ["--ro-bind", path, path]
    for node in sorted(glob.glob("/dev/nvidia*")):
        args += ["--dev-bind", node, node]
    args += ["--bind", str(tmp), "/tmp", "--bind", str(home), str(home)]
    args += ["--ro-bind", str(shared_env), str(shared_env)]
    seen_ro = {str(shared_env)}
    for path in readonly:
        rp = str(Path(path).resolve())
        if rp not in seen_ro and Path(rp).exists():
            seen_ro.add(rp)
            args += ["--ro-bind", rp, rp]
    args += ["--bind", str(workspace), str(workspace), "--bind", str(evidence), str(evidence)]
    if (shared_env / ".venv").exists():
        args += ["--ro-bind", str(shared_env / ".venv"), str(workspace / ".venv")]
    if (shared_env / ".python").exists():
        args += ["--ro-bind", str(shared_env / ".python"), str(workspace / ".python")]
    # Bind base Python referenced by pyvenv.cfg if outside /usr
    cfg = shared_env / ".venv" / "pyvenv.cfg"
    if cfg.is_file():
        for line in cfg.read_text(errors="ignore").splitlines():
            if line.startswith("home"):
                base_bin = Path(line.split("=", 1)[1].strip())
                base_root = base_bin.parent if base_bin.name == "bin" else base_bin
                if base_root.exists() and str(base_root) not in seen_ro and not str(base_root).startswith("/usr"):
                    seen_ro.add(str(base_root))
                    args += ["--ro-bind", str(base_root), str(base_root)]
    for path in writable:
        args += ["--bind", str(path), str(path)]
    args += ["--clearenv"]
    for key, value in env.items():
        args += ["--setenv", key, value]
    args += ["--chdir", str(workspace), "--"]
    return args + argv
