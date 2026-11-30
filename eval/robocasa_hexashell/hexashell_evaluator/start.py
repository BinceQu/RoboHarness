"""Create one independent editable workspace and atomic RoboCasa backend."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys

from .agent_lifecycle import FINALIZE_ENV
from .backend import Backend, TEMPLATE, dump
from .task_prompt import task_prompt


def setup_environment(workspace, python, timeout=900):
    """Reap the complete owned installer group, including pip's children."""
    child = subprocess.Popen(
        ["bash", "setup.sh"],
        cwd=workspace,
        env={**os.environ, "HEXA_PYTHON": os.environ.get("HEXA_TOOL_PYTHON_OVERRIDE", str(python))},
        start_new_session=True,
    )
    try:
        code = child.wait(timeout=timeout)
        if code:
            raise subprocess.CalledProcessError(code, child.args)
    except BaseException:
        try:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=10)
            finally:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        except ProcessLookupError:
            pass
        child.wait(timeout=10)
        raise


def create_workspace(destination):
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(destination)
    shutil.copytree(
        TEMPLATE,
        destination,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".venv", "dependencies", "provenance", "prompts"),
    )
    (destination / ".runtime").mkdir(exist_ok=True)
    return destination


def native_sim(source, task, seed, split="pretrain50", size=512):
    source = Path(source).resolve()
    from .provenance import verify_native
    verify_native(source)
    if (source / "hexashell/benches/robocasa/sim.py").is_symlink():
        raise ValueError("native simulator must be a pinned source file")
    package = sys.modules.get("hexashell")
    if package is not None:
        package.__path__.append(str(source / "hexashell"))
        import hexashell.benches.robocasa as casa
        import hexashell.benches as benches
        casa.__path__.append(str(source / "hexashell/benches/robocasa"))
        benches.__path__.append(str(source / "hexashell/benches"))
    else:
        sys.path.insert(0, str(source))
    from hexashell.benches.armserver import prepare
    prepare()
    from hexashell.benches.robocasa.sim import CasaSim
    sim = CasaSim(task, size, split)
    sim.reset(seed)
    return sim


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--native-source", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--socket", type=Path, required=True)
    p.add_argument("--task", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--split", choices=("pretrain50", "pretrain", "target"), default="target")
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--sam3-url", default="http://127.0.0.1:18300")
    p.add_argument("--profile", choices=("joint_actuator", "native12"), default="joint_actuator")
    p.add_argument("--tool-python", default=sys.executable, help="Python 3.12 base for private workspace venv")
    p.add_argument("--tool-venv", type=Path, help="Optional prebuilt .venv directory to link into the workspace")
    p.add_argument("--skip-tool-environment", action="store_true")
    p.add_argument("--ood-case", type=Path)
    p.add_argument("--max-summaries", type=int, default=5)
    p.add_argument("--allow-model-finish", action="store_true")
    args = p.parse_args()
    if (args.split == "target") != bool(args.ood_case):
        p.error("target split requires --ood-case")

    workspace = create_workspace(args.workspace)
    if args.tool_venv:
        venv_src = args.tool_venv.resolve()
        if not (venv_src / "bin/python").is_file():
            raise FileNotFoundError(f"invalid --tool-venv: {venv_src}")
        (workspace / ".venv").symlink_to(venv_src)
    elif not args.skip_tool_environment:
        setup_environment(workspace, args.tool_python)

    if args.ood_case:
        from .ood_target import make_sim
        sim = make_sim(args.ood_case, args.native_source, Path(__file__).resolve().parents[1],
                       args.task, args.seed, args.size)
    else:
        sim = native_sim(args.native_source, args.task, args.seed, args.split, args.size)

    from .joint_backend import JointBackend
    evaluator_token = os.environ.get(FINALIZE_ENV)
    backend_cls = JointBackend if args.profile == "joint_actuator" else Backend
    backend = backend_cls(
        sim, workspace, args.run_dir,
        evaluator_token=evaluator_token,
        max_summaries=args.max_summaries,
        allow_model_finish=args.allow_model_finish,
    )
    config = {
        "profile": "robocasa_" + args.profile,
        "session_id": backend.session_id,
        "token": backend.token,
        "socket": str(args.socket.resolve()),
        "sam3_url": args.sam3_url,
        "task": args.task,
        "horizon": sim.horizon,
        "skills": True,
    }
    dump(workspace / ".session.json", config)
    os.chmod(workspace / ".session.json", 0o600)
    (workspace / "robot_config" / "model.xml").write_text(backend.description["xml"])
    prompt, prompt_receipt = task_prompt(workspace, args.native_source, args.task,
                                         sim.facts['instruction'], sim.horizon)
    (workspace / "task.md").write_text(prompt)
    dump(workspace / "task_prompt.json", prompt_receipt)
    dump(args.run_dir / "task_prompt.json", prompt_receipt)
    dump(args.run_dir / "ready.json", {
        "workspace": str(workspace),
        "pid": os.getpid(),
        "session_id": backend.session_id,
        "profile": config["profile"],
    })
    try:
        backend.serve(args.socket)
    finally:
        sim.close()


if __name__ == "__main__":
    main()
