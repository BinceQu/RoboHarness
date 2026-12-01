"""One admitted RoboHarness HexaShell episode, with an actual native-pi agent."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import time

from .agent_lifecycle import FINALIZE_ENV, native_terminal_ready
from .alignment import write
from .campaign_scope import PURPOSES, metadata, validate_contract
from .provenance import freeze_code
from .terminal_score import terminal_result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--native-source", type=Path, default=None)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--task", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--split", default="target", choices=("pretrain50", "pretrain", "target"))
    p.add_argument("--model-url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--sam3-url", default="http://127.0.0.1:18300")
    p.add_argument("--wall-seconds", type=int, default=0)
    p.add_argument("--max-summaries", type=int, default=5)
    p.add_argument("--campaign-purpose", choices=PURPOSES, default="qualification")
    p.add_argument("--ood-case", type=Path)
    p.add_argument("--tool-python", default=sys.executable)
    p.add_argument("--tool-venv", type=Path)
    p.add_argument("--summary-url")
    p.add_argument("--summary-model")
    p.add_argument("--context-window", type=int, default=262144)
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--reserve-tokens", type=int, default=16384)
    p.add_argument("--keep-recent-tokens", type=int, default=16000)
    p.add_argument("--allow-model-finish", action="store_true")
    args = p.parse_args()
    if (args.split == "target") != bool(args.ood_case):
        p.error("target requires --ood-case")

    scope = metadata(args.campaign_purpose, args.seed, args.split)
    root = args.run_dir.resolve()
    root.mkdir(parents=True, exist_ok=False)
    write(root / "process.json", {
        "pid": os.getpid(),
        "machine_id": Path('/etc/machine-id').read_text().strip() if Path('/etc/machine-id').exists() else "",
        "boot_id": Path('/proc/sys/kernel/random/boot_id').read_text().strip() if Path('/proc/sys/kernel/random/boot_id').exists() else "",
        "start_ticks": Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()[19],
    })
    frozen = freeze_code(root)
    workspace = root / "workspace"
    private = root / "private"
    private.mkdir()
    sock = Path("/var/tmp") / ("hexagent-" + hashlib.sha256(str(root).encode()).hexdigest()[:16] + ".sock")
    write(root / "spec.json", {**vars(args), "profile": "joint_actuator", "started_at": time.time(), **scope})

    backend = agent = None
    child_env = {
        **os.environ,
        FINALIZE_ENV: secrets.token_hex(32),
        "ROBOT_PI_CONTEXT_WINDOW": str(args.context_window),
        "ROBOT_PI_MAX_TOKENS": str(args.max_tokens),
        "ROBOT_PI_RESERVE_TOKENS": str(args.reserve_tokens),
        "ROBOT_PI_KEEP_RECENT_TOKENS": str(args.keep_recent_tokens),
        "HEXA_BACKEND_OUTPUT_BUDGET": os.environ.get("HEXA_BACKEND_OUTPUT_BUDGET", "1"),
    }
    if args.summary_url and args.summary_model:
        child_env["HEXA_SUMMARY_URL"] = args.summary_url
        child_env["HEXA_SUMMARY_MODEL"] = args.summary_model

    stage = "backend_startup"

    def interrupted(sig, frame):
        raise InterruptedError(f"episode received signal {sig}")

    handlers = {sig: signal.signal(sig, interrupted) for sig in
                (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)}
    started = time.monotonic()
    try:
        start_cmd = [
            sys.executable, "-m", "hexashell_evaluator.start",
            *(["--native-source", str(args.native_source)] if args.native_source else []),
            "--run-dir", str(private),
            "--workspace", str(workspace),
            "--socket", str(sock),
            "--task", args.task,
            "--seed", str(args.seed),
            "--split", args.split,
            "--sam3-url", args.sam3_url,
            "--tool-python", str(args.tool_python),
            "--max-summaries", str(args.max_summaries),
            *(["--tool-venv", str(args.tool_venv.resolve())] if args.tool_venv else []),
            *(["--ood-case", str(args.ood_case.resolve())] if args.ood_case else []),
            *(["--allow-model-finish"] if args.allow_model_finish else []),
        ]
        with (root / "backend.log").open("w") as log:
            backend = subprocess.Popen(start_cmd, cwd=frozen, env=child_env, stdout=log, stderr=subprocess.STDOUT)
            deadline = time.monotonic() + 1200
            while not ((private / "ready.json").is_file() and sock.is_socket()):
                if backend.poll() is not None:
                    raise RuntimeError(f"Backend exited {backend.returncode} before readiness. See backend.log")
                if time.monotonic() >= deadline:
                    raise TimeoutError("Backend readiness exceeded 1200 seconds. See backend.log")
                time.sleep(1)
            validate_contract({**vars(args), **scope}, json.loads((private / 'contract.json').read_text()))
            python = workspace / ".venv/bin/python"
            stage = "agent"
            agent_cmd = [
                str(python), "-m", "hexashell_evaluator.run_agent",
                "--workspace", str(workspace),
                "--run-dir", str(root / "agent"),
                "--model-url", args.model_url,
                "--model", args.model,
                "--python", str(python),
                "--wall-seconds", str(args.wall_seconds),
                "--max-summaries", str(args.max_summaries),
                *(["--allow-model-finish"] if args.allow_model_finish else []),
            ]
            with (root / "agent-process.log").open("w") as agent_log:
                agent = subprocess.Popen(agent_cmd, cwd=frozen, env=child_env, stdout=agent_log, stderr=subprocess.STDOUT)
            deadline = time.monotonic() + args.wall_seconds + 180 if args.wall_seconds else None
            while agent.poll() is None:
                if args.max_summaries and native_terminal_ready(root):
                    result = terminal_result(root, error=None, wall_seconds=time.monotonic() - started)
                    write(root / "result.json", result)
                    print(json.dumps({"result": str(root / "result.json"), "score": result}), flush=True)
                    return
                if backend.poll() is not None and not (private / "score.json").is_file():
                    stage = "backend_exited_during_agent"
                    raise RuntimeError(f"backend exited {backend.returncode} before scoring; inspect backend.log")
                remaining = deadline - time.monotonic() if deadline else 2
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(agent.args, args.wall_seconds + 180)
                try:
                    agent.wait(timeout=min(2, remaining))
                except subprocess.TimeoutExpired:
                    continue
            if agent.returncode:
                raise RuntimeError(f"agent did not finish normally (exit {agent.returncode})")
            stage = "score_finalize"
            backend.wait(timeout=120)
            if backend.returncode:
                raise RuntimeError(f"backend exited {backend.returncode}")
        score = json.loads((private / "score.json").read_text())
        if args.max_summaries:
            result = terminal_result(root, error=None, wall_seconds=time.monotonic() - started)
        else:
            result = {
                **score,
                "wall_seconds": time.monotonic() - started,
                "profile": "joint_actuator",
                **scope,
                "task_notes": json.loads((private / "task_prompt.json").read_text()),
            }
        write(root / "result.json", result)
        print(json.dumps({"result": str(root / "result.json"), "score": score}))
    except BaseException as exc:
        failure = {
            "scored": False,
            "official_score": None,
            "reason": "infrastructure_failure",
            "stage": stage,
            "error": f"{type(exc).__name__}: {exc}",
            "wall_seconds": time.monotonic() - started,
            **scope,
        }
        try:
            result = terminal_result(root, error=failure['error'], wall_seconds=failure['wall_seconds'])
        except (OSError, ValueError, KeyError, TypeError) as evidence_error:
            failure['terminal_score_rejected'] = f'{type(evidence_error).__name__}: {evidence_error}'
            result = failure
        write(root / "result.json", result)
        raise
    finally:
        for child in (agent, backend):
            if child is not None and child.poll() is None:
                try:
                    child.terminate()
                    child.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    try:
                        child.kill()
                        child.wait(timeout=10)
                    except (ProcessLookupError, subprocess.TimeoutExpired):
                        pass
                except ProcessLookupError:
                    pass
        sock.unlink(missing_ok=True)
        for sig, handler in handlers.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    main()
