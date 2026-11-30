"""Run native Pi in an initialized HexaShell RoboCasa workspace (256K matched-OOD protocol)."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

from .agent_lifecycle import FINALIZE_ENV, finish_from_evaluator, read_summary_limit, retry_policy, write_receipt
from .model_transport import load_summary_config, start as start_transport

PI = Path(__file__).with_name('pi_launch.py')


def operating_guidance(workspace):
    data = (Path(workspace) / "tools/OPERATING.md").read_bytes()
    return data.decode("utf-8"), hashlib.sha256(data).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--model-url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--wall-seconds", type=int, default=0)
    p.add_argument("--max-summaries", type=int, default=5)
    p.add_argument("--allow-model-finish", action="store_true")
    args = p.parse_args()
    if args.wall_seconds < 0 or args.max_summaries < 0 or (args.wall_seconds == 0 and args.max_summaries == 0):
        p.error("Provide a positive --wall-seconds or a positive --max-summaries")

    evaluator_token = os.environ.pop(FINALIZE_ENV, None)
    workspace = args.workspace.resolve()
    session = json.loads((workspace / ".session.json").read_text())
    if session.get("profile") not in {"robocasa_native12", "robocasa_joint_actuator"}:
        raise ValueError("wrong workspace profile")
    run = args.run_dir.resolve()
    run.mkdir(parents=True, exist_ok=True)
    scratch = workspace / ".runtime/tmp"
    scratch.mkdir(parents=True, exist_ok=True)

    prompt = (workspace / "task.md").read_text()
    guidance, guidance_sha256 = operating_guidance(workspace)
    prompt += "\n" + guidance + "\n"
    if args.allow_model_finish:
        prompt += (
            "\nUse the native Bash and Read tools in this private workspace. Read AGENTS.md first. "
            "Write your own task-specific scratch Python scripts when useful. "
            f"The interpreter for all tools is {args.python}. "
            "Read every emitted observation image, inspect measured results, and decide your next action. "
            "When you decide to end, call tools/finish.py with your reason. No outside task files or reset.\n"
        )
    else:
        prompt += (
            "\nUse the native Bash and Read tools in this private workspace. Read AGENTS.md first. "
            "Write your own task-specific scratch Python scripts when useful. "
            f"The interpreter for all tools is {args.python}. "
            "Read every emitted observation image, inspect measured results, and decide your next action. "
            "Keep trying from the current state. If an approach fails, inspect the result and try another feasible step. "
            "The simulator determines when the task is complete. Do not reset the episode or use outside task files.\n"
        )
    (run / "prompt.txt").write_text(prompt)

    origin = args.model_url.rstrip("/")
    if origin.endswith("/v1"):
        origin = origin[:-3]
    transport, proxy_origin = start_transport(
        origin, run / 'transport_errors', session_id=session['session_id'], policy_model=args.model,
    )
    summary_cfg = load_summary_config()

    env = {
        **os.environ,
        "EMBODIED_OPENAI_BASE_URL": proxy_origin,
        "QWEN_MODEL": args.model,
        "HEXA_AGENT_WALL_SECONDS": str(args.wall_seconds),
        "HEXA_MAX_SUMMARIES": str(args.max_summaries),
        "HEXA_AGENT_RETRY_POLICY": json.dumps(retry_policy(args.wall_seconds)),
        "HEXA_BACKEND_OUTPUT_BUDGET": os.environ.get("HEXA_BACKEND_OUTPUT_BUDGET", "1"),
        "ROBOT_PI_CONTEXT_WINDOW": os.environ.get("ROBOT_PI_CONTEXT_WINDOW", "262144"),
        "ROBOT_PI_MAX_TOKENS": os.environ.get("ROBOT_PI_MAX_TOKENS", "8192"),
        "ROBOT_PI_RESERVE_TOKENS": os.environ.get("ROBOT_PI_RESERVE_TOKENS", "16384"),
        "ROBOT_PI_KEEP_RECENT_TOKENS": os.environ.get("ROBOT_PI_KEEP_RECENT_TOKENS", "16000"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "ROBOT_WORKSPACE": str(workspace),
        "TMPDIR": str(scratch),
    }
    env.pop("ROBOT_PI_SEGMENT_TOKENS", None)

    manifest = {
        "summary_model": summary_cfg["model"] if summary_cfg else None,
        "summary_model_fallback": None,
        "profile": session["profile"],
        "agent": "native pi coding agent",
        "model": args.model,
        "model_url": origin,
        "session_id": session["session_id"],
        "wall_seconds": args.wall_seconds or None,
        "max_summaries": args.max_summaries or None,
        "precision_provenance": {
            "router_session_key": 'hexashell:' + session['session_id'],
            "per_request_records": 'model_requests/',
        },
        "generic_tools": {
            "feedback_profile": "measured-results-v1",
            "operating_guidance_sha256": guidance_sha256,
            "guidance_placement": "initial user prompt",
            "physical_controller_changed": False,
        },
        "filesystem": {
            "profile": "workspace-allowlist-v1",
            "private_pid_namespace": True,
            "host_root_bound": False,
            "evaluator_or_other_runs_mounted": False,
            "model_can_write_raw_traces": False,
            "missing_bwrap_or_changed_native_launch": "fail closed",
        },
        "transport": {
            "retries": retry_policy(args.wall_seconds),
            "retry_end_condition": "episode lifecycle",
            "raw_errors": "transport_errors/",
        },
        "output_budget": "backend context remainder" if env["HEXA_BACKEND_OUTPUT_BUDGET"] == "1" else "pi model metadata",
        "length_recovery": {
            "extension": "native pi turn_end boundary",
            "max_nudges": None,
            "genuine_stop_continued": False,
            "tools_executed_by_hook": 0,
        },
        "bash_tool_timeout_seconds": 600,
        "terminal_reasons": ["summary_limit", "official_success", "official_horizon"],
        "continuation": {
            "extension": "native pi turn_end boundary (task_continuation)",
            "after": "normal model stop",
            "tools_executed_by_hook": 0,
        },
        "limits": {k: v for k, v in env.items() if k.startswith("ROBOT_PI_")},
    }
    prompt_receipt = workspace / "task_prompt.json"
    manifest["task_notes"] = json.loads(prompt_receipt.read_text()) if prompt_receipt.exists() else {
        "input_protocol": "legacy-file-only-notes",
        "skill": False,
        "placement": "not automatically included in initial task card",
    }
    if summary_cfg:
        manifest["summary_policy"] = {
            "model": summary_cfg["model"],
            "router": summary_cfg["url"],
            "fallback": None,
        }
    (run / "agent_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    def interrupted(sig, frame):
        raise InterruptedError(f"agent worker received signal {sig}")

    previous_handlers = {sig: signal.signal(sig, interrupted) for sig in
                         (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)}
    process = None
    with (run / "agent.stdout").open("w") as out, (run / "agent.stderr").open("w") as err:
        try:
            process = subprocess.Popen(
                [args.python, str(PI), "--workspace", str(workspace), "--case-dir", str(run)],
                cwd=workspace, env=env, stdin=subprocess.PIPE, text=True,
                stdout=out, stderr=err, start_new_session=True,
            )
            process.communicate(input=prompt, timeout=args.wall_seconds or None)
        except (subprocess.TimeoutExpired, KeyboardInterrupt, InterruptedError) as exc:
            reason = "agent_wall_timeout" if isinstance(exc, subprocess.TimeoutExpired) else "agent_interrupted"
            write_receipt(run / "infrastructure.json", {"reason": reason, "scored": False, "wall_seconds": args.wall_seconds})
            if process is not None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait(timeout=10)
                    except (ProcessLookupError, subprocess.TimeoutExpired):
                        pass
                except ProcessLookupError:
                    pass
            raise
        finally:
            transport.shutdown()
            transport.server_close()
            if summary_cfg:
                summaries = []
                for receipt in sorted((run / "model_requests").glob("*.json")):
                    entry = json.loads(receipt.read_text())
                    if entry.get("route") == "summary":
                        summaries.append({"receipt": receipt.name, **entry})
                manifest["summary_requests"] = summaries
                write_receipt(run / "agent_manifest.json", manifest)
            for sig, handler in previous_handlers.items():
                signal.signal(sig, handler)

    rows = [json.loads(line) for line in (run / "agent.stdout").read_text().splitlines()
            if line.startswith('{"type": "result"')]
    result = rows[-1] if rows else None
    model_finished = (workspace / ".runtime/model_finished.json").exists()
    summary_limit = read_summary_limit(run, args.max_summaries)
    if summary_limit:
        write_receipt(run / "summary_limit_receipt.json", summary_limit)
    if not summary_limit and (process.returncode or not model_finished):
        write_receipt(run / "infrastructure.json", {
            "reason": "agent_exit_without_terminal_state",
            "returncode": process.returncode,
            "result": result,
            "scored": False,
        })
        raise SystemExit(process.returncode or 1)
    if summary_limit and not model_finished:
        try:
            identity = finish_from_evaluator(
                workspace, session, evaluator_token, summary=summary_limit, limit=args.max_summaries,
            )
        except (OSError, ValueError, RuntimeError) as exc:
            write_receipt(run / "infrastructure.json", {
                "reason": "agent_final_score_failed",
                "scored": False,
                "error": f"{type(exc).__name__}: {exc}",
            })
            raise
        write_receipt(run / "finish_receipt.json", {**identity, "source": "summary_limit"})


if __name__ == "__main__":
    main()
