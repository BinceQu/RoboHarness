"""Plain JSON CLI into the local workspace's persistent action worker.

The worker preserves RGB-D/track/plan state between separate Bash processes.
It imports the exact visible tools/NAME.py algorithm. Only its yielded joint
commands cross the evaluator boundary. There is no remote macro-tool service.
"""

import argparse
import json
import socket
import sys
from pathlib import Path
from tools.util.settings import settings
from tools.util.receipt import without_ok


# Shared-cohort waiting does not consume the worker's active-time budget. Keep
# this transport deadline aligned with the outer Bash two-hour wall limit.
DEFAULT_REQUEST_TIMEOUT_SECONDS = 7200


def request(payload, timeout=DEFAULT_REQUEST_TIMEOUT_SECONDS):
    root = Path(settings()["workspace"])
    import hashlib

    address = "\0arx-x5-" + hashlib.sha256(str(root.resolve()).encode()).hexdigest()
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(timeout)
        connection.connect(address)
        connection.sendall(json.dumps(payload, allow_nan=False).encode() + b"\n")
        stream = connection.makefile("rb")
        line = stream.readline(32 * 1024 * 1024)
        if not line.endswith(b"\n"):
            raise RuntimeError("Incomplete workspace worker response")
    result = json.loads(line)
    return without_ok(result) if payload.get("method") == "call" else result


def run_cli(name, function=None):
    parser = argparse.ArgumentParser(
        description=(function.__doc__ if function else name)
    )
    parser.add_argument(
        "arguments", nargs="?", default=None, help="JSON object, or - for stdin (also read when piped)"
    )
    parser.add_argument(
        "--schema", action="store_true", help="Show this tool's contract and signature"
    )
    parser.add_argument(
        "--full", action="store_true", help="Print the complete result instead of the short view"
    )
    args = parser.parse_args()
    if args.schema:
        import inspect

        print(
            json.dumps(
                {
                    "tool": name,
                    "signature": str(inspect.signature(function)),
                    "description": function.__doc__,
                }
            )
        )
        return
    raw = args.arguments
    if raw is None:
        # `cat args.json | tool.py` ran the tool with {} and moved nothing for 3 steps (Qwen pour_by_language-1
        # 11-03): read piped JSON when no argument is given.
        raw = ""
        if not sys.stdin.isatty():
            import select
            # Never block on an inherited stdin that stays open without data.
            if select.select([sys.stdin], [], [], 0.5)[0]:
                raw = sys.stdin.read()
        raw = raw if raw.strip() else "{}"
    elif raw == "-":
        raw = sys.stdin.read()
    arguments = json.loads(raw)
    if not isinstance(arguments, dict):
        parser.error("arguments must be a JSON object")
    result = request({"method": "call", "tool": name, "arguments": arguments})
    if args.full:
        printed = result
    else:
        from tools.util.compact import compact

        printed = compact(result, settings()["workspace"], name)
    print(json.dumps(printed, ensure_ascii=False, allow_nan=False), flush=True)
    # The JSON is the result, including any "error"; a non-zero exit made agent
    # wrappers drop the printed JSON and re-run motions that had already happened.
