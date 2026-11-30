"""Receipts and the evaluator's authenticated terminal action."""
import fcntl
import json
import os
from pathlib import Path
import socket
import tempfile
import uuid

FINALIZE_ENV = "HEXA_EVALUATOR_FINISH_TOKEN"
FINAL_REASON = "Native pi model returned a final reply; raw reply and thinking in agent trace"


def summary_reason(limit: int) -> str:
    return f"Segment {limit + 1} reached the next Pi compaction boundary after {limit} committed summaries"


SUMMARY_REASON = summary_reason(5)


def write_receipt(path, value):
    path = Path(path)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                                     prefix="." + path.name + ".", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def retry_policy(wall_seconds):
    # An episode with no wall-time budget retries for its process lifetime.
    max_retries = (wall_seconds + 127) // 128 + 7 if wall_seconds else (1 << 53) - 1
    return {
        "enabled": True,
        "baseDelayMs": 2000,
        "maxAgentDelayMs": 128000,
        "maxRetries": max_retries,
        "provider": {"timeoutMs": 3600000, "maxRetries": 0},
    }


def finish_from_evaluator(workspace, binding, evaluator_token, *, summary, limit):
    limit = int(limit)
    if limit <= 0 or not summary or (summary.get("completed_summaries"), summary.get("segment")) != (limit, limit + 1):
        raise ValueError(f"evaluator finish requires the {limit}-summary boundary")
    if not evaluator_token:
        raise RuntimeError("missing evaluator finish identity")
    from .backend import wire

    runtime = workspace / ".runtime"
    if runtime.is_symlink() or not runtime.is_dir():
        raise ValueError("invalid workspace runtime directory")
    flags = os.O_CREAT | os.O_WRONLY | os.O_NOFOLLOW
    lock = os.open(runtime / "control.lock", flags, 0o600)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cursor = runtime / "sequence.json"
        pending = runtime / "pending.json"
        if cursor.is_symlink() or pending.exists() or pending.is_symlink():
            raise ValueError("previous action acknowledgement is uncertain")
        sequence = json.loads(cursor.read_text())["sequence"] if cursor.is_file() else 0
        args = {"finish_kind": "summary_limit", "completed_summaries": limit}
        request = {
            "op": "agent_final",
            "args": args,
            "session_id": binding["session_id"],
            "token": binding["token"],
            "evaluator_token": evaluator_token,
            "request_id": uuid.uuid4().hex,
            "expected_sequence": sequence,
        }
        sock = Path(binding["socket"])
        if sock.parent != Path("/var/tmp") or not sock.name.startswith("hexagent-") or sock.is_symlink():
            raise ValueError("invalid episode socket")
        with socket.socket(socket.AF_UNIX) as conn:
            conn.settimeout(30)
            conn.connect(str(sock))
            wire.send(conn, request)
            reply = wire.recv(conn)
        if reply.get("ok") is not True:
            raise RuntimeError(reply.get("error", "backend rejected final reply"))
        if reply.get("value") != {"session_id": binding["session_id"], "sequence": sequence}:
            raise ValueError("finish acknowledgement has the wrong identity")
        return reply["value"]
    finally:
        os.close(lock)


def read_summary_limit(run, limit):
    sessions = Path(run) / "pi-sessions"
    path = sessions / "summary-limit.json"
    if not path.is_file() or limit <= 0:
        return None
    receipt = json.loads(path.read_bytes())
    expected = receipt.get("last_compaction_ids")
    if (receipt.get("completed_summaries") != limit or receipt.get("limit") != limit
            or receipt.get("segment") != limit + 1 or not isinstance(expected, list)
            or len(expected) != limit or any(not isinstance(item, str) for item in expected)
            or len(set(expected)) != limit):
        raise ValueError("Invalid summary limit receipt")
    files = list(sessions.glob("*.jsonl"))
    if len(files) != 1 or files[0].is_symlink():
        raise ValueError("Summary limit must refer to one durable Pi session")
    with files[0].open("rb") as stream:
        header = json.loads(next(stream))
        if header.get("type") != "session" or header.get("id") != receipt.get("pi_session_id"):
            raise ValueError("Summary limit receipt/session identity mismatch")
        observed = [row["id"] for raw in stream if (row := json.loads(raw)).get("type") == "compaction"]
    if observed != expected:
        raise ValueError("Summary limit receipt differs from the durable Pi compaction list")
    return {**receipt, "session_file": files[0].name}


def native_terminal_ready(root):
    """Require a native terminal score and the matching completed control acknowledgement."""
    root = Path(root)
    path = root / "private/score.json"
    if not path.is_file():
        return False
    score = json.loads(path.read_bytes())
    if score.get("scored") is not True or score.get("reason") not in {"official_success", "official_horizon"}:
        return False
    runtime = root / "workspace/.runtime"
    pending = runtime / "pending.json"
    if pending.exists() or pending.is_symlink():
        return False
    cursor = runtime / "sequence.json"
    if not cursor.is_file() or cursor.is_symlink():
        return False
    contract = json.loads((root / "private/contract.json").read_bytes())
    step = score.get("step")
    period = contract.get("substeps_per_control")
    return (type(step) is int and type(period) is int
            and score.get("session_id") == contract.get("session_id")
            and json.loads(cursor.read_bytes()).get("sequence") == step * period)
