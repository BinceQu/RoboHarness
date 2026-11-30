#!/usr/bin/env python3
"""Run R1 Pro BEHAVIOR-V2 parity cases in parallel for either official benchmark arm."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PROMPT_MANIFEST = REPO / "prompt/R1_pro/manifest.json"
DEFAULT_OFFSETS = {
    "statefix-230k-summary": 15000,
    "ckpt317-xhigh-256k-301": 6000,
}


def default_profile() -> Path:
    for name in ("profile.local.json", "profile.lab.json", "profile.example.json"):
        cand = HERE / name
        if cand.is_file():
            return cand
    return HERE / "profile.example.json"


def select_cases(all_cases, tasks, case_ids, limit):
    selected = list(all_cases)
    if case_ids:
        wanted = set(case_ids)
        selected = [c for c in selected if c["case_id"] in wanted]
    if tasks and tasks != ["all"]:
        wanted = set(tasks)
        selected = [c for c in selected if c["task"] in wanted or c["task_name"] in wanted]
    if limit is not None:
        selected = selected[:limit]
    return selected


def latest_result(case_dir: Path):
    if not case_dir.is_dir():
        return None
    for att in reversed(sorted(x for x in case_dir.iterdir() if x.is_dir() and x.name.startswith("attempt-"))):
        comp = att / "comparison.json"
        if comp.is_file():
            return json.loads(comp.read_text())
    return None


def run_one(case: dict, gpu: int, port_offset: int, out_dir: Path, args: argparse.Namespace, runner_python: str):
    cid = case["case_id"]
    existing = latest_result(out_dir / cid)
    if existing is not None:
        return cid, existing

    cmd = [
        runner_python, "-u", str(HERE / "run_case.py"),
        "--arm", args.arm,
        "--case-id", cid,
        "--profile", str(args.profile.resolve()),
        "--out-dir", str(out_dir),
        "--gpu", str(gpu),
        "--port-offset", str(port_offset),
        "--agent", args.agent,
    ]
    if args.video:
        cmd.append("--video")
    if args.max_ticks:
        cmd += ["--max-ticks", str(args.max_ticks)]

    log_dir = out_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    with (log_dir / f"{cid}.log").open("w") as log:
        proc = subprocess.run(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT)

    res = latest_result(out_dir / cid)
    if res is not None:
        return cid, res
    return cid, {"case_id": cid, "scored": False, "q": None, "finish_reason": f"exit_{proc.returncode}"}


def write_summary(out_dir: Path, arm: str, cases: list[dict], results: dict[str, dict]):
    scored = [r for r in results.values() if r and r.get("q") is not None]
    mean = sum(float(r["q"]) for r in scored) / len(scored) if scored else None
    summary = {
        "updated_at": time.time(),
        "arm": arm,
        "total": len(cases),
        "completed": len(results),
        "scored": len(scored),
        "full_scores": sum(1 for r in scored if float(r["q"]) >= 1.0),
        "mean_q": round(mean, 6) if mean is not None else None,
        "cases": {c["case_id"]: results.get(c["case_id"]) for c in cases},
    }
    tmp = out_dir / ".summary.json.tmp"
    tmp.write_text(json.dumps(summary, indent=2) + "\n")
    tmp.replace(out_dir / "summary.json")
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", required=True, choices=("statefix-230k-summary", "ckpt317-xhigh-256k-301"))
    ap.add_argument("--profile", type=Path, default=default_profile())
    ap.add_argument("--tasks", nargs="+", default=["all"], help="Task IDs (e.g. task00 task01) or task names, or 'all'")
    ap.add_argument("--case-ids", nargs="+", help="Explicit case IDs")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--gpus", nargs="+", type=int)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--port-offset", type=int, help="Base port offset added to manifest ports")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--label", default="repro")
    ap.add_argument("--agent", choices=("pi", "none"), default="pi")
    ap.add_argument("--max-ticks", type=int, help="Optional non-scoring smoke override")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    manifest = json.loads(PROMPT_MANIFEST.read_text())
    key = "cases_statefix_230k_summary" if args.arm == "statefix-230k-summary" else "cases_ckpt317_xhigh_256k_301"
    bench = manifest["benchmarks"][f"behavior-v2-{args.arm}"]
    cases = select_cases(manifest[key], args.tasks, args.case_ids, args.limit)
    if not cases:
        raise SystemExit("No matching cases selected")

    if args.dry_run:
        print(json.dumps({
            "benchmark": f"behavior-v2-{args.arm}",
            "arm": args.arm,
            "action_model": bench["action_model"],
            "summary_model": bench["summary_model"],
            "summary_xhigh": bench["summary_xhigh"],
            "official_mean_q": bench["official_mean_q"],
            "selected_cases": len(cases),
            "tasks": sorted({c["task"] for c in cases}),
            "case_ids": [c["case_id"] for c in cases],
            "workspace": str(REPO / "harness/R1_pro"),
            "prompt_manifest": str(PROMPT_MANIFEST),
        }, indent=2))
        return

    profile = json.loads(args.profile.read_text())
    gpus = args.gpus or profile.get("gpus") or [0]
    base_offset = args.port_offset if args.port_offset is not None else DEFAULT_OFFSETS[args.arm]
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_dir = (args.out or REPO / "runs" / f"behavior-v2-{args.arm}-{args.label}-{stamp}").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "selected_cases.json").write_text(json.dumps(cases, indent=2) + "\n")

    results = {}
    write_summary(out_dir, args.arm, cases, results)
    ws_env = Path(profile.get("workspace_env") or (REPO / "harness/R1_pro")).expanduser()
    cand_py = ws_env / ".venv/bin/python"
    runner_py = str(cand_py) if cand_py.is_file() else sys.executable
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {}
        for idx, case in enumerate(cases):
            gpu = gpus[idx % len(gpus)]
            futs[pool.submit(run_one, case, gpu, base_offset, out_dir, args, runner_py)] = case
        for fut in as_completed(futs):
            cid, res = fut.result()
            results[cid] = res
            s = write_summary(out_dir, args.arm, cases, results)
            print(f"[{s['completed']}/{s['total']}] {cid}: q={res.get('q')} steps={res.get('steps')}/{res.get('max_ticks')} reason={res.get('finish_reason')}", flush=True)

    final = write_summary(out_dir, args.arm, cases, results)
    print(json.dumps({"out_dir": str(out_dir), "arm": args.arm, "scored": final["scored"], "full_scores": final["full_scores"], "mean_q": final["mean_q"]}, indent=2))


if __name__ == "__main__":
    main()
