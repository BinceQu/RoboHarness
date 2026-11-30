"""Keep a manifest case identity distinct from the simulator's layout key."""
from pathlib import Path
import hashlib


def expected_env_layout_id(row, task, host_seed):
    if task == "imitate_sorting_sequence" and row.get("official_seed") is not None:
        seed, lid = int(row["official_seed"]), int(row["official_layout_id"])
        if seed != int(host_seed):
            raise ValueError("Seed-bound case outside the host seed")
        if int(row["layout_id"]) != 300000 + 1000 * seed + lid:
            raise ValueError("Seed-bound case layout encoding mismatch")
        return lid
    return int(row["layout_id"])


def validate_scored_layout(row, task, host_seed, actual_layout_id, seed_info, actual_eval_seed):
    expected = expected_env_layout_id(row, task, host_seed)
    if int(actual_eval_seed) != int(host_seed):
        raise ValueError("Scored eval seed mismatch")
    if int(actual_layout_id) != expected:
        raise ValueError(f"Scored layout mismatch: expected {expected}, got {actual_layout_id}")
    # Recheck the exact files used by reset. A valid alias is never sufficient by itself.
    selected = Path(seed_info[expected]["scene_layout"])
    declared = Path(row["layout_path"])
    for path in (selected, declared):
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["layout_sha256"]:
            raise ValueError("Scored layout content mismatch")
    return {"layout_id": expected, "case_layout_id": int(row["layout_id"]), "eval_seed": int(host_seed)}
