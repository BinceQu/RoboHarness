"""Self-contained registry of the 5 flagship dexterous tasks (3 ShadowHand + 2 SharpaWave)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class FlagshipTaskEntry:
    task_id: str
    harness: str
    hand_family: str
    action_dim: int
    prompt_relpath: str
    summary: str


FLAGSHIP_TASKS: Dict[str, FlagshipTaskEntry] = {
    "robopianist_fur_elise": FlagshipTaskEntry(
        task_id="robopianist_fur_elise",
        harness="ShadowHand",
        hand_family="shadow",
        action_dim=52,
        prompt_relpath="prompt/ShadowHand/robopianist_fur_elise.txt",
        summary="Dual 26-DoF Shadow Hands playing Beethoven's Fur Elise on an 88-key hinged concert grand piano.",
    ),
    "calligraphy_brush_yong": FlagshipTaskEntry(
        task_id="calligraphy_brush_yong",
        harness="ShadowHand",
        hand_family="shadow",
        action_dim=26,
        prompt_relpath="prompt/ShadowHand/calligraphy_brush_yong.txt",
        summary="Single 26-DoF Shadow Hand writing 5-stroke calligraphy 'Yong' on thin Xuan paper with vertical brush (< 3 deg).",
    ),
    "table_edge_card_slide_pinch": FlagshipTaskEntry(
        task_id="table_edge_card_slide_pinch",
        harness="ShadowHand",
        hand_family="shadow",
        action_dim=26,
        prompt_relpath="prompt/ShadowHand/table_edge_card_slide_pinch.txt",
        summary="Single 26-DoF Shadow Hand sliding a flat EMV bank card over the table edge and thumb-index pinching it.",
    ),
    "single_hand_bottle_unscrew": FlagshipTaskEntry(
        task_id="single_hand_bottle_unscrew",
        harness="SharpaWave",
        hand_family="sharpa_wave",
        action_dim=28,
        prompt_relpath="prompt/SharpaWave/single_hand_bottle_unscrew.txt",
        summary="Single 28-DoF Sharpa Wave hand bracing a threaded mineral-water bottle and unscrewing its cap >= 1000 deg.",
    ),
    "inhand_baoding_walnuts": FlagshipTaskEntry(
        task_id="inhand_baoding_walnuts",
        harness="SharpaWave",
        hand_family="sharpa_wave",
        action_dim=22,
        prompt_relpath="prompt/SharpaWave/inhand_baoding_walnuts.txt",
        summary="Fixed palm-up 22-DoF Sharpa Wave hand rotating two 46 mm wenwan walnuts >= 1080 deg with zero wrist motion.",
    ),
}


def list_flagship_tasks() -> List[Dict[str, Any]]:
    return [
        {
            "task_id": e.task_id,
            "harness": e.harness,
            "hand_family": e.hand_family,
            "action_dim": e.action_dim,
            "prompt_relpath": e.prompt_relpath,
            "summary": e.summary,
        }
        for e in FLAGSHIP_TASKS.values()
    ]


def get_task_spec(task_id: str) -> FlagshipTaskEntry:
    if task_id not in FLAGSHIP_TASKS:
        raise KeyError(f"Unknown flagship task {task_id!r}. Valid: {sorted(FLAGSHIP_TASKS)}")
    return FLAGSHIP_TASKS[task_id]


def load_backend_task(task_id: str):
    """Instantiate the self-contained MuJoCo `DexTask` directly from `eval/dex/sim/` (ZERO external repos!)."""
    entry = get_task_spec(task_id)
    from eval.dex.sim.tasks_shadow import (
        CalligraphyBrushYongTask,
        RoboPianistFurEliseTask,
        TableEdgeCardSlidePinchTask,
    )
    from eval.dex.sim.tasks_sharpa import (
        InHandBaodingWalnutsTask,
        SingleHandBottleUnscrewTask,
    )

    cls_map = {
        "robopianist_fur_elise": RoboPianistFurEliseTask,
        "calligraphy_brush_yong": CalligraphyBrushYongTask,
        "table_edge_card_slide_pinch": TableEdgeCardSlidePinchTask,
        "single_hand_bottle_unscrew": SingleHandBottleUnscrewTask,
        "inhand_baoding_walnuts": InHandBaodingWalnutsTask,
    }
    task = cls_map[task_id]()
    prompt_path = REPO_ROOT / entry.prompt_relpath
    if prompt_path.is_file():
        task.instruction = prompt_path.read_text(encoding="utf-8").strip()
    return task
