"""Evaluator bridge for ShadowHand (3 tasks) and SharpaWave (2 tasks)."""
from .tasks import FLAGSHIP_TASKS, get_task_spec, list_flagship_tasks

__all__ = ["FLAGSHIP_TASKS", "get_task_spec", "list_flagship_tasks"]
