"""Generic motion advice must not override task-specific height constraints."""

import ast
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("arm", ["left", "right"])
def test_adjust_schema_does_not_require_lifting_for_every_task(arm):
    name = f"adjust_{arm}_eef_pose_in_head_frame"
    tree = ast.parse((ROOT / "tools" / f"{name}.py").read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                    and n.name == name)
    doc = ast.get_docstring(function)
    assert "No collision checking" in doc
    assert "only when the task permits lifting" in doc
    assert "Do not lift merely to verify a grasp" in doc
    assert "current wrist/head images" in doc
    assert "lift before moving across the table" not in doc


def test_workspace_grasp_verification_respects_height_constraints():
    text = (ROOT / "README.md").read_text()
    assert "only when the task permits lifting" in text
    assert "Do not lift merely to verify a grasp" in text
    assert "task-permitted motion" in text
