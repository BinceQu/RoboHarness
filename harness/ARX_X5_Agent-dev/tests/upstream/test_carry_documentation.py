"""Guard the agent-visible distinction between current coordinates and output fields."""

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def test_carry_schema_doc_requires_current_held_coordinates():
    tree = ast.parse((ROOT / "tools/carry_held_object.py").read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                    and n.name == "carry_held_object")
    doc = ast.get_docstring(function)
    assert "CURRENT world position" in doc
    assert "horizontal move, rotation or slip" in doc
    assert "not an accepted input argument" in doc
    assert "wrist_yaw_change_deg" not in [a.arg for a in function.args.args]
    assert "both\ngive the same offset" not in doc


def test_carry_catalog_matches_schema_doc():
    line = next(s for s in (ROOT / "tools/README.md").read_text().splitlines()
                if s.startswith("| `carry_held_object` |"))
    assert "CURRENT world XY" in line
    assert "Remeasure after horizontal motion, rotation or slip" in line
    assert "OUTPUT ONLY, not an input" in line


def test_carry_default_height_is_not_verified_insertion():
    tree = ast.parse((ROOT / "tools/carry_held_object.py").read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                    and n.name == "carry_held_object")
    doc = ast.get_docstring(function)
    assert "1 cm above" in doc
    assert "not verified contact" in doc
    assert "not a precision insertion" in doc
    assert "release: false" in doc
    assert "object can pivot or slip" in doc
    assert "so the object does not turn" not in doc
    assert "omit to lower until the held object touches" not in doc


def test_carry_catalog_discloses_standoff_and_insertion_limit():
    line = next(s for s in (ROOT / "tools/README.md").read_text().splitlines()
                if s.startswith("| `carry_held_object` |"))
    assert "1 cm above" in line
    assert "not verified contact" in line
    assert "not a precision insertion" in line
    assert "release: false" in line
    assert "object can pivot or slip" in line
