"""The robot now: grasp point and angles, gripper and holding, base position and heading,
distance from the arm's start pose; the step budget.

Run: python tools/state.py '{...}'; --schema prints arguments.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.cli import main

if __name__ == "__main__":
    main('state')
