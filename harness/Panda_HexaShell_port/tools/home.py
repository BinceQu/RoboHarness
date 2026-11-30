"""Lift (if low) and bring the arm back to its start pose relative to the base.  Returns a
Homing.  The gripper is left as it is.

Run: python tools/home.py '{...}'; --schema prints arguments.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.cli import main

if __name__ == "__main__":
    main('home')
