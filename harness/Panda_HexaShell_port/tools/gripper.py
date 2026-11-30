"""Open or close the gripper: 'open', 'close', 'light' or 0..1 (1 = fully open, 8 cm between
the pads).  Returns a Grip (.holding: True when the fingers stopped on something, False,
None while they are still moving; .width_m).  Closing keeps squeezing until changed;
'light' closes, then sets the fingers a little under what they stopped on (small soft food:
squeezed hard, it slides out along the fingers while carried).

Run: python tools/gripper.py '{...}'; --schema prints arguments.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.cli import main

if __name__ == "__main__":
    main('gripper')
