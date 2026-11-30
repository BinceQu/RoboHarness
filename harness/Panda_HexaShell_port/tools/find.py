"""Outline objects in one camera's current picture with SAM3.

cam: 'left', 'right' or 'wrist'.  text: a short noun phrase ('red mug'); returns every
instance found, best first.  at=(x, y): the object under that pixel.  points=[(x, y), ...]
with labels=[1, 0, ...] (1 = on the object, 0 = not on it).  box=(x0, y0, x1, y1).
Returns a list of Mask.

Run: python tools/find.py '{...}'; --schema prints arguments.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.cli import main

if __name__ == "__main__":
    main('find')
