"""Attach the current picture(s) to this cell's result, so you can see them.

cams: 'left', 'right', 'wrist', a list of them, or 'all'.  grid=True: coordinate grid with
pixel labels.  marks: points to draw, each (x, y) or (x, y, 'label'), or 3-D points as
('world', (x, y, z), 'label').  masks: Masks or Things to outline.  crop=(x0, y0, x1, y1) and
zoom (e.g. 3): enlarge a region; labels keep the full picture's pixel coordinates.
tile=True: the cameras side by side in one image.  Pictures are taken at the moment of the
call.

Run: python tools/look.py '{...}'; --schema prints arguments.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.cli import main

if __name__ == "__main__":
    main('look')
