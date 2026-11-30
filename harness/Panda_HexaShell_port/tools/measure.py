"""Measure an object in 3-D from the depth of the cameras that see it.

target: words ('red mug'), a Mask, (cam, (x, y)), a list of Masks of the same object in
different cameras, or a Thing measured before (re-measured where it is now).  cams: 'auto'
(every camera that sees it) or a list of names.  Returns a Thing (.center, .top, .size,
.grip_yaw, .views).  Only the surfaces the cameras see are measured.

Run: python tools/measure.py '{...}'; --schema prints arguments.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.cli import main

if __name__ == "__main__":
    main('measure')
