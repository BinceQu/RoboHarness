"""Swing the grasp point by ``angle`` degrees around the line through ``center`` along
``axis`` ('x', 'y', 'z' or a direction), turning the hand with it by the same angle about
the same axis - the path of a door handle about its hinge.  + turns counter-clockwise seen
from the axis's tip (about 'z': seen from above, so a point ahead of ``center`` swings to
the left).  speed as for goto, but holding something 0.25 m or more from the line (a door's
handle) it defaults to 0.1 until arcs holding it have turned it 30 degrees about that line:
faster, the bar slips out of the fingers as the door starts to open.  Returns a Move;
raises NotExecuted when the arc leaves the arm's reach.  At most 180 degrees at a time.

Run: python tools/arc.py '{...}'; --schema prints arguments.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.cli import main

if __name__ == "__main__":
    main('arc')
