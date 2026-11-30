"""Move the grasp point (between the finger pads) to ``xyz`` with the given angles, in a
straight line.

xyz: a point in the start frame; ``by=(dx, dy, dz)`` moves relative to it (or to the current
point when xyz is None).  pitch/yaw/roll (degrees) left out keep the ones last asked for:
pitch 0 points level, 90 straight down; yaw is the heading of the pointing direction (0
forward along +x, 90 to the left); pointing straight down, yaw turns the fingers about the
vertical (yaw 0 closes them along y, yaw 90 along x); roll turns them about the pointing
direction.  grip: an opening ('open', 'close' or 0..1) the gripper starts moving to as the
motion starts: 0 / 'close' closes, 1 / 'open' opens; None or omitted preserves the current
gripper goal. For a carry after closing, omit grip; grip=1 opens during the move.
speed: at most this many m/s (0.01 to 0.25, the most and the default), the
turning slowed in proportion.  dry_run=True only checks reachability (no motion, no steps).
Returns a Move (.ok, .reached, .blocked, .at, .angles, .steps).  A pose the arm cannot reach
from where the base is raises NotExecuted (nothing moves); a dry run reports it instead.

Run: python tools/goto.py '{...}'; --schema prints arguments.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.cli import main

if __name__ == "__main__":
    main('goto')
