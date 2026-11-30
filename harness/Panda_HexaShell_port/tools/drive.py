"""Drive the base: ``forward`` / ``left`` (m) and ``turn`` (degrees, + to the left) from
where it is, or ``to=(x, y)`` and/or ``heading=`` (degrees) in the start frame.  The arm
keeps its pose relative to the base (it moves with it).  ``turn`` with ``about=(x, y)``
turns the base about that floor point of the start frame instead of about itself: the base
and the hand go round it on circles (with the hand closed on a door's handle and ``about`` at
its hinge, the door swings with them).  dry_run=True only says where the base and the hand
would end (and, with ``about``, which way the hand first goes): no motion, no steps.
Returns a Drive (.reached, .blocked, .at, .heading).

Run: python tools/drive.py '{...}'; --schema prints arguments.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.cli import main

if __name__ == "__main__":
    main('drive')
