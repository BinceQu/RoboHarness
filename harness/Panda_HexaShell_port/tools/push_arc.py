"""Push a hinged part the hand touches (a lid, a head, a door's free edge) by up to ``angle``
degrees around its hinge, the line through ``center`` along ``axis`` (as for arc).  The hand
first goes along ``push`` (a direction into the part; None: along the hand's circle about the
hinge, the way the angle turns) until it meets the part, then keeps pressing ``press`` m
(0.01-0.05) past where it is, leaned ``tilt`` degrees (0-60) from ``push`` toward the way the
part turns, the push turning with the part as the hand's track shows it turn; it presses
harder while the part turns slowly.  Nothing needs to be held.  Returns a Push
(.turned: degrees the hand went around the hinge, .stop: 'angle' when it got all the way,
else 'stalled', 'slid', 'no touch', 'jammed', 'stretched', ...); raises NotExecuted when it
did not start.

Run: python tools/push_arc.py '{...}'; --schema prints arguments.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.cli import main

if __name__ == "__main__":
    main('push_arc')
