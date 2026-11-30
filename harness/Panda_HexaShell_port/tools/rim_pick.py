"""Pick a round open dish (a bowl, a deep plate, a pot without handles) by the near side of
its rim: ``target`` is what measure takes (a Thing, a Mask, words, (cam, (x, y))) or a point
(x, y, z) on it.  From the depth points around it, it finds the rim's outer edge on the side
facing the base and its height, then comes down at ``pitch`` degrees (30-60), roll 90, onto
a point ``inset`` m in from that edge and ``under`` m under the rim's top, pinches the wall,
checks the fingers closed on it (if not, once more nearer the edge) and lifts ``lift`` m.
The dish hangs level from the pinch while the hand keeps that pitch and roll: carry it so,
and set it down by moving the hand, not by turning it.  The dish within 50 degrees of the
base's heading and the base about 0.6 m from its middle (else it says how to drive).
outer=True takes the outermost rim on that side, not the highest: a stack's bottom dish (a
smaller dish set in it shows its rim higher, a little further in, and is what it would
pinch).  dry_run=True says where it would pinch and whether the arm gets there.  Returns a RimPick
(.holding, .width_m, .center, .radius, .top, .pinch); raises NotExecuted when it did not
start.

Run: python tools/rim_pick.py '{...}'; --schema prints arguments.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.cli import main

if __name__ == "__main__":
    main('rim_pick')
