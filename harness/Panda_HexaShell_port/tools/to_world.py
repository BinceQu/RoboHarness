"""The point seen at pixel ``xy`` of camera ``cam``, from the depth image.  z=0.9: where the
pixel's ray meets the plane z = 0.9 instead.  pair=(cam2, (x2, y2)): triangulate with the
same point in a second camera.  Returns a Spot (.xyz, .source, .warning).

Run: python tools/to_world.py '{...}'; --schema prints arguments.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.cli import main

if __name__ == "__main__":
    main('to_world')
