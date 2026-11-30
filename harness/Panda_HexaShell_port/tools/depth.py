"""The current depth picture of a camera (512, 512), float32: metres along the camera's
axis.

Run: python tools/depth.py '{...}'; --schema prints arguments.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.cli import main

if __name__ == "__main__":
    main('depth')
