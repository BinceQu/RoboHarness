"""Camera model: focal length (px), image centre, pose in the start frame now.

Run: python tools/camera.py '{...}'; --schema prints arguments.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.cli import main

if __name__ == "__main__":
    main('camera')
