"""The current RGB picture of a camera as a numpy array (512, 512, 3), uint8.

Run: python tools/image.py '{...}'; --schema prints arguments.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.cli import main

if __name__ == "__main__":
    main('image')
