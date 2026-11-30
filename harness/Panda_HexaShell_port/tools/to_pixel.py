"""Pixel (x, y) where point ``xyz`` appears in ``cam`` now, or None if out of view.

Run: python tools/to_pixel.py '{...}'; --schema prints arguments.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.cli import main

if __name__ == "__main__":
    main('to_pixel')
