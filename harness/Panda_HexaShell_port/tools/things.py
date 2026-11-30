"""Every object measured so far in this episode (latest measurement of each).

Run: python tools/things.py '{...}'; --schema prints arguments.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.cli import main

if __name__ == "__main__":
    main('things')
