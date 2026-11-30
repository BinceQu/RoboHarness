"""Hold everything still for n steps (one step = 0.05 s of simulated time), n <= 400.

Run: python tools/wait.py '{...}'; --schema prints arguments.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.cli import main

if __name__ == "__main__":
    main('wait')
