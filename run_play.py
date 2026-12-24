"""Launcher for `python -m game_harness` on Pythons that ignore PYTHONPATH / cwd.

Some embedded/portable Pythons ship a pythonXY._pth that drops the cwd and PYTHONPATH
from sys.path, so `python -m game_harness` fails with "No module named game_harness".
This script inserts the tree root and calls the CLI directly — identical arguments to
the `-m game_harness` form:

    python run_play.py --run-id run_play run-agent --adapter openai ...
    python run_play.py --run-id run_play launch --wait 30
    python run_play.py --run-id run_play status
"""
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from game_harness.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
