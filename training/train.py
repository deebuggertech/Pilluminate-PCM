"""CLI entry point: `python training/train.py [options]`.

See `training/cli.py` for argument definitions and `training/runner.py` for
the actual training orchestration.
"""
import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from training.cli import main

if __name__ == "__main__":
    main()
