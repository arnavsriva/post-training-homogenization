"""Thin wrapper: `python scripts/metrics.py ...` is `python -m homog.metrics ...`."""

import sys

from homog.metrics.cli import main

if __name__ == "__main__":
    sys.exit(main())
