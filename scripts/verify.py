"""Thin wrapper: `python scripts/verify.py ...` is `python -m homog.verify ...`."""

import sys

from homog.verify.cli import main

if __name__ == "__main__":
    sys.exit(main())
