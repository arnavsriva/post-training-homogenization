#!/usr/bin/env python
"""Thin wrapper around `python -m homog.generate` (homog.generate.cli); same arguments.

Usage:
    python scripts/generate.py --config configs/experiments/smoke_cpu.yaml \
        --output-root outputs/generations
"""

from __future__ import annotations

import sys

from homog.generate.cli import main

if __name__ == "__main__":
    sys.exit(main())
