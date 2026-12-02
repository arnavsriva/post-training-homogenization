"""Truncation status of a generation run: flag cells above 5%, queue reruns (D-045).

    python scripts/status.py --config configs/experiments/X.yaml [--output-root R] [--no-queue]

Thin wrapper over homog.analysis.status.
"""

import sys

from homog.analysis.status import main

if __name__ == "__main__":
    sys.exit(main())
