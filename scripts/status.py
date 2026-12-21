"""Budget status of the queue plan (D-067); truncation status of a run with --config (D-045).

    python scripts/status.py [--plan configs/queue.yaml] [--output-root R] [--used U]
    python scripts/status.py --config configs/experiments/X.yaml [--no-queue]   (adds truncation)

Thin wrapper over homog.analysis.status.
"""

import sys

from homog.analysis.status import main

if __name__ == "__main__":
    sys.exit(main())
