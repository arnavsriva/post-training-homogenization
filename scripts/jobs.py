#!/usr/bin/env python
"""Job queue on Drive (D-055); a thin wrapper over `python -m homog.jobs`."""

import sys

from homog.jobs.cli import main

if __name__ == "__main__":
    sys.exit(main())
