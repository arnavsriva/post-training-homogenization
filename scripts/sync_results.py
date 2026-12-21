"""Thin CLI over homog.sync.cli.sync_main (D-076); see RUNBOOK.md for the commands."""

import sys

from homog.sync.cli import sync_main

if __name__ == "__main__":
    sys.exit(sync_main())
