"""Thin CLI over homog.sync.cli.snapshot_main (D-076); see RUNBOOK.md for the commands."""

import sys

from homog.sync.cli import snapshot_main

if __name__ == "__main__":
    sys.exit(snapshot_main())
