"""Thin CLI over homog.sync.cli.check_main (D-076); see RUNBOOK.md for the commands."""

import sys

from homog.sync.cli import check_main

if __name__ == "__main__":
    sys.exit(check_main())
