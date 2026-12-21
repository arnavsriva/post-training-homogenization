"""Thin CLI over homog.sync.cli.pull_main (D-076); see RUNBOOK.md for the commands."""

import sys

from homog.sync.cli import pull_main

if __name__ == "__main__":
    sys.exit(pull_main())
