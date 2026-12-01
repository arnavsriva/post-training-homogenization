"""Run the verify CLI on the hand-written HumanEval+ prompts of verify_fixtures (the kill and
restart test starts this as a subprocess)."""

import sys

from homog.verify.cli import main
from verify_fixtures import fake_loader, he_prompts

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], load_prompts=fake_loader(he_prompts(8))))
