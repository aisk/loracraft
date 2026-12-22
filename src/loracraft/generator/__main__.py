"""Entry point of the generation worker process: `python -m loracraft.generator <batch_dir>`."""

import sys
from pathlib import Path

from .worker import run


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("usage: python -m loracraft.generator <batch_dir>")
    run(Path(sys.argv[1]))


if __name__ == "__main__":
    main()
