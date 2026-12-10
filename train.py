"""Fit the shared model from the repository's XES logs."""

import sys
from pathlib import Path

if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    sys.path.insert(0, str(root / "src"))
    from fm1.cli import main

    raise SystemExit(main(["train", *sys.argv[1:]], root=root))
