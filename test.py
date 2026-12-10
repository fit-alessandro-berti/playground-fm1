"""Evaluate the shared model using cases supplied by one XES log."""

import sys
from pathlib import Path

if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    sys.path.insert(0, str(root / "src"))
    from fm1.cli import main

    raise SystemExit(main(["test", *sys.argv[1:]], root=root))
