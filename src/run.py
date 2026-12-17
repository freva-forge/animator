"""Freva runs this with the job input's path: python src/run.py <input>."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from animator.main import main  # noqa: E402

if __name__ == "__main__":
    main()
