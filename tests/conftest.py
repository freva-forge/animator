"""Shared bits of the animator's tests."""

import os
import sys
from pathlib import Path
from typing import Any, Dict

# the workspace pixi runs in (it runs the tool), else the tool's directory
TOOL = Path(os.environ.get("PIXI_PROJECT_ROOT") or Path(__file__).resolve().parents[1])
SAMPLES = TOOL / "sample-data"
sys.path.insert(0, str(TOOL / "src"))


def job(tmp: Path, files: list[str], **parameters: Any) -> Dict[str, Any]:
    """A job input like freva-tool writes it."""
    return {
        "parameters": {"variable": "tas", "input_files": files, **parameters},
        "output_dir": str(tmp),
    }
