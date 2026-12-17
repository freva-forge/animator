"""Run the animator on a job input."""

import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, Mapping

from .grids import GridError
from .options import OptionError, options
from .prepare import PrepareError, open_files, prepare
from .render import results, scene, write


def stem(variable: str, search: Mapping[str, Any]) -> str:
    """A file name for the animation: variable and the main facets."""
    parts = [variable] + [
        str(v[0] if isinstance(v, list) else v)
        for k in ("model", "experiment", "time_frequency")
        if (v := search.get(k))
    ]
    return re.sub(r"[^A-Za-z0-9._-]+", "-", "_".join(parts))


def run(job: Dict[str, Any]) -> int:
    """Make the animation; 0 when it worked."""
    started = time.monotonic()
    try:
        opts = options(job)
        print(f"Reading {len(opts.files)} file(s) for {opts.variable}", flush=True)
        da, grid, _ = prepare(opts, open_files(opts.files))
        frames = da.sizes.get("time", 1)
        detail = (
            f"level {grid.level}, {'nested' if grid.nested else 'ring'}"
            if grid.kind == "healpix"
            else ""
        )
        print(
            f"Grid: {grid.kind} {detail}".rstrip() + f"; {frames} frame(s)", flush=True
        )
        view = scene(opts, da, grid)
        print(f"Colours from {view.colors[0]:.4g} to {view.colors[1]:.4g}", flush=True)
        out = Path(opts.output_dir)
        animation, preview = write(opts, view, out, stem(opts.variable, opts.search))
    except (OptionError, GridError, PrepareError) as error:
        print(f"animator: {error}", file=sys.stderr)
        return 2
    (out / "freva-results.json").write_text(
        json.dumps(results(animation, preview, frames), indent=2) + "\n"
    )
    size = animation.stat().st_size / 1e6
    print(
        f"Wrote {animation.name} ({size:.1f} MB) in {time.monotonic() - started:.0f} s"
    )
    return 0


def main() -> None:
    """``python src/run.py <job input>``"""
    sys.exit(run(json.loads(Path(sys.argv[-1]).read_text())))
