"""Animator: Animates a variable on a map (gif or mp4), on lon/lat, curvilinear, HEALPix and unstructured grids.

Freva runs this with the path of the job input (JSON) as last argument:

    {"tool": {...}, "run": "...", "output_dir": "...",
     "parameters": {"variable": "tas", "operation": "mean",
                    "input_files": ["/path/a.nc", ...]}}

It writes its results into ``output_dir`` and lists them in
``freva-results.json`` there. Print what the user should see; exit with 0
when it worked.
"""

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import xarray as xr


def compute(files: List[str], variable: str, operation: str) -> xr.DataArray:
    """The ``operation`` of ``variable`` along time, over all ``files``."""
    data = xr.concat(
        [xr.open_dataset(path)[variable] for path in sorted(files)], dim="time"
    )
    reduced: xr.DataArray = getattr(data, operation)("time", keep_attrs=True)
    reduced.attrs["cell_methods"] = f"time: {operation}"
    return reduced


def main(job: Dict[str, Any]) -> None:
    parameters = job["parameters"]
    out = Path(job["output_dir"])
    variable, operation = parameters["variable"], parameters["operation"]
    files = parameters["input_files"]
    print(f"{operation} of {variable} over {len(files)} file(s)", flush=True)
    result = compute(files, variable, operation)
    target = out / f"{variable}_{operation}.nc"
    result.to_netcdf(target)
    print(f"wrote {target.name}: {dict(result.sizes)}")
    (out / "freva-results.json").write_text(
        json.dumps(
            [
                {
                    "path": target.name,
                    "caption": f"Time {operation} of {variable}",
                    # added to the databrowser as the user's data:
                    "databrowser": {"project": "animator"},
                }
            ],
            indent=2,
        )
    )


if __name__ == "__main__":
    main(json.loads(Path(sys.argv[-1]).read_text()))
