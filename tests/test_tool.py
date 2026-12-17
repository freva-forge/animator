"""The animator end to end, as a Freva server would run it."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from conftest import SAMPLES, TOOL
from freva_tool.local import check, try_tool
from PIL import Image


def test_manifest() -> None:
    report = check(TOOL)
    assert report.ok, report.problems


def animate(files: list[Path], tmp: Path, **parameters: object) -> dict[str, object]:
    outcome = try_tool(
        TOOL,
        {"variable": "tas", "width": 480, "height": 320, **parameters},
        {"input_files": [str(f) for f in files]},
        tmp,
    )
    assert outcome.exit_code == 0 and outcome.problem is None, outcome
    animation, preview = outcome.results
    assert Path(str(animation["path"])).stat().st_size > 10_000
    assert Image.open(str(preview["path"])).size == (480, 320)
    return animation


@pytest.mark.parametrize(
    ("sample", "parameters"),
    [
        ("lonlat/tas_mon_2000.nc", {"format": "gif", "output_unit": "degC"}),
        ("lonlat/tas_mon_2000.nc", {"format": "gif", "regrid_to_healpix": True}),
        ("healpix/tas_mon_2000_nside32.nc", {"projection": "Robinson"}),
        (
            "healpix/tas_mon_2000_nside8.nc",
            {
                "format": "gif",
                "lonlatbox": "-30,40,30,72",
                "projection": "LambertConformal",
                "central_longitude": 10,
                "central_latitude": 50,
            },
        ),
        (
            "unstructured/tas_mon_2000_icon-style.nc",
            {"format": "gif", "projection": "Orthographic"},
        ),
    ],
)
def test_samples(sample: str, parameters: dict[str, object], tmp_path: Path) -> None:
    animation = animate([SAMPLES / sample], tmp_path, **parameters)
    assert str(animation["path"]).endswith("." + str(parameters.get("format", "mp4")))


def test_daily_to_weekly(tmp_path: Path) -> None:
    files = [SAMPLES / "lonlat/pr_day_2000-01.nc"]
    outcome = try_tool(
        TOOL,
        {
            "variable": "pr",
            "time_mean": "7D",
            "format": "gif",
            "width": 400,
            "height": 300,
        },
        {"input_files": [str(f) for f in files]},
        tmp_path,
    )
    assert outcome.exit_code == 0, outcome
    assert outcome.results[0]["caption"] == "Animation, 5 frame(s)"


def test_curvilinear(tmp_path: Path) -> None:
    """A small rotated grid over Europe, 2-d latitude and longitude."""
    y, x = np.meshgrid(
        np.linspace(-15, 15, 40), np.linspace(-20, 20, 50), indexing="ij"
    )
    angle = np.deg2rad(20)
    lon = 10 + x * np.cos(angle) - y * np.sin(angle)
    lat = 50 + x * np.sin(angle) + y * np.cos(angle)
    time = pd.date_range("2000-01-01", periods=3, freq="MS")
    tas = 288 - 0.6 * (lat - 35) + np.arange(3)[:, None, None]
    ds = xr.Dataset(
        {"tas": (("time", "y", "x"), tas, {"units": "K", "coordinates": "lat lon"})},
        coords={
            "time": time,
            "lat": (
                ("y", "x"),
                lat,
                {"standard_name": "latitude", "units": "degrees_north"},
            ),
            "lon": (
                ("y", "x"),
                lon,
                {"standard_name": "longitude", "units": "degrees_east"},
            ),
        },
    )
    path = tmp_path / "curvilinear.nc"
    ds.to_netcdf(path)
    animate([path], tmp_path / "out", format="gif", lonlatbox="-5,25,40,60")


def test_bad_input_is_a_clear_failure(tmp_path: Path) -> None:
    outcome = try_tool(
        TOOL,
        {"variable": "tas", "start": "2030-01-01"},
        {"input_files": [str(SAMPLES / "lonlat/tas_mon_2000.nc")]},
        tmp_path,
    )
    assert outcome.exit_code == 2
