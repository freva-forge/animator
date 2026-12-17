"""The animator's parts, on small made-up data."""

from pathlib import Path

import healpix_geo
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from animator.grids import Grid, GridError, classify, raster, raster_axes, raster_lookup
from animator.options import OptionError, options, parse_box, widen
from animator.prepare import (
    PrepareError,
    color_range,
    convert_units,
    resample,
    select_box,
    select_time,
)
from conftest import job


def series(**dims: int) -> xr.DataArray:
    time = pd.date_range("2000-01-01", periods=dims.pop("time", 4), freq="MS")
    shape = (time.size, *dims.values())
    data = np.arange(np.prod(shape), dtype="f8").reshape(shape) + 270.0
    return xr.DataArray(
        data,
        dims=("time", *dims),
        coords={"time": time},
        name="tas",
        attrs={"units": "K"},
    )


def test_options(tmp_path: Path) -> None:
    opts = options(
        job(tmp_path, ["a.nc"], variable=["tas"], lonlatbox="-10,30,35,70", fps="12")
    )
    assert opts.variable == "tas" and opts.box == (-10.0, 30.0, 35.0, 70.0)
    assert opts.fps == 12 and opts.format == "mp4" and opts.projection == "PlateCarree"


@pytest.mark.parametrize(
    "bad",
    [
        {"format": "avi"},
        {"projection": "Flat"},
        {"time_mean": "fortnightly"},
        {"vmin": 2, "vmax": 1},
        {"width": 50},
        {"fps": 0},
        {"healpix_level": 30},
        {"lonlatbox": "1,2,3"},
        {"lonlatbox": "0,10,50,40"},
        {"input_files": []},
    ],
)
def test_bad_options(bad: dict[str, object], tmp_path: Path) -> None:
    with pytest.raises(OptionError):
        options(job(tmp_path, ["a.nc"], **bad))


def test_box() -> None:
    assert parse_box(None) is None and parse_box("") is None
    assert parse_box("170,-170,-10,10") == (170.0, -170.0, -10.0, 10.0)
    assert widen((0, 10, 80, 89), 2) == (-2, 12, 78, 90)
    assert widen((-179, 179, 0, 1), 2) == (-180, 180, -2, 3)


def regular() -> xr.Dataset:
    lat = np.arange(-87.5, 90, 5.0)
    lon = np.arange(0, 360, 5.0)
    da = xr.DataArray(
        np.zeros((2, lat.size, lon.size)),
        dims=("time", "lat", "lon"),
        coords={"time": [0, 1], "lat": lat, "lon": lon},
    )
    return da.to_dataset(name="tas")


def test_classify() -> None:
    assert classify(regular(), "tas") == Grid("regular", lat="lat", lon="lon")
    curvi = regular().stack(cell=("lat", "lon")).reset_index("cell")
    curvi = curvi.assign_coords(
        lat=("cell", curvi.lat.values), lon=("cell", curvi.lon.values)
    )
    assert classify(curvi, "tas").kind == "unstructured"
    healpix = xr.Dataset(
        {
            "tas": (("time", "cell"), np.zeros((1, 12 * 4)), {"grid_mapping": "crs"}),
            "crs": (
                (),
                0,
                {
                    "grid_mapping_name": "healpix",
                    "refinement_level": 1,
                    "indexing_scheme": "ring",
                },
            ),
        }
    )
    assert classify(healpix, "tas") == Grid(
        "healpix", level=1, nested=False, cell_dim="cell"
    )
    with pytest.raises(GridError):
        classify(healpix, "pr")


@pytest.mark.parametrize("nested", [True, False])
def test_raster_lookup_matches_healpix_geo(nested: bool) -> None:
    level = 3
    lon, lat = raster_axes((-180.0, 180.0, -90.0, 90.0), 72, 36)
    scheme = healpix_geo.nested if nested else healpix_geo.ring
    # a region only, in shuffled order: positions must still point right
    cells = np.random.default_rng(1).permutation(np.arange(0, 12 * 4**level, 2))
    positions, valid = raster_lookup(
        Grid("healpix", level=level, nested=nested), cells, lon, lat
    )
    lon2, lat2 = np.meshgrid(lon, lat)
    want = scheme.lonlat_to_healpix(
        lon2.ravel(), lat2.ravel(), np.uint8(level), ellipsoid="sphere"
    )
    want = want.reshape(lat.size, lon.size)
    assert np.array_equal(valid, want % 2 == 0)
    assert np.array_equal(cells[positions][valid], want[valid])
    image = raster(cells.astype("f8"), positions, valid)
    assert np.isnan(image[~valid]).all() and np.array_equal(image[valid], want[valid])


def test_raster_axes_keep_pixels_square() -> None:
    lon, lat = raster_axes((170.0, -170.0, 0.0, 10.0), 200, 200)
    assert lon[0] > 170 and lon[-1] < 190 and lat.size == lon.size // 2


def test_time() -> None:
    da = series(time=24, x=2)
    assert select_time(da, "2000-03", "2000-05").sizes["time"] == 3
    assert resample(da, "YS", "mean").sizes["time"] == 2
    assert resample(da, "all", "max").sizes.get("time", 1) == 1
    with pytest.raises(PrepareError):
        select_time(da, "2010", None)


def test_units() -> None:
    da = series(x=2)
    celsius = convert_units(da, "degC")
    assert celsius.attrs["units"] in ("degC", "°C", "degree_Celsius")
    assert float(celsius[0, 0]) == pytest.approx(270.0 - 273.15)
    with pytest.raises(PrepareError):
        convert_units(da, "metre")


def test_select_box_across_the_dateline() -> None:
    ds = regular()
    grid = classify(ds, "tas")
    cut = select_box(ds["tas"], grid, (170.0, -170.0, -10.0, 10.0))
    assert set(cut.lon.values) == {170.0, 175.0, 180.0, 185.0, 190.0}
    assert float(cut.lat.min()) > -10 and float(cut.lat.max()) < 10


def test_color_range() -> None:
    da = series(x=100)
    low, high = color_range(da, None, None)
    assert low < high
    assert color_range(da, 0.0, None)[0] == 0.0
    with pytest.raises(PrepareError):
        color_range(da * np.nan, None, None)
