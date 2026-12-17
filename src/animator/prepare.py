"""From the input files to the frames: open, select, resample, remap.

I/O happens in :func:`open_files`; the rest takes and returns xarray
objects. Data stays lazy (dask) until a frame is drawn.
"""

from typing import List, Literal, Optional, Tuple

import numpy as np
import xarray as xr

from .grids import Grid, classify
from .options import Box, Options

TIME = "time"


class PrepareError(ValueError):
    """The data can't be made into frames."""


def open_files(files: List[str]) -> xr.Dataset:
    """The input files as one dataset (along time); Zarr stores too."""
    zarr = [f for f in files if f.rstrip("/").endswith(".zarr")]
    other = [f for f in files if f not in zarr]
    parts: List[xr.Dataset] = []
    if other:
        parts.append(
            xr.open_mfdataset(
                sorted(other),
                combine="by_coords",
                data_vars="minimal",
                coords="minimal",
                compat="override",
                join="outer",
                use_cftime=None,
            )
            if len(other) > 1
            else xr.open_dataset(other[0], chunks={})
        )
    parts += [xr.open_zarr(f) for f in sorted(zarr)]
    if len(parts) == 1:
        return parts[0]
    return xr.combine_by_coords(
        parts, data_vars="minimal", coords="minimal", compat="override"
    )  # type: ignore[return-value]


def needed(ds: xr.Dataset, variable: str) -> xr.Dataset:
    """Only what drawing ``variable`` needs: it, its grid mapping, its
    coordinates and their bounds (vertices)."""
    da = ds[variable]
    keep = {variable}
    mapping = da.attrs.get("grid_mapping")
    if isinstance(mapping, str) and mapping in ds.variables:
        keep.add(mapping)
    for name in (*da.attrs.get("coordinates", "").split(), *map(str, da.coords)):
        if name in ds.variables:
            keep.add(name)
            bounds = ds[name].attrs.get("bounds")
            if isinstance(bounds, str) and bounds in ds.variables:
                keep.add(bounds)
    for name in ("clon_vertices", "clat_vertices", "lon_bnds", "lat_bnds", "crs"):
        if name in ds.variables:
            keep.add(name)
    return ds[[n for n in ds.data_vars if n in keep]].set_coords(
        [n for n in keep if n in ds.data_vars and n != variable]
    )


def select_time(
    da: xr.DataArray, start: Optional[str], end: Optional[str]
) -> xr.DataArray:
    """The time steps from ``start`` to ``end`` (either open)."""
    if TIME not in da.dims or (start is None and end is None):
        return da
    selected = da.sel({TIME: slice(start, end)})
    if selected.sizes[TIME] == 0:
        first, last = da[TIME].values[0], da[TIME].values[-1]
        raise PrepareError(
            f"no time steps from {start} to {end} (the data: {first} to {last})"
        )
    return selected


def resample(da: xr.DataArray, every: Optional[str], method: str) -> xr.DataArray:
    """``method`` over periods of ``every`` (``all``: over the whole time)."""
    if every is None or TIME not in da.dims:
        return da
    if every == "all":
        reduced: xr.DataArray = getattr(da, method)(TIME, keep_attrs=True)
        return reduced.expand_dims(TIME)
    try:
        grouped = da.resample({TIME: every})
    except (ValueError, TypeError) as error:
        raise PrepareError(f"time_mean {every!r}: {error}") from None
    resampled: xr.DataArray = getattr(grouped, method)(keep_attrs=True)
    return resampled


def convert_units(da: xr.DataArray, unit: Optional[str]) -> xr.DataArray:
    """``da`` in ``unit`` (pint, with CF's unit names)."""
    if unit is None:
        return da
    if not da.attrs.get("units"):
        raise PrepareError(f"{da.name} has no units to convert from")
    import cf_xarray.units  # noqa: F401  CF unit names for pint
    import pint
    import pint_xarray

    pint_xarray.setup_registry(cf_xarray.units.units)
    try:
        converted: xr.DataArray = da.pint.quantify().pint.to(unit).pint.dequantify()
    except (pint.errors.PintError, ValueError, KeyError) as error:
        raise PrepareError(
            f"can't convert {da.attrs['units']} to {unit}: {error}"
        ) from None
    converted.attrs = {**da.attrs, "units": unit}
    return converted


def _lon_in_box(lon: xr.DataArray, west: float, east: float) -> xr.DataArray:
    span = (east - west) % 360.0 or 360.0
    return ((lon - west) % 360.0) <= span


def select_box(da: xr.DataArray, grid: Grid, box: Optional[Box]) -> xr.DataArray:
    """The data in ``box`` (regular and curvilinear grids; HEALPix is cut
    when it's sampled as an image)."""
    if box is None or grid.kind == "healpix":
        return da
    west, east, south, north = box
    assert grid.lat is not None and grid.lon is not None
    lat, lon = da[grid.lat], da[grid.lon]
    inside = (lat >= south) & (lat <= north) & _lon_in_box(lon, west, east)
    if grid.kind == "regular":
        return da.isel(
            {
                str(lat.dims[0]): np.flatnonzero(
                    ((lat >= south) & (lat <= north)).values
                ),
                str(lon.dims[0]): np.flatnonzero(_lon_in_box(lon, west, east).values),
            }
        )
    return da.where(inside)


def remap(
    ds: xr.Dataset, variable: str, level: Optional[int]
) -> Tuple[xr.Dataset, Grid]:
    """``ds`` remapped to HEALPix with grid-doctor (conservative where the
    cells' corners are known, else nearest)."""
    import grid_doctor as gd

    source = needed(ds, variable)
    has_corners = any(
        n in source.variables for n in ("clon_vertices", "lon_bnds", "lat_vertices")
    ) or any(source[c].attrs.get("bounds") in source.variables for c in source.coords)
    regular = classify(source, variable).kind in ("regular", "curvilinear")
    method: Literal["conservative", "nearest"] = (
        "conservative" if has_corners or regular else "nearest"
    )
    healpix = gd.regrid_to_healpix(source, level, method=method)
    return healpix, classify(healpix, variable)


def prepare(opts: Options, ds: xr.Dataset) -> Tuple[xr.DataArray, Grid, xr.Dataset]:
    """The frames' data, its grid, and the dataset it comes from."""
    grid = classify(ds, opts.variable)
    if grid.kind == "unstructured" or (
        opts.regrid_to_healpix and grid.kind != "healpix"
    ):
        ds, grid = remap(ds, opts.variable, opts.healpix_level)
    da = ds[opts.variable]
    da = select_time(da, opts.start, opts.end)
    da = resample(da, opts.time_mean, opts.time_method)
    da = convert_units(da, opts.output_unit)
    frames = da.sizes.get(TIME, 1)
    if frames > opts.max_frames:
        raise PrepareError(
            f"{frames} frames, at most {opts.max_frames}: average with time_mean "
            "(e.g. MS for monthly), or choose start and end"
        )
    extra = [d for d in da.dims if d != TIME and d not in _spatial_dims(da, grid)]
    if extra:
        da = da.isel({d: 0 for d in extra})
    return da, grid, ds


def _spatial_dims(da: xr.DataArray, grid: Grid) -> Tuple[str, ...]:
    if grid.kind == "healpix":
        return (str(grid.cell_dim),)
    assert grid.lat is not None and grid.lon is not None
    return tuple(
        dict.fromkeys((*map(str, da[grid.lat].dims), *map(str, da[grid.lon].dims)))
    )


def color_range(
    da: xr.DataArray,
    vmin: Optional[float],
    vmax: Optional[float],
    sample: int = 2_000_000,
) -> Tuple[float, float]:
    """The color range: as given, else the data's 1st and 9th deciles (of
    an even sample of at most ``sample`` values)."""
    if vmin is not None and vmax is not None:
        return vmin, vmax
    flat = da.data.ravel() if hasattr(da.data, "ravel") else np.ravel(da.values)
    step = max(1, int(flat.size // sample))
    values = np.asarray(flat[::step], dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise PrepareError(f"{da.name} has no valid values to draw")
    low, high = np.quantile(values, [0.1, 0.9])
    low = vmin if vmin is not None else float(low)
    high = vmax if vmax is not None else float(high)
    if high <= low:
        high = low + (abs(low) * 0.01 or 1.0)
    return low, high
