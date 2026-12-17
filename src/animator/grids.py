"""Which grid a variable is on, and drawing HEALPix as an image.

Four kinds:

- ``healpix``: a CF HEALPix grid mapping (``grid_mapping_name =
  "healpix"``, ``refinement_level`` or ``healpix_nside``,
  ``indexing_scheme`` or ``healpix_order``), as grid-doctor writes it.
  Checked first: HEALPix data has a ``cell`` dimension, which on its own
  would look unstructured.
- ``regular``: 1-D latitude and longitude coordinates.
- ``curvilinear``: 2-D latitude and longitude (e.g. a rotated pole).
- ``unstructured``: anything else with cell coordinates (ICON and the
  like); the animator remaps it to HEALPix with grid-doctor.

HEALPix is drawn by sampling it onto a lon/lat image at the output's
resolution: :func:`raster_lookup` finds, once, which cell each pixel
shows (healpix-geo), and every frame is then an indexing operation.
"""

from dataclasses import dataclass
from typing import Any, Literal, Optional, Tuple

import numpy as np
import numpy.typing as npt
import xarray as xr

Kind = Literal["healpix", "regular", "curvilinear", "unstructured"]
LAT_NAMES = ("lat", "latitude", "clat", "nav_lat", "XLAT")
LON_NAMES = ("lon", "longitude", "clon", "nav_lon", "XLONG")


@dataclass(frozen=True)
class Grid:
    """What the animator needs to know about a variable's grid."""

    kind: Kind
    lat: Optional[str] = None
    """The latitude coordinate's name (not for HEALPix)."""
    lon: Optional[str] = None
    level: Optional[int] = None
    """HEALPix refinement level (depth)."""
    nested: bool = True
    """HEALPix cell order: nested, or ring."""
    cell_dim: Optional[str] = None


class GridError(ValueError):
    """The variable's grid can't be drawn."""


def healpix_mapping(ds: xr.Dataset, variable: str) -> Optional[dict[str, Any]]:
    """The attributes of the variable's HEALPix grid mapping, if it has one."""
    name = ds[variable].attrs.get("grid_mapping")
    candidates = [name] if isinstance(name, str) and name in ds.variables else []
    candidates += [str(n) for n in ds.variables if n not in candidates]
    for candidate in candidates:
        attrs = ds[candidate].attrs
        if attrs.get("grid_mapping_name") == "healpix":
            return dict(attrs)
    return None


def healpix_grid(attrs: dict[str, Any], cell_dim: str) -> Grid:
    """A HEALPix grid from its grid mapping's attributes."""
    if "refinement_level" in attrs:
        level = int(attrs["refinement_level"])
    elif "healpix_nside" in attrs:
        nside = int(attrs["healpix_nside"])
        level = int(round(np.log2(nside)))
        if 2**level != nside:
            raise GridError(f"healpix_nside {nside} isn't a power of two")
    else:
        raise GridError("the HEALPix grid mapping has no refinement_level")
    order = str(
        attrs.get("indexing_scheme", attrs.get("healpix_order", "nested"))
    ).lower()
    if order not in ("nested", "nest", "ring"):
        raise GridError(f"unknown HEALPix indexing scheme {order!r}")
    return Grid("healpix", level=level, nested=order != "ring", cell_dim=cell_dim)


def _coordinate(
    ds: xr.Dataset, variable: str, names: Tuple[str, ...], standard: str
) -> Optional[str]:
    """The variable's latitude (or longitude) coordinate: by the names in its
    ``coordinates`` attribute, its coordinates, well-known names, or a
    ``standard_name``."""
    da = ds[variable]
    candidates = [
        n for n in str(da.attrs.get("coordinates", "")).split() if n in ds.variables
    ]
    candidates += [str(n) for n in da.coords]
    candidates += [n for n in names if n in ds.variables]
    for name in candidates:
        if name in names or ds[name].attrs.get("standard_name") == standard:
            return name
    for key, var in ds.variables.items():
        if var.attrs.get("standard_name") == standard:
            return str(key)
    return None


def classify(ds: xr.Dataset, variable: str) -> Grid:
    """The grid of ``ds[variable]``."""
    if variable not in ds:
        known = ", ".join(map(str, ds.data_vars))
        raise GridError(f"no variable {variable!r} in the data (has: {known})")
    da = ds[variable]
    mapping = healpix_mapping(ds, variable)
    if mapping is not None:
        return healpix_grid(mapping, str(da.dims[-1]))
    lat = _coordinate(ds, variable, LAT_NAMES, "latitude")
    lon = _coordinate(ds, variable, LON_NAMES, "longitude")
    if lat is None or lon is None:
        raise GridError(f"{variable}: no latitude and longitude coordinates")
    lat_da, lon_da = ds[lat], ds[lon]
    if lat_da.ndim == 1 and lon_da.ndim == 1 and lat_da.dims != lon_da.dims:
        return Grid("regular", lat=lat, lon=lon)
    if lat_da.ndim == 2 and lon_da.ndim == 2:
        return Grid("curvilinear", lat=lat, lon=lon)
    if lat_da.ndim == 1 and lat_da.dims == lon_da.dims:
        return Grid("unstructured", lat=lat, lon=lon, cell_dim=str(lat_da.dims[0]))
    raise GridError(f"{variable}: a grid the animator doesn't know")


def raster_axes(
    box: Tuple[float, float, float, float], width: int, height: int
) -> Tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Pixel centres of a lon/lat image over ``box`` (west, east, south, north)
    with about ``width`` × ``height`` pixels, at the same angular spacing in
    both directions."""
    west, east, south, north = box
    if east <= west:
        east += 360.0
    step = max((east - west) / width, (north - south) / height)
    lon = np.arange(west + step / 2, east, step)
    lat = np.arange(south + step / 2, north, step)
    return lon, lat


def raster_lookup(
    grid: Grid,
    cells: npt.NDArray[np.integer[Any]],
    lon: npt.NDArray[np.float64],
    lat: npt.NDArray[np.float64],
) -> Tuple[npt.NDArray[np.intp], npt.NDArray[np.bool_]]:
    """For each pixel of the ``lat`` × ``lon`` image: the position in
    ``cells`` (the data's cell ids, any order, maybe only a region) of the
    cell it shows, and whether the data has that cell at all."""
    import healpix_geo

    assert grid.level is not None
    lon2, lat2 = np.meshgrid(((lon + 180.0) % 360.0) - 180.0, lat)
    scheme = healpix_geo.nested if grid.nested else healpix_geo.ring
    wanted = scheme.lonlat_to_healpix(
        lon2.ravel(), lat2.ravel(), np.uint8(grid.level), ellipsoid="sphere"
    ).astype(np.int64)
    cells = np.asarray(cells, dtype=np.int64)
    order = np.argsort(cells, kind="stable")
    found = np.searchsorted(cells, wanted, sorter=order)
    found = np.clip(found, 0, max(cells.size - 1, 0))
    positions = order[found]
    valid = cells[positions] == wanted
    shape = (lat.size, lon.size)
    return positions.reshape(shape), valid.reshape(shape)


def raster(
    values: npt.NDArray[Any],
    positions: npt.NDArray[np.intp],
    valid: npt.NDArray[np.bool_],
) -> npt.NDArray[np.float64]:
    """One frame of HEALPix ``values`` (along the cells) as an image."""
    image = np.asarray(values, dtype=np.float64)[positions]
    image[~valid] = np.nan
    return image
