"""Drawing the frames on a map and writing the animation.

One figure, drawn once; every frame only replaces the data (an image's
pixels or a mesh's colours) and the title, so long animations stay fast.
HEALPix is shown as an image sampled at the output's resolution
(:mod:`.grids`); regular and curvilinear grids as a mesh.
"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, List, Optional, Tuple

import numpy as np
import xarray as xr

from .grids import Grid, raster, raster_axes, raster_lookup
from .options import Box, Options, widen
from .prepare import TIME, color_range, select_box

os.environ.setdefault("MPLBACKEND", "Agg")
DPI = 100
GLOBAL: Box = (-180.0, 180.0, -90.0, 90.0)


def projection(opts: Options) -> Any:
    """The map projection (cartopy), centred as asked."""
    import cartopy.crs as ccrs

    cls = getattr(ccrs, opts.projection)
    for kwargs in (
        {
            "central_longitude": opts.central_longitude,
            "central_latitude": opts.central_latitude,
        },
        {"central_longitude": opts.central_longitude},
        {},
    ):
        try:
            return cls(**kwargs)
        except TypeError:
            continue
    raise ValueError(f"can't make a {opts.projection} projection")


def time_label(value: Any, frequency: Optional[str] = None) -> str:
    """A frame's time, as precise as the data's steps need."""
    text = (
        str(np.datetime_as_string(value, unit="m"))
        if isinstance(value, np.datetime64)
        else str(value)
    )
    text = text.replace("T", " ")
    if frequency in ("mon", "MS", "M", "ME"):
        return text[:7]
    if frequency in ("day", "D", "1D", "YS", "yr", "Y"):
        return text[:10] if frequency not in ("YS", "yr", "Y") else text[:4]
    return text[:16].removesuffix(" 00:00")


def default_title(opts: Options, da: xr.DataArray) -> str:
    """``long name (model, experiment)``, unless the user gave a title."""
    if opts.title:
        return opts.title
    name = str(da.attrs.get("long_name") or opts.variable)
    detail = ", ".join(
        str(v[0] if isinstance(v, list) else v)
        for k in ("model", "experiment", "ensemble")
        if (v := opts.search.get(k))
    )
    return f"{name} ({detail})" if detail else name


def colorbar_label(opts: Options, da: xr.DataArray) -> str:
    if opts.cbar_label:
        return opts.cbar_label
    units = da.attrs.get("units")
    name = str(da.attrs.get("long_name") or da.name or opts.variable)
    return f"{name} [{units}]" if units else name


@dataclass
class Scene:
    """A figure whose data can be swapped frame by frame."""

    figure: Any
    title: Any
    update: Callable[[int], None]
    frames: int
    colors: Tuple[float, float]
    """The colour range."""


def visible_box(ax: Any) -> Box:
    """The lon/lat box a map shows (more than the region asked for, in a
    conic projection's corners, say)."""
    import cartopy.crs as ccrs

    west, east, south, north = ax.get_extent(crs=ccrs.PlateCarree())
    return (west, east, max(south, -90.0), min(north, 90.0))


def scene(opts: Options, da: xr.DataArray, grid: Grid) -> Scene:
    """The figure, its first frame drawn; colours from what it shows."""
    import cartopy.crs as ccrs
    import matplotlib.pyplot as plt

    frames = da.sizes.get(TIME, 1)
    times = da[TIME].values if TIME in da.dims else [None]
    frequency = opts.time_mean or str(da.attrs.get("frequency", "")) or None
    figure = plt.figure(figsize=(opts.width / DPI, opts.height / DPI), dpi=DPI)
    # a cartopy GeoAxes, which matplotlib's types don't know
    ax: Any = figure.add_axes((0.03, 0.12, 0.94, 0.8), projection=projection(opts))
    box = GLOBAL
    if opts.box is not None:
        ax.set_extent(opts.box, crs=ccrs.PlateCarree())
        box = widen(visible_box(ax))
        da = select_box(da, grid, box)
    elif opts.projection not in ("Orthographic", "NearsidePerspective"):
        ax.set_global()
    vmin, vmax = color_range(da, opts.vmin, opts.vmax)
    view_range = (vmin, vmax)

    def frame(i: int) -> xr.DataArray:
        return da.isel({TIME: i}) if TIME in da.dims else da

    data_crs = ccrs.PlateCarree()
    style: dict[str, Any] = {"cmap": opts.cmap, "vmin": vmin, "vmax": vmax}
    artist: Any
    if grid.kind == "healpix":
        lon, lat = raster_axes(box, opts.width, opts.height)
        cell_dim = str(grid.cell_dim)
        cells = (
            da[cell_dim].values
            if cell_dim in da.coords
            else np.arange(da.sizes[cell_dim])
        )
        positions, valid = raster_lookup(grid, cells, lon, lat)
        step = lon[1] - lon[0] if lon.size > 1 else 1.0
        extent = (
            lon[0] - step / 2,
            lon[-1] + step / 2,
            lat[0] - step / 2,
            lat[-1] + step / 2,
        )
        artist = ax.imshow(
            raster(frame(0).values, positions, valid),
            origin="lower",
            extent=extent,
            transform=data_crs,
            interpolation="nearest",
            regrid_shape=(max(opts.width, 400), max(opts.height, 300)),
            **style,
        )

        def update(i: int) -> None:
            artist.set_data(raster(frame(i).values, positions, valid))

    else:
        assert grid.lat is not None and grid.lon is not None
        first = frame(0)
        lat, lon = first[grid.lat].values, first[grid.lon].values
        if grid.kind == "regular":
            first = first.transpose(*first[grid.lat].dims, *first[grid.lon].dims)
        artist = ax.pcolormesh(
            lon,
            lat,
            np.ma.masked_invalid(first.values),
            transform=data_crs,
            shading="auto",
            **style,
        )

        def update(i: int) -> None:
            values = frame(i)
            if grid.kind == "regular":
                values = values.transpose(*first[grid.lat].dims, *first[grid.lon].dims)
            artist.set_array(np.ma.masked_invalid(values.values).ravel())

    ax.coastlines(color=opts.linecolor, linewidth=0.6)
    bar = figure.add_axes((0.2, 0.06, 0.6, 0.025))
    figure.colorbar(artist, cax=bar, orientation="horizontal", extend="both").set_label(
        colorbar_label(opts, da)
    )
    headline = default_title(opts, da)
    title = ax.set_title("", fontsize=13)

    def update_all(i: int) -> None:
        update(i)
        when = times[i]
        title.set_text(
            headline if when is None else f"{headline}\n{time_label(when, frequency)}"
        )

    update_all(0)
    return Scene(figure, title, update_all, frames, view_range)


def write(opts: Options, view: Scene, out: Path, stem: str) -> Tuple[Path, Path]:
    """The animation and a preview of its first frame."""
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter

    preview = out / f"{stem}_first-frame.png"
    view.update(0)
    view.figure.savefig(preview, dpi=DPI)
    animation_path = out / f"{stem}.{opts.format}"
    writer: Any
    if opts.format == "gif":
        writer = PillowWriter(fps=opts.fps)
    else:
        writer = FFMpegWriter(
            fps=opts.fps,
            codec="libx264",
            extra_args=["-pix_fmt", "yuv420p", "-crf", "20"],
        )
    animation = FuncAnimation(
        view.figure, view.update, frames=view.frames, blit=False, repeat=False
    )
    animation.save(str(animation_path), writer=writer, dpi=DPI)
    plt.close(view.figure)
    return animation_path, preview


def results(animation_path: Path, preview: Path, frames: int) -> List[dict[str, Any]]:
    """The entries of ``freva-results.json``."""
    return [
        {
            "path": animation_path.name,
            "type": "image" if animation_path.suffix == ".gif" else "video",
            "caption": f"Animation, {frames} frame(s)",
        },
        {"path": preview.name, "type": "image", "caption": "The first frame"},
    ]
