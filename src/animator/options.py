"""The run's options, from the job input: checked, typed. Pure."""

from dataclasses import dataclass, field
from typing import Any, List, Mapping, Optional, Tuple, TypeVar

PROJECTIONS = (
    "PlateCarree",
    "Robinson",
    "EqualEarth",
    "Mollweide",
    "Orthographic",
    "NearsidePerspective",
    "Mercator",
    "Miller",
    "LambertConformal",
    "NorthPolarStereo",
    "SouthPolarStereo",
    "InterruptedGoodeHomolosine",
)
FORMATS = ("mp4", "gif")
TIME_METHODS = ("mean", "min", "max", "sum")


class OptionError(ValueError):
    """An option has a value the animator can't use."""


Box = Tuple[float, float, float, float]
"""west, east, south, north in degrees."""
MARGIN = 2.0
"""Degrees of data kept around what a map shows, so its edges are full."""


def widen(box: Box, margin: float = MARGIN) -> Box:
    """``box`` with ``margin`` degrees around it (latitudes kept on the globe,
    longitudes at most all the way round)."""
    west, east, south, north = box
    span = (east - west) % 360.0 or 360.0
    if span + 2 * margin >= 360.0:
        west, east = -180.0, 180.0
    else:
        west, east = west - margin, east + margin
    return (west, east, max(south - margin, -90.0), min(north + margin, 90.0))


@dataclass(frozen=True)
class Options:
    """What the animation should show, and how."""

    variable: str
    files: List[str]
    output_dir: str
    start: Optional[str] = None
    end: Optional[str] = None
    time_mean: Optional[str] = None
    time_method: str = "mean"
    box: Optional[Box] = None
    output_unit: Optional[str] = None
    vmin: Optional[float] = None
    vmax: Optional[float] = None
    cmap: str = "RdYlBu_r"
    linecolor: str = "k"
    projection: str = "PlateCarree"
    central_longitude: float = 0.0
    central_latitude: float = 0.0
    width: int = 1360
    height: int = 900
    title: str = ""
    cbar_label: str = ""
    format: str = "mp4"
    fps: int = 5
    regrid_to_healpix: bool = False
    healpix_level: Optional[int] = None
    max_frames: int = 1000
    search: Mapping[str, Any] = field(default_factory=dict)
    """The search's facets, for the title."""


def parse_box(text: Optional[str]) -> Optional[Box]:
    """``"west,east,south,north"`` in degrees."""
    if text is None or not str(text).strip():
        return None
    try:
        west, east, south, north = (
            float(v) for v in str(text).replace(";", ",").split(",")
        )
    except ValueError:
        raise OptionError(
            f"lonlatbox: four numbers west,east,south,north, got {text!r}"
        ) from None
    if not (-90 <= south < north <= 90):
        raise OptionError(f"lonlatbox: south < north, both in [-90, 90], got {text!r}")
    if not (-360 <= west <= 360 and -360 <= east <= 360) or west == east:
        raise OptionError(
            f"lonlatbox: west and east in [-360, 360], different, got {text!r}"
        )
    return (west, east, south, north)


def _text(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _frequency(text: str) -> bool:
    """Whether ``text`` is ``all`` or a pandas frequency (1D, 6h, MS, ...)."""
    from pandas.tseries.frequencies import to_offset

    if text == "all":
        return True
    try:
        to_offset(text)
    except ValueError:
        return False
    return True


N = TypeVar("N", int, float)


def _number(p: Mapping[str, Any], key: str, default: N) -> N:
    """``p[key]`` as the type of ``default``; ``default`` when it's unset
    (an explicit 0 stays 0)."""
    value = p.get(key)
    if value is None or value == "":
        return default
    try:
        return type(default)(value)
    except (TypeError, ValueError):
        raise OptionError(f"{key}: a number, got {value!r}") from None


def options(job: Mapping[str, Any]) -> Options:
    """The options of a job input (see freva-tool's job input)."""
    p = job["parameters"]
    files = list(p.get("input_files") or [])
    if not files:
        raise OptionError("no input files")
    time_mean = _text(p.get("time_mean"))
    if time_mean is not None and not _frequency(time_mean):
        raise OptionError(
            f"time_mean: a frequency like 1D, 6h, MS, YS, or 'all'; got {time_mean!r}"
        )
    method = str(p.get("time_method") or "mean")
    if method not in TIME_METHODS:
        raise OptionError(f"time_method: one of {', '.join(TIME_METHODS)}")
    fmt = str(p.get("format") or "mp4").lower()
    if fmt not in FORMATS:
        raise OptionError(f"format: one of {', '.join(FORMATS)}")
    projection = str(p.get("projection") or "PlateCarree")
    if projection not in PROJECTIONS:
        raise OptionError(f"projection: one of {', '.join(PROJECTIONS)}")
    width, height = _number(p, "width", 1360), _number(p, "height", 900)
    if not (200 <= width <= 4096 and 200 <= height <= 4096):
        raise OptionError("width and height: 200 to 4096 pixels")
    fps = _number(p, "fps", 5)
    if not 1 <= fps <= 60:
        raise OptionError("fps: 1 to 60")
    level = p.get("healpix_level")
    if level is not None and not 0 <= int(level) <= 15:
        raise OptionError("healpix_level: 0 to 15")
    vmin, vmax = p.get("vmin"), p.get("vmax")
    if vmin is not None and vmax is not None and float(vmin) >= float(vmax):
        raise OptionError("vmin must be below vmax")
    facets = (
        "project",
        "product",
        "experiment",
        "institute",
        "model",
        "time_frequency",
        "ensemble",
    )
    return Options(
        variable=str(
            p["variable"][0] if isinstance(p["variable"], list) else p["variable"]
        ),
        files=files,
        output_dir=str(job["output_dir"]),
        start=_text(p.get("start")),
        end=_text(p.get("end")),
        time_mean=time_mean,
        time_method=method,
        box=parse_box(p.get("lonlatbox")),
        output_unit=_text(p.get("output_unit")),
        vmin=None if vmin is None else float(vmin),
        vmax=None if vmax is None else float(vmax),
        cmap=str(p.get("cmap") or "RdYlBu_r"),
        linecolor=str(p.get("linecolor") or "k"),
        projection=projection,
        central_longitude=float(_number(p, "central_longitude", 0.0)),
        central_latitude=float(_number(p, "central_latitude", 0.0)),
        width=width,
        height=height,
        title=str(p.get("title") or ""),
        cbar_label=str(p.get("cbar_label") or ""),
        format=fmt,
        fps=fps,
        regrid_to_healpix=bool(p.get("regrid_to_healpix") or False),
        healpix_level=None if level is None else int(level),
        max_frames=_number(p, "max_frames", 1000),
        search={k: p[k] for k in facets if p.get(k)},
    )
