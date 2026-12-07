"""Chart parameters: parsing and validation of request arguments."""
from __future__ import annotations

import math
from dataclasses import dataclass, fields
from datetime import datetime, timezone
from typing import Mapping

from .astro import timeutil as tu
from .astro.projection import PROJECTIONS
from .render.themes import THEMES

FRAMES = {
    "eq": "Equatorial (RA/Dec)",
    "hz": "Horizontal (Az/Alt)",
    "gal": "Galactic (l/b)",
    "ecl": "Ecliptic (λ/β)",
}
CONST_STYLES = ("default", "iau", "tirion", "rey")
_TRUE = {"1", "true", "yes", "on", "y", "t"}
_FALSE = {"0", "false", "no", "off", "n", "f", ""}


class ParamError(ValueError):
    """Raised for invalid request arguments (mapped to HTTP 400)."""


def _num(args: Mapping, key: str, default: float, lo: float, hi: float) -> float:
    raw = args.get(key)
    if raw is None or str(raw).strip() == "":
        return default
    try:
        v = float(raw)
    except ValueError:
        raise ParamError(f"'{key}' must be a number, got {raw!r}") from None
    if not math.isfinite(v):
        raise ParamError(f"'{key}' must be finite")
    return min(max(v, lo), hi)


def _bool(args: Mapping, key: str, default: bool) -> bool:
    raw = args.get(key)
    if raw is None:
        return default
    s = str(raw).strip().lower()
    if s in _TRUE:
        return True
    if s in _FALSE:
        return False
    raise ParamError(f"'{key}' must be a boolean, got {raw!r}")


def _choice(args: Mapping, key: str, default: str, allowed) -> str:
    raw = args.get(key)
    if raw is None or raw == "":
        return default
    if raw not in allowed:
        raise ParamError(f"'{key}' must be one of {', '.join(sorted(allowed))}; got {raw!r}")
    return raw


def parse_time(args: Mapping) -> float:
    """Julian date (UT) from ``jd`` or ISO-8601 ``date`` (default: now)."""
    if args.get("jd"):
        try:
            return float(args["jd"])
        except ValueError:
            raise ParamError("'jd' must be a number") from None
    raw = args.get("date")
    if not raw:
        return tu.datetime_to_jd(datetime.now(timezone.utc))
    try:
        dt = datetime.fromisoformat(raw.strip().replace(" ", "+") if raw.strip().endswith("00") and " " in raw else raw.strip())
    except ValueError:
        raise ParamError(f"'date' must be ISO-8601 (e.g. 2026-12-07T21:00:00Z), got {raw!r}") from None
    return tu.datetime_to_jd(dt)


@dataclass
class ChartParams:
    # time and place
    jd_ut: float = tu.J2000
    lat: float = 50.11
    lon: float = 8.68
    # view
    frame: str = "eq"
    center_lon: float = 0.0       # RA / azimuth / l / lambda  (degrees)
    center_lat: float = 0.0       # Dec / altitude / b / beta  (degrees)
    fov: float = 60.0
    projection: str = "arc"
    rotation: float = 0.0
    flip: bool = False
    width: int = 1000
    height: int = 700
    equinox: str = "j2000"
    theme: str = "night"
    # limits (None = automatic from the field of view)
    mag_limit: float | None = None
    dso_limit: float | None = None
    max_stars: int = 30000
    # layers
    stars: bool = True
    star_labels: bool = True
    dso: bool = True
    dso_labels: bool = True
    const_lines: bool = True
    const_bounds: bool = False
    const_labels: bool = True
    const_style: str = "default"
    milkyway: bool = True
    grid: str = "auto"            # '', 'auto' or comma list of eq,hz,gal,ecl
    planets: bool = True
    ground: bool = True           # horizontal frame only
    daylight: bool = True         # brighten sky / dim stars when the Sun is up
    refraction: bool = False
    info: bool = True

    # ------------------------------------------------------------------ #
    @classmethod
    def from_args(cls, args: Mapping) -> "ChartParams":
        frame = _choice(args, "frame", "eq", FRAMES)
        p = cls(
            jd_ut=parse_time(args),
            lat=_num(args, "lat", 50.11, -90, 90),
            lon=_num(args, "lon", 8.68, -360, 360),
            frame=frame,
            center_lon=_num(args, "center_lon", 0.0, -720, 720) % 360.0,
            center_lat=_num(args, "center_lat", 0.0, -90, 90),
            fov=_num(args, "fov", 60.0, 0.01, 360),
            projection=_choice(args, "projection", "arc", PROJECTIONS),
            rotation=_num(args, "rotation", 0.0, -360, 360),
            flip=_bool(args, "flip", False),
            width=int(_num(args, "width", 1000, 200, 2400)),
            height=int(_num(args, "height", 700, 200, 1800)),
            equinox=_choice(args, "equinox", "j2000", ("j2000", "date")),
            theme=_choice(args, "theme", "night", THEMES),
            max_stars=int(_num(args, "max_stars", 30000, 100, 120000)),
            const_style=_choice(args, "const_style", "default", CONST_STYLES),
            grid=_grid(args.get("grid", "auto")),
        )
        if args.get("mag") not in (None, "", "auto"):
            p.mag_limit = _num(args, "mag", 8.0, -2, 16)
        if args.get("dso_mag") not in (None, "", "auto"):
            p.dso_limit = _num(args, "dso_mag", 10.0, 0, 20)
        for name in ("stars", "star_labels", "dso", "dso_labels", "const_lines", "const_bounds",
                     "const_labels", "milkyway", "planets", "ground", "daylight", "refraction", "info"):
            setattr(p, name, _bool(args, name, getattr(p, name)))
        return p

    def to_query(self) -> dict:
        """Round-trip to query-string form (used by the UI and tests)."""
        d = {}
        for f in fields(self):
            v = getattr(self, f.name)
            if v is None:
                continue
            d[f.name] = int(v) if isinstance(v, bool) else v
        d["jd"] = self.jd_ut
        d.pop("jd_ut", None)
        d["mag"] = d.pop("mag_limit", "auto")
        d["dso_mag"] = d.pop("dso_limit", "auto")
        return d

    # ------------------------------------------------------------------ #
    @property
    def projection_center(self) -> tuple[float, float]:
        """(lon0, lat0) in the chart frame.  The horizontal frame stores -azimuth."""
        if self.frame == "hz":
            return -self.center_lon, self.center_lat
        return self.center_lon, self.center_lat

    @property
    def grid_frames(self) -> list[str]:
        g = self.grid.strip()
        if g in ("", "none", "off"):
            return []
        if g == "auto":
            return [self.frame]
        return [x for x in g.split(",") if x in FRAMES]


def _grid(raw) -> str:
    raw = (raw or "auto").strip().lower()
    if raw in ("auto", "none", "off", ""):
        return raw or "auto"
    parts = [x.strip() for x in raw.split(",")]
    bad = [x for x in parts if x not in FRAMES]
    if bad:
        raise ParamError(f"'grid' entries must be among {', '.join(FRAMES)}; got {', '.join(bad)}")
    return ",".join(parts)
