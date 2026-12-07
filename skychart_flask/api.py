"""JSON / SVG API blueprint (``/api``)."""
from __future__ import annotations

import math
import time

import numpy as np
from flask import Blueprint, Response, current_app, jsonify, request

from . import __version__
from .astro import coords as co
from .astro import riseset as rs
from .astro import solarsys as ss
from .astro import timeutil as tu
from .astro.projection import PROJECTIONS
from .catalog import Catalog, planet_hits
from .chart import CONST_STYLES, FRAMES, ChartParams, ParamError, _num, parse_time
from .render.chart_svg import render_svg
from .render.scene import Scene
from .render.themes import THEMES

bp = Blueprint("api", __name__, url_prefix="/api")


@bp.errorhandler(ParamError)
def _bad_request(err):
    return jsonify(error=str(err)), 400


def _scene() -> Scene:
    return Scene(ChartParams.from_args(request.args), Catalog.get())


def _iso(jd: float | None) -> str | None:
    return None if jd is None else tu.jd_to_datetime(jd).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------- #
@bp.get("/health")
def health():
    return jsonify(status="ok", version=__version__)


@bp.get("/meta")
def meta():
    return jsonify(
        version=__version__,
        frames=FRAMES,
        projections={k: {"label": v[0], "max_fov": v[1]} for k, v in PROJECTIONS.items()},
        themes={k: v["label"] for k, v in THEMES.items()},
        const_styles=list(CONST_STYLES),
        bodies=ss.NAMES,
    )


@bp.get("/chart.svg")
def chart_svg():
    t0 = time.perf_counter()
    svg, info = render_svg(_scene())
    resp = Response(svg, mimetype="image/svg+xml")
    resp.headers["X-Render-Ms"] = f"{(time.perf_counter() - t0) * 1000:.0f}"
    resp.headers["X-Star-Limit"] = str(info["star_limit"])
    resp.headers["Cache-Control"] = "no-cache"
    return resp


@bp.get("/chart.png")
def chart_png():
    try:
        import cairosvg  # optional dependency
    except ImportError:
        return jsonify(error="PNG export needs the optional 'cairosvg' package (pip install cairosvg)"), 501
    svg, _ = render_svg(_scene())
    scale = _num(request.args, "scale", 1.0, 0.25, 4.0)
    return Response(cairosvg.svg2png(bytestring=svg.encode("utf-8"), scale=scale), mimetype="image/png")


@bp.get("/chart.json")
def chart_json():
    sc = _scene()
    _, info = render_svg(sc)
    p = sc.p
    bodies = []
    for b in sc.bodies.values():
        d = b.as_dict()
        d["alt"], d["az"] = (float(a) for a in sc.st.altaz(b.vec))
        bodies.append(d)
    return jsonify(
        params=p.to_query(), info=info, local_sidereal_time=co.format_ra(sc.st.lst),
        time_utc=_iso(p.jd_ut), bodies=bodies, pixels_per_degree=sc.proj.px_per_deg,
    )


@bp.get("/identify")
def identify():
    """Sky coordinates and nearby objects under a pixel (also used for dragging)."""
    sc = _scene()
    x = _num(request.args, "x", sc.p.width / 2, -1e5, 1e5)
    y = _num(request.args, "y", sc.p.height / 2, -1e5, 1e5)
    ptr = sc.pointer(x, y)
    if ptr is None:
        return jsonify(pointer=None, objects=[])
    ptr.pop("vec")
    objects = []
    if request.args.get("objects", "1") not in ("0", "false"):
        objects = sc.identify(x, y, _num(request.args, "radius", 12.0, 2, 80))
    return jsonify(pointer=ptr, objects=objects)


@bp.get("/search")
def search():
    q = request.args.get("q", "").strip()
    if not q:
        return jsonify(results=[])
    p_args = request.args
    jd = parse_time(p_args)
    lat, lon = _num(p_args, "lat", 50.11, -90, 90), _num(p_args, "lon", 8.68, -360, 360)
    hits = planet_hits(q, jd, lat, lon) + Catalog.get().search(q, limit=12)
    return jsonify(results=[h.as_dict() for h in hits[:14]])


@bp.get("/planets")
def planets():
    """Positions plus rise / transit / set for the local day containing ``date``."""
    args = request.args
    jd = parse_time(args)
    lat, lon = _num(args, "lat", 50.11, -90, 90), _num(args, "lon", 8.68, -360, 360)
    tz = _num(args, "tz", 0.0, -14, 14)                     # hours east of UTC
    local_midnight = math.floor(jd + 0.5 + tz / 24.0) - 0.5 - tz / 24.0
    st = co.SkyTransform(jd, lat, lon)
    rows = []
    for key, b in ss.compute_bodies(jd, lat, lon).items():
        alt, az = st.altaz(b.vec)
        semi = b.diam_arcsec / 7200.0
        ev = rs.events(key, local_midnight, lat, lon, semidiameter_deg=semi if key in ("sun", "moon") else 0.0)
        d = b.as_dict()
        d.update(alt=float(alt), az=float(az), rise=_iso(ev["rise"]), transit=_iso(ev["transit"]),
                 set=_iso(ev["set"]), transit_altitude=ev["transit_altitude"], visibility=ev["state"])
        rows.append(d)
    return jsonify(time_utc=_iso(jd), local_day_start_utc=_iso(local_midnight), bodies=rows)


@bp.get("/convert")
def convert():
    """Convert a position between frames. Give ``ra``/``dec`` (deg, J2000) or ``frame`` + ``lon``/``lat``."""
    args = request.args
    jd = parse_time(args)
    lat, lon = _num(args, "lat", 50.11, -90, 90), _num(args, "lon", 8.68, -360, 360)
    frame = args.get("frame", "eq")
    if frame not in FRAMES:
        raise ParamError(f"'frame' must be one of {', '.join(FRAMES)}")
    a = _num(args, "ra" if "ra" in args else "lon_in", 0.0, -720, 720)
    b = _num(args, "dec" if "dec" in args else "lat_in", 0.0, -90, 90)
    st = co.SkyTransform(jd, lat, lon, equinox="j2000")
    v = co.radec_to_vec(-a if frame == "hz" else a, b)
    j = st.frame_to_j2000(v, frame)
    ra, dec = (float(x) for x in co.vec_to_radec(j))
    alt, az = st.altaz(j)
    glon, glat = (float(x) for x in co.vec_to_radec(st.j2000_to_frame(j, "gal")))
    elon, elat = (float(x) for x in co.vec_to_radec(st.j2000_to_frame(j, "ecl")))
    ra_d, dec_d = (float(x) for x in co.vec_to_radec(st.to_date(j)))
    return jsonify(
        j2000={"ra": ra, "dec": dec, "ra_hms": co.format_ra(ra), "dec_dms": co.format_dec(dec)},
        of_date={"ra": ra_d, "dec": dec_d, "ra_hms": co.format_ra(ra_d), "dec_dms": co.format_dec(dec_d)},
        horizontal={"alt": float(alt), "az": float(az)},
        galactic={"l": glon, "b": glat}, ecliptic={"lon": elon, "lat": elat},
        local_sidereal_time=co.format_ra(st.lst),
    )
