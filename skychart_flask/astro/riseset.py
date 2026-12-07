"""Rise, transit and set times by scanning altitude and refining with bisection.

Same results as CdC's ``RiseSet`` for a chart (a few seconds for fixed objects,
about a minute for the Moon) without needing a table of three positions.
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np

from . import coords as co
from . import solarsys as ss
from . import timeutil as tu

STD_REFRACTION = 34.0 / 60.0      # horizon refraction, degrees


def _alt_of_vec(vec_j2000: np.ndarray, jd_ut: float, lat: float, lon: float) -> float:
    st = co.SkyTransform(jd_ut, lat, lon)
    v = st.j2000_to_frame(vec_j2000, "hz")
    return float(math.degrees(math.asin(max(-1.0, min(1.0, v[2])))))


def altitude_fn(target, lat: float, lon: float) -> Callable[[float], float]:
    """Return ``f(jd_ut) -> altitude_deg`` for a body key or a fixed (ra, dec) J2000 pair."""
    if isinstance(target, str):
        def f(jd):
            body = ss.compute_bodies(jd, lat, lon, keys=(target,))[target]
            return _alt_of_vec(body.vec, jd, lat, lon)
        return f
    vec = co.radec_to_vec(*target)

    def g(jd):
        return _alt_of_vec(vec, jd, lat, lon)
    return g


def _bisect(f, a, b, fa, tol=1e-5):
    for _ in range(40):
        m = 0.5 * (a + b)
        fm = f(m)
        if (fm < 0) == (fa < 0):
            a, fa = m, fm
        else:
            b = m
        if b - a < tol / 1440.0:
            break
    return 0.5 * (a + b)


def _maximise(f, a, b):
    g = (math.sqrt(5) - 1) / 2
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = f(c), f(d)
    for _ in range(40):
        if fc > fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = f(d)
        if b - a < 1e-5 / 1440.0:
            break
    return 0.5 * (a + b)


def events(target, jd_start: float, lat: float, lon: float, span_days: float = 1.0,
           step_minutes: float = 10.0, semidiameter_deg: float = 0.0) -> dict:
    """Rise / transit / set (Julian dates, UT) within ``[jd_start, jd_start + span_days]``."""
    alt = altitude_fn(target, lat, lon)
    h0 = -(STD_REFRACTION + semidiameter_deg)
    n = int(span_days * 1440 / step_minutes)
    jds = jd_start + np.arange(n + 1) * step_minutes / 1440.0
    alts = np.array([alt(j) for j in jds])
    f = lambda j: alt(j) - h0       # noqa: E731

    rises, sets, transits = [], [], []
    for i in range(n):
        a, b = alts[i] - h0, alts[i + 1] - h0
        if a < 0 <= b:
            rises.append(_bisect(f, jds[i], jds[i + 1], a))
        elif a >= 0 > b:
            sets.append(_bisect(f, jds[i], jds[i + 1], a))
    for i in range(1, n):
        if alts[i] > alts[i - 1] and alts[i] >= alts[i + 1]:
            transits.append(_maximise(alt, jds[i - 1], jds[i + 1]))
    state = "normal"
    if not rises and not sets:
        state = "circumpolar" if alts.min() - h0 > 0 else "never_rises" if alts.max() - h0 < 0 else "normal"
    return {
        "rise": rises[0] if rises else None,
        "transit": transits[0] if transits else None,
        "set": sets[0] if sets else None,
        "transit_altitude": float(alt(transits[0])) if transits else None,
        "state": state,
    }
