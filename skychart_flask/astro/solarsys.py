"""Sun, Moon and planets (low-precision, a few arc-minutes - fine for a chart).

* Planets: E. M. Standish, *Keplerian Elements for Approximate Positions of the
  Major Planets* (JPL), Table 1 (valid 1800-2050 AD), with one light-time
  iteration.
* Moon: compact perturbation series after P. Schlyter ("How to compute
  planetary positions") with topocentric parallax.

CdC uses VSOP87/ELP and JPL ephemerides (``cu_planet.pas``, ``cu_calceph.pas``);
swap this module for Skyfield/Astropy if you need arc-second accuracy.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import coords as co
from . import timeutil as tu

DEG = math.pi / 180.0
AU_KM = 149597870.7
C_AU_PER_DAY = 173.1446327
EARTH_RADIUS_KM = 6378.14

# a, a_dot, e, e_dot, I, I_dot, L, L_dot, long_peri, long_peri_dot, long_node, long_node_dot
# (AU, deg; rates per Julian century) - J2000 mean ecliptic and equinox
_ELEMENTS = {
    "mercury": (0.38709927, 0.00000037, 0.20563593, 0.00001906, 7.00497902, -0.00594749,
                252.25032350, 149472.67411175, 77.45779628, 0.16047689, 48.33076593, -0.12534081),
    "venus": (0.72333566, 0.00000390, 0.00677672, -0.00004107, 3.39467605, -0.00078890,
              181.97909950, 58517.81538729, 131.60246718, 0.00268329, 76.67984255, -0.27769418),
    "earth": (1.00000261, 0.00000562, 0.01671123, -0.00004392, -0.00001531, -0.01294668,
              100.46457166, 35999.37244981, 102.93768193, 0.32327364, 0.0, 0.0),
    "mars": (1.52371034, 0.00001847, 0.09339410, 0.00007882, 1.84969142, -0.00813131,
             -4.55343205, 19140.30268499, -23.94362959, 0.44441088, 49.55953891, -0.29257343),
    "jupiter": (5.20288700, -0.00011607, 0.04838624, -0.00013253, 1.30439695, -0.00183714,
                34.39644051, 3034.74612775, 14.72847983, 0.21252668, 100.47390909, 0.20469106),
    "saturn": (9.53667594, -0.00125060, 0.05386179, -0.00050991, 2.48599187, 0.00193609,
               49.95424423, 1222.49362201, 92.59887831, -0.41897216, 113.66242448, -0.28867794),
    "uranus": (19.18916464, -0.00196176, 0.04725744, -0.00004397, 0.77263783, -0.00242939,
               313.23810451, 428.48202785, 170.95427630, 0.40805281, 74.01692503, 0.04240589),
    "neptune": (30.06992276, 0.00026291, 0.00859048, 0.00005105, 1.77004347, 0.00035372,
                -55.12002969, 218.45945325, 44.96476227, -0.32241464, 131.78422574, -0.00508664),
    "pluto": (39.48211675, -0.00031596, 0.24882730, 0.00005170, 17.14001206, 0.00004818,
              238.92903833, 145.20780515, 224.06891629, -0.04062942, 110.30393684, -0.01183482),
}

_H_MAG = {"mercury": -0.60, "venus": -4.40, "mars": -1.52, "jupiter": -9.40,
          "saturn": -8.88, "uranus": -7.19, "neptune": -6.87, "pluto": -1.01}
_RADIUS_KM = {"sun": 695700.0, "moon": 1737.4, "mercury": 2439.7, "venus": 6051.8, "mars": 3389.5,
              "jupiter": 69911.0, "saturn": 58232.0, "uranus": 25362.0, "neptune": 24622.0,
              "pluto": 1188.3}

NAMES = {"sun": "Sun", "moon": "Moon", "mercury": "Mercury", "venus": "Venus", "mars": "Mars",
         "jupiter": "Jupiter", "saturn": "Saturn", "uranus": "Uranus", "neptune": "Neptune",
         "pluto": "Pluto"}
BODY_KEYS = tuple(NAMES)

_EPS2000 = 23.439291111 * DEG
_SATURN_POLE = co.radec_to_vec(40.589, 83.537)      # J2000 north pole of Saturn's rings


def _solve_kepler(m: float, e: float) -> float:
    """Kepler's equation, E - e sin E = M (radians)."""
    m = (m + math.pi) % (2 * math.pi) - math.pi
    ecc = m + e * math.sin(m) if e < 0.8 else math.pi
    for _ in range(30):
        d = (ecc - e * math.sin(ecc) - m) / (1.0 - e * math.cos(ecc))
        ecc -= d
        if abs(d) < 1e-12:
            break
    return ecc


def heliocentric_j2000(key: str, jd_tt: float) -> np.ndarray:
    """Heliocentric position (AU) in J2000 *equatorial* axes. ``earth`` = Earth-Moon barycentre."""
    a0, ad, e0, ed, i0, idt, l0, ldt, p0, pdt, n0, ndt = _ELEMENTS[key]
    t = (jd_tt - tu.J2000) / 36525.0
    a, e, inc = a0 + ad * t, e0 + ed * t, (i0 + idt * t) * DEG
    lon_peri, node = (p0 + pdt * t) * DEG, (n0 + ndt * t) * DEG
    mean_lon = (l0 + ldt * t) * DEG
    omega = lon_peri - node
    ecc_anom = _solve_kepler(mean_lon - lon_peri, e)
    xp = a * (math.cos(ecc_anom) - e)
    yp = a * math.sqrt(1.0 - e * e) * math.sin(ecc_anom)
    co_, so_ = math.cos(omega), math.sin(omega)
    cn, sn = math.cos(node), math.sin(node)
    ci, si = math.cos(inc), math.sin(inc)
    x = (co_ * cn - so_ * sn * ci) * xp + (-so_ * cn - co_ * sn * ci) * yp
    y = (co_ * sn + so_ * cn * ci) * xp + (-so_ * sn + co_ * cn * ci) * yp
    z = (so_ * si) * xp + (co_ * si) * yp
    ce, se = math.cos(_EPS2000), math.sin(_EPS2000)
    return np.array([x, y * ce - z * se, y * se + z * ce])


# --------------------------------------------------------------------------- #
# Moon
# --------------------------------------------------------------------------- #
def moon_geocentric_date(jd_tt: float) -> tuple[np.ndarray, float]:
    """Geocentric Moon, equator/equinox of date: (vector in Earth radii, distance in ER)."""
    d = jd_tt - 2451543.5
    n = (125.1228 - 0.0529538083 * d) * DEG
    inc = 5.1454 * DEG
    w = (318.0634 + 0.1643573223 * d) * DEG
    a, e = 60.2666, 0.054900
    m = (115.3654 + 13.0649929509 * d) * DEG
    ms = (356.0470 + 0.9856002585 * d) * DEG
    ws = (282.9404 + 4.70935e-5 * d) * DEG
    ls = ms + ws
    lm = m + w + n
    dd = lm - ls
    f = lm - n

    ecc = _solve_kepler(m, e)
    xv, yv = a * (math.cos(ecc) - e), a * math.sqrt(1 - e * e) * math.sin(ecc)
    v, r = math.atan2(yv, xv), math.hypot(xv, yv)
    vw = v + w
    xh = r * (math.cos(n) * math.cos(vw) - math.sin(n) * math.sin(vw) * math.cos(inc))
    yh = r * (math.sin(n) * math.cos(vw) + math.cos(n) * math.sin(vw) * math.cos(inc))
    zh = r * math.sin(vw) * math.sin(inc)
    lon = math.atan2(yh, xh) / DEG
    lat = math.atan2(zh, math.hypot(xh, yh)) / DEG

    sin = math.sin
    lon += (-1.274 * sin(m - 2 * dd) + 0.658 * sin(2 * dd) - 0.186 * sin(ms)
            - 0.059 * sin(2 * m - 2 * dd) - 0.057 * sin(m - 2 * dd + ms) + 0.053 * sin(m + 2 * dd)
            + 0.046 * sin(2 * dd - ms) + 0.041 * sin(m - ms) - 0.035 * sin(dd)
            - 0.031 * sin(m + ms) - 0.015 * sin(2 * f - 2 * dd) + 0.011 * sin(m - 4 * dd))
    lat += (-0.173 * sin(f - 2 * dd) - 0.055 * sin(m - f - 2 * dd) - 0.046 * sin(m + f - 2 * dd)
            + 0.033 * sin(f + 2 * dd) + 0.017 * sin(2 * m + f))
    r += -0.58 * math.cos(m - 2 * dd) - 0.46 * math.cos(2 * dd)

    # ecliptic of date -> equatorial of date
    eps = tu.mean_obliquity_deg(jd_tt) * DEG
    cl, sl, cb, sb = math.cos(lon * DEG), math.sin(lon * DEG), math.cos(lat * DEG), math.sin(lat * DEG)
    xe, ye, ze = cb * cl, cb * sl, sb
    vec = np.array([xe, ye * math.cos(eps) - ze * math.sin(eps), ye * math.sin(eps) + ze * math.cos(eps)])
    return vec * r, r


def observer_vector_date(lst_deg: float, lat_deg: float) -> np.ndarray:
    """Observer position in Earth radii, equator-of-date axes (spherical-ish Earth)."""
    phi = lat_deg * DEG
    geoc = phi - 0.1924 * DEG * math.sin(2 * phi)
    rho = 0.99833 + 0.00167 * math.cos(2 * phi)
    th = lst_deg * DEG
    return rho * np.array([math.cos(geoc) * math.cos(th), math.cos(geoc) * math.sin(th), math.sin(geoc)])


# --------------------------------------------------------------------------- #
@dataclass
class Body:
    key: str
    name: str
    vec: np.ndarray            # unit vector, J2000 (topocentric for the Moon)
    ra: float                  # deg, J2000
    dec: float                 # deg, J2000
    dist_au: float             # geocentric distance
    helio_au: float            # distance from the Sun (0 for Sun/Moon)
    mag: float
    diam_arcsec: float
    elongation: float          # deg from the Sun
    phase_angle: float         # deg
    illuminated: float         # 0..1
    bright_limb_pa: float | None = None   # deg, position angle of the Sun's direction (N through E)

    def as_dict(self) -> dict:
        return {
            "key": self.key, "name": self.name, "ra": self.ra, "dec": self.dec,
            "ra_hms": co.format_ra(self.ra), "dec_dms": co.format_dec(self.dec),
            "distance_au": self.dist_au, "mag": self.mag,
            "diameter_arcsec": self.diam_arcsec, "elongation": self.elongation,
            "phase_angle": self.phase_angle, "illuminated": self.illuminated,
        }


def _unit(v):
    return v / np.linalg.norm(v)


def _position_angle(ra1, dec1, ra2, dec2) -> float:
    """Position angle of point 2 as seen from point 1 (deg, N through E)."""
    a1, d1, a2, d2 = ra1 * DEG, dec1 * DEG, ra2 * DEG, dec2 * DEG
    return math.degrees(math.atan2(math.cos(d2) * math.sin(a2 - a1),
                                   math.cos(d1) * math.sin(d2) - math.sin(d1) * math.cos(d2) * math.cos(a2 - a1))) % 360.0


def compute_bodies(jd_ut: float, lat: float = 0.0, lon: float = 0.0, keys=BODY_KEYS) -> dict[str, Body]:
    """Geocentric (Moon: topocentric) positions of the requested bodies."""
    jd_tt = tu.jd_ut_to_tt(jd_ut)
    earth = heliocentric_j2000("earth", jd_tt)
    sun_geo = -earth
    sun_dist = float(np.linalg.norm(sun_geo))
    sun_unit = sun_geo / sun_dist
    sun_ra, sun_dec = (float(x) for x in co.vec_to_radec(sun_unit))

    out: dict[str, Body] = {}
    for key in keys:
        if key == "sun":
            out[key] = Body("sun", "Sun", sun_unit, sun_ra, sun_dec, sun_dist, 0.0, -26.74 + 5 * math.log10(sun_dist),
                            2 * math.degrees(math.asin(_RADIUS_KM["sun"] / (sun_dist * AU_KM))) * 3600,
                            0.0, 0.0, 1.0)
        elif key == "moon":
            vec_date, r_er = moon_geocentric_date(jd_tt)
            lst = tu.lst_deg(jd_ut, lon)
            topo = vec_date - observer_vector_date(lst, lat)
            p = co.precession_matrix(jd_tt)
            unit = _unit(p.T @ topo)
            ra, dec = (float(x) for x in co.vec_to_radec(unit))
            dist_km = float(np.linalg.norm(topo)) * EARTH_RADIUS_KM
            geo_unit = _unit(p.T @ vec_date)
            psi = math.acos(float(np.clip(geo_unit @ sun_unit, -1, 1)))
            sun_km = sun_dist * AU_KM
            phase = math.atan2(sun_km * math.sin(psi), r_er * EARTH_RADIUS_KM - sun_km * math.cos(psi))
            phase_deg = abs(math.degrees(phase))
            k = (1 + math.cos(phase)) / 2
            mag = -12.73 + 0.026 * phase_deg + 4e-9 * phase_deg**4
            out[key] = Body("moon", "Moon", unit, ra, dec, dist_km / AU_KM, 0.0, mag,
                            2 * math.degrees(math.asin(_RADIUS_KM["moon"] / dist_km)) * 3600,
                            math.degrees(psi), phase_deg, k, _position_angle(ra, dec, sun_ra, sun_dec))
        else:
            helio = heliocentric_j2000(key, jd_tt)
            geo = helio - earth
            for _ in range(2):                          # light-time
                geo_dist = float(np.linalg.norm(geo))
                helio = heliocentric_j2000(key, jd_tt - geo_dist / C_AU_PER_DAY)
                geo = helio - earth
            dist = float(np.linalg.norm(geo))
            unit = geo / dist
            ra, dec = (float(x) for x in co.vec_to_radec(unit))
            r = float(np.linalg.norm(helio))
            cos_i = (r * r + dist * dist - sun_dist * sun_dist) / (2 * r * dist)
            phase_deg = math.degrees(math.acos(float(np.clip(cos_i, -1, 1))))
            elong = math.degrees(math.acos(float(np.clip(unit @ sun_unit, -1, 1))))
            mag = _H_MAG[key] + 5 * math.log10(r * dist)
            i = phase_deg
            if key == "mercury":
                mag += 0.0380 * i - 0.000273 * i**2 + 0.000002 * i**3 + 0.18
            elif key == "venus":
                mag += 0.0009 * i + 0.000239 * i**2 - 0.00000065 * i**3
            elif key == "mars":
                mag += 0.016 * i
            elif key == "jupiter":
                mag += 0.005 * i
            elif key == "saturn":
                sin_b = abs(float(_SATURN_POLE @ (-unit)))
                mag += -2.60 * sin_b + 1.25 * sin_b**2
            out[key] = Body(key, NAMES[key], unit, ra, dec, dist, r, mag,
                            2 * math.degrees(math.asin(min(1.0, _RADIUS_KM[key] / (dist * AU_KM)))) * 3600,
                            elong, phase_deg, (1 + math.cos(phase_deg * DEG)) / 2)
    return out
