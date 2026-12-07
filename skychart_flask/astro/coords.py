"""Celestial coordinate systems and the J2000 -> chart-frame pipeline.

Everything is vectorised with numpy: positions travel as unit vectors of shape
(N, 3) so a 100k-star catalog is transformed in a few milliseconds.

Chart frames (``lon = atan2(Y, X)``, ``lat = asin(Z)``):

``eq``   equatorial, equinox of the chart (J2000 or of date)
``hz``   horizontal, lon = -azimuth (azimuth measured N -> E), lat = altitude.
         The minus sign keeps the same handedness as RA so the projection code
         is frame-agnostic (the same trick as ``ar := -a`` in CdC's Projection).
``gal``  galactic (IAU 1958, via the Hipparcos J2000 matrix)
``ecl``  ecliptic of date
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import timeutil as tu

DEG = math.pi / 180.0
ARCSEC = DEG / 3600.0
FRAMES = ("eq", "hz", "gal", "ecl")

# J2000 equatorial -> galactic rotation (ESA, The Hipparcos and Tycho Catalogues, vol. 1)
_EQ_TO_GAL = np.array(
    [
        [-0.0548755604162154, -0.8734370902348850, -0.4838350155487132],
        [+0.4941094278755837, -0.4448296299600112, +0.7469822444972189],
        [-0.8676661490190047, -0.1980763734312015, +0.4559837761750669],
    ]
)


def radec_to_vec(ra_deg, dec_deg) -> np.ndarray:
    ra = np.asarray(ra_deg, dtype=float) * DEG
    de = np.asarray(dec_deg, dtype=float) * DEG
    cd = np.cos(de)
    return np.stack([cd * np.cos(ra), cd * np.sin(ra), np.sin(de)], axis=-1)


def vec_to_radec(v) -> tuple[np.ndarray, np.ndarray]:
    """Unit vectors -> (lon_deg in [0, 360), lat_deg)."""
    v = np.asarray(v, dtype=float)
    lon = np.degrees(np.arctan2(v[..., 1], v[..., 0])) % 360.0
    lat = np.degrees(np.arctan2(v[..., 2], np.hypot(v[..., 0], v[..., 1])))
    return lon, lat


def angular_separation_deg(lon1, lat1, lon2, lat2):
    """Great-circle separation (haversine form, stable for small angles)."""
    l1, b1, l2, b2 = (np.radians(np.asarray(x, dtype=float)) for x in (lon1, lat1, lon2, lat2))
    s = (np.sin((b2 - b1) / 2) ** 2 + np.cos(b1) * np.cos(b2) * np.sin((l2 - l1) / 2) ** 2)
    return np.degrees(2 * np.arcsin(np.sqrt(np.clip(s, 0, 1))))


def precession_matrix(jd_tt: float) -> np.ndarray:
    """Rotation J2000 -> mean equator/equinox of date (IAU 1976, Meeus ch. 21)."""
    t = tu.centuries(jd_tt)
    zeta = (2306.2181 * t + 0.30188 * t**2 + 0.017998 * t**3) * ARCSEC
    z = (2306.2181 * t + 1.09468 * t**2 + 0.018203 * t**3) * ARCSEC
    theta = (2004.3109 * t - 0.42665 * t**2 - 0.041833 * t**3) * ARCSEC

    def rz(a):
        c, s = math.cos(a), math.sin(a)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

    ct, st = math.cos(theta), math.sin(theta)
    ry = np.array([[ct, 0.0, -st], [0.0, 1.0, 0.0], [st, 0.0, ct]])
    return rz(z) @ ry @ rz(zeta)


def ecliptic_matrix(eps_deg: float) -> np.ndarray:
    """Equatorial -> ecliptic rotation for obliquity ``eps_deg``."""
    c, s = math.cos(eps_deg * DEG), math.sin(eps_deg * DEG)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]])


def horizon_matrix(lst_deg: float, lat_deg: float) -> np.ndarray:
    """Equator of date -> horizon frame (X = north, Y = -east, Z = up)."""
    th, ph = lst_deg * DEG, lat_deg * DEG
    north = [-math.sin(ph) * math.cos(th), -math.sin(ph) * math.sin(th), math.cos(ph)]
    east = [-math.sin(th), math.cos(th), 0.0]
    up = [math.cos(ph) * math.cos(th), math.cos(ph) * math.sin(th), math.sin(ph)]
    return np.array([north, [-e for e in east], up])


def refraction_deg(alt_deg):
    """Atmospheric refraction for a *true* altitude (Saemundsson), degrees."""
    h = np.asarray(alt_deg, dtype=float)
    h_clip = np.clip(h, -1.9, 90.0)
    r = 1.02 / np.tan((h_clip + 10.3 / (h_clip + 5.11)) * DEG) / 60.0
    # fade out below the horizon so the correction stays finite and smooth
    fade = np.clip((h + 2.0) / 2.0, 0.0, 1.0)
    return r * fade


def unrefract_deg(app_alt_deg):
    """Correction (degrees, negative) taking an *apparent* altitude back to the true one.

    Solved by fixed-point iteration on :func:`refraction_deg`, so it is the exact
    inverse of the forward formula (what is drawn is what a click maps back to).
    """
    app = np.asarray(app_alt_deg, dtype=float)
    true = app.copy()
    for _ in range(6):
        true = app - refraction_deg(true)
    return true - app


@dataclass
class SkyTransform:
    """All the rotations needed to go between J2000 and a chart frame."""

    jd_ut: float
    lat: float
    lon: float
    equinox: str = "j2000"      # for the 'eq' frame: 'j2000' or 'date'
    refraction: bool = False

    def __post_init__(self):
        self.jd_tt = tu.jd_ut_to_tt(self.jd_ut)
        self.lst = tu.lst_deg(self.jd_ut, self.lon)
        self.eps = tu.mean_obliquity_deg(self.jd_tt)
        self.precession = precession_matrix(self.jd_tt)          # J2000 -> date
        self._m_hz = horizon_matrix(self.lst, self.lat)           # date -> hz
        self._m_ecl = ecliptic_matrix(self.eps)                   # date -> ecl

    # -- forward ----------------------------------------------------------
    def to_date(self, v):
        return np.asarray(v) @ self.precession.T

    def j2000_to_frame(self, v, frame: str) -> np.ndarray:
        v = np.asarray(v, dtype=float)
        if frame == "eq":
            return v if self.equinox == "j2000" else v @ self.precession.T
        if frame == "gal":
            return v @ _EQ_TO_GAL.T
        d = v @ self.precession.T
        if frame == "ecl":
            return d @ self._m_ecl.T
        if frame == "hz":
            h = d @ self._m_hz.T
            if self.refraction:
                h = self._refract(h)
            return h
        raise ValueError(f"unknown frame {frame!r}")

    def date_to_hz(self, v) -> np.ndarray:
        """Equator-of-date vectors -> horizon frame (no refraction)."""
        return np.asarray(v) @ self._m_hz.T

    # -- inverse ----------------------------------------------------------
    def frame_to_j2000(self, v, frame: str) -> np.ndarray:
        v = np.asarray(v, dtype=float)
        if frame == "eq":
            return v if self.equinox == "j2000" else v @ self.precession
        if frame == "gal":
            return v @ _EQ_TO_GAL
        if frame == "ecl":
            return (v @ self._m_ecl) @ self.precession
        if frame == "hz":
            if self.refraction:
                v = self._unrefract(v)
            return (v @ self._m_hz) @ self.precession
        raise ValueError(f"unknown frame {frame!r}")

    # -- refraction on hz vectors ----------------------------------------
    @staticmethod
    def _shift_alt(v, delta_deg):
        lon = np.arctan2(v[..., 1], v[..., 0])
        alt = np.arcsin(np.clip(v[..., 2], -1, 1)) + delta_deg * DEG
        alt = np.clip(alt, -math.pi / 2, math.pi / 2)
        ca = np.cos(alt)
        return np.stack([ca * np.cos(lon), ca * np.sin(lon), np.sin(alt)], axis=-1)

    def _refract(self, v):
        alt = np.degrees(np.arcsin(np.clip(v[..., 2], -1, 1)))
        return self._shift_alt(v, refraction_deg(alt))

    def _unrefract(self, v):
        alt = np.degrees(np.arcsin(np.clip(v[..., 2], -1, 1)))
        return self._shift_alt(v, unrefract_deg(alt))

    # -- convenience ------------------------------------------------------
    def altaz(self, v_j2000):
        """(altitude_deg, azimuth_deg N->E) for J2000 vectors, honouring refraction."""
        h = self.j2000_to_frame(v_j2000, "hz")
        alt = np.degrees(np.arcsin(np.clip(h[..., 2], -1, 1)))
        az = (-np.degrees(np.arctan2(h[..., 1], h[..., 0]))) % 360.0
        return alt, az


def frame_lonlat(v):
    """Frame vectors -> (lon_deg, lat_deg) with lon in (-180, 180]."""
    v = np.asarray(v, dtype=float)
    lon = np.degrees(np.arctan2(v[..., 1], v[..., 0]))
    lat = np.degrees(np.arctan2(v[..., 2], np.hypot(v[..., 0], v[..., 1])))
    return lon, lat


def lonlat_to_frame_vec(lon_deg, lat_deg):
    return radec_to_vec(lon_deg, lat_deg)


# Greek-free helpers for display ----------------------------------------------
def format_ra(ra_deg: float) -> str:
    # work in tenths of a second so rounding carries correctly (never "60.0s")
    t = int(round((ra_deg % 360.0) / 15.0 * 36000)) % 864000
    hh, rem = divmod(t, 36000)
    mm, ss = divmod(rem, 600)
    return f"{hh:02d}h{mm:02d}m{ss / 10:04.1f}s"


def format_dec(dec_deg: float) -> str:
    sign = "-" if dec_deg < 0 else "+"
    t = int(round(abs(dec_deg) * 36000))
    dd, rem = divmod(t, 36000)
    mm, ss = divmod(rem, 600)
    return f"{sign}{dd:02d}°{mm:02d}′{ss / 10:04.1f}″"
