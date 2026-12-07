"""Map projections (vectorised port of the idea behind CdC's ``Proj2``/``InvProj2``).

A :class:`Projection` maps unit vectors given in a chart frame (see
:mod:`skychart_flask.astro.coords`) to pixel coordinates and back.

Supported kinds
    arc  zenithal equidistant   (CdC default, any field up to 360 deg)
    stg  stereographic          (conformal, up to ~340 deg)
    tan  gnomonic               (great circles are straight, < 170 deg)
    sin  orthographic           (one hemisphere)
    car  plate carree
    mer  Mercator

Conventions: north is up and east is on the left (sky-atlas view) before
``rotation`` (degrees, counter-clockwise on screen) and ``flip`` (mirror image)
are applied.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

DEG = math.pi / 180.0

#: kind -> (label, max field of view in degrees)
PROJECTIONS = {
    "arc": ("Equidistant (ARC)", 360.0),
    "stg": ("Stereographic (STG)", 340.0),
    "tan": ("Gnomonic (TAN)", 170.0),
    "sin": ("Orthographic (SIN)", 180.0),
    "car": ("Plate carrée (CAR)", 360.0),
    "mer": ("Mercator (MER)", 360.0),
}
_CYLINDRICAL = ("car", "mer")
# largest angular distance from the centre that can be drawn
_C_MAX = {"arc": math.pi, "stg": 170.0 * DEG, "tan": 88.0 * DEG, "sin": math.pi / 2}


def _radius(kind: str, c):
    if kind == "arc":
        return c
    if kind == "stg":
        return 2.0 * np.tan(c / 2.0)
    if kind == "tan":
        return np.tan(c)
    if kind == "sin":
        return np.sin(c)
    raise ValueError(kind)


def _inv_radius(kind: str, r):
    if kind == "arc":
        return r
    if kind == "stg":
        return 2.0 * np.arctan(r / 2.0)
    if kind == "tan":
        return np.arctan(r)
    if kind == "sin":
        return np.arcsin(np.clip(r, -1.0, 1.0))
    raise ValueError(kind)


def _merc_y(lat):
    lat = np.clip(lat, -85.0 * DEG, 85.0 * DEG)
    return np.log(np.tan(math.pi / 4.0 + lat / 2.0))


def _inv_merc_y(y):
    return 2.0 * np.arctan(np.exp(y)) - math.pi / 2.0


@dataclass
class Projection:
    kind: str = "arc"
    width: int = 900
    height: int = 600
    fov: float = 60.0              # field width in degrees (along x)
    lon0: float = 0.0              # centre longitude, deg (chart frame)
    lat0: float = 0.0              # centre latitude, deg
    rotation: float = 0.0          # degrees, CCW on screen
    flip: bool = False             # mirror image

    scale: float = field(init=False)   # pixels per unit of projected radius

    def __post_init__(self):
        if self.kind not in PROJECTIONS:
            raise ValueError(f"unknown projection {self.kind!r}")
        self.fov = float(np.clip(self.fov, 0.001, PROJECTIONS[self.kind][1]))
        self.cy_deg = self.lat0
        self._l0 = self.lon0 * DEG
        self._b0 = self.lat0 * DEG
        cl, sl, cb, sb = math.cos(self._l0), math.sin(self._l0), math.cos(self._b0), math.sin(self._b0)
        self._c0 = np.array([cb * cl, cb * sl, sb])
        self._east = np.array([-sl, cl, 0.0])
        self._north = np.array([-sb * cl, -sb * sl, cb])
        half = self.fov * DEG / 2.0
        if self.kind in _CYLINDRICAL:
            self.scale = self.width / (self.fov * DEG)
            self._y0 = float(_merc_y(self._b0)) if self.kind == "mer" else self._b0
            self.rotation = 0.0
        else:
            self.scale = (self.width / 2.0) / float(_radius(self.kind, min(half, _C_MAX[self.kind] - 1e-6)))
        rot = self.rotation * DEG
        self._cr, self._sr = math.cos(rot), math.sin(rot)
        self.cx_px, self.cy_px = self.width / 2.0, self.height / 2.0

    # ------------------------------------------------------------------ #
    @property
    def px_per_deg(self) -> float:
        """Approximate pixels per degree at the centre of the field."""
        return self.scale * DEG

    @property
    def half_diagonal_deg(self) -> float:
        """Rough angular radius of the circle that contains the whole viewport."""
        if self.kind in _CYLINDRICAL:
            return min(180.0, 0.5 * math.hypot(self.width, self.height) / self.px_per_deg)
        half_w = math.hypot(self.width / 2.0, self.height / 2.0) / self.scale
        return min(180.0, math.degrees(float(_inv_radius_safe(self.kind, half_w))))

    # ------------------------------------------------------------------ #
    def project(self, v, margin: float = 0.0):
        """Unit vectors (N,3) -> (x_px, y_px, visible).  Invisible points get NaN."""
        v = np.atleast_2d(np.asarray(v, dtype=float))
        if self.kind in _CYLINDRICAL:
            lon = np.arctan2(v[:, 1], v[:, 0])
            lat = np.arcsin(np.clip(v[:, 2], -1.0, 1.0))
            dlon = (lon - self._l0 + math.pi) % (2.0 * math.pi) - math.pi
            yy = _merc_y(lat) if self.kind == "mer" else lat
            sx = -dlon
            sy = yy - self._y0
            vis = np.ones(len(v), dtype=bool)
            if self.kind == "mer":
                vis &= np.abs(lat) < 85.0 * DEG
        else:
            cosc = v @ self._c0
            xe = v @ self._east
            yn = v @ self._north
            sinc = np.hypot(xe, yn)
            c = np.arctan2(sinc, cosc)
            vis = c < _C_MAX[self.kind]
            with np.errstate(divide="ignore", invalid="ignore"):
                k = np.where(sinc > 1e-15, _radius(self.kind, np.where(vis, c, 0.0)) / sinc, 0.0)
            sx = -xe * k          # east to the left
            sy = yn * k
        # field rotation (CCW) then mirror
        rx = sx * self._cr - sy * self._sr
        ry = sx * self._sr + sy * self._cr
        if self.flip:
            rx = -rx
        x = self.cx_px + self.scale * rx
        y = self.cy_px - self.scale * ry
        if margin is not None:
            vis = vis & (x > -margin) & (x < self.width + margin) & (y > -margin) & (y < self.height + margin)
        x = np.where(vis, x, np.nan)
        y = np.where(vis, y, np.nan)
        return x, y, vis

    # ------------------------------------------------------------------ #
    def unproject(self, x, y):
        """Pixels -> (unit vectors, valid mask) in the chart frame."""
        x = np.atleast_1d(np.asarray(x, dtype=float))
        y = np.atleast_1d(np.asarray(y, dtype=float))
        rx = (x - self.cx_px) / self.scale
        ry = -(y - self.cy_px) / self.scale
        if self.flip:
            rx = -rx
        sx = rx * self._cr + ry * self._sr
        sy = -rx * self._sr + ry * self._cr
        if self.kind in _CYLINDRICAL:
            lon = self._l0 - sx
            yy = sy + self._y0
            lat = _inv_merc_y(yy) if self.kind == "mer" else yy
            valid = np.abs(lat) <= math.pi / 2
            lat = np.clip(lat, -math.pi / 2, math.pi / 2)
            cl = np.cos(lat)
            return np.stack([cl * np.cos(lon), cl * np.sin(lon), np.sin(lat)], axis=-1), valid
        xe, yn = -sx, sy
        r = np.hypot(xe, yn)
        c = _inv_radius_safe(self.kind, r)
        valid = c < _C_MAX[self.kind]
        with np.errstate(divide="ignore", invalid="ignore"):
            ux = np.where(r > 1e-15, xe / r, 0.0)
            uy = np.where(r > 1e-15, yn / r, 0.0)
        sc, cc = np.sin(c), np.cos(c)
        v = (cc[:, None] * self._c0 + (sc * ux)[:, None] * self._east + (sc * uy)[:, None] * self._north)
        return v, valid

    # ------------------------------------------------------------------ #
    def north_angle(self, v):
        """Screen angle (radians, CCW from +x) of the direction towards the frame's north pole.

        Used to orient galaxies (position angle is measured from north through east).
        """
        v = np.atleast_2d(np.asarray(v, dtype=float))
        eps = 1e-3
        lat = np.arcsin(np.clip(v[:, 2], -1, 1)) + eps
        lon = np.arctan2(v[:, 1], v[:, 0])
        cl = np.cos(lat)
        v2 = np.stack([cl * np.cos(lon), cl * np.sin(lon), np.sin(lat)], axis=-1)
        x1, y1, _ = self.project(v, margin=None)
        x2, y2, _ = self.project(v2, margin=None)
        return np.arctan2(-(y2 - y1), x2 - x1)       # screen y is down


def _inv_radius_safe(kind: str, r):
    r = np.asarray(r, dtype=float)
    if kind == "sin":
        return np.where(r <= 1.0, np.arcsin(np.clip(r, 0, 1)), 10.0)    # >1 -> invalid
    return _inv_radius(kind, r)
