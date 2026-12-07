"""Scene: everything derived from ChartParams that both the renderer and the
pointer queries (identify / pan) need - transforms, projection, limits, bodies."""
from __future__ import annotations

import math
from functools import cached_property

import numpy as np

from ..astro import coords as co
from ..astro import solarsys as ss
from ..astro.projection import Projection
from ..catalog import Catalog
from ..chart import ChartParams


class Scene:
    def __init__(self, params: ChartParams, catalog: Catalog | None = None):
        self.p = params
        self.cat = catalog or Catalog.get()
        self.st = co.SkyTransform(params.jd_ut, params.lat, params.lon, params.equinox, params.refraction)
        lon0, lat0 = params.projection_center
        self.proj = Projection(params.projection, params.width, params.height, params.fov,
                               lon0, lat0, params.rotation, params.flip)
        self.frame = params.frame

    # -- sky state ----------------------------------------------------- #
    @cached_property
    def bodies(self) -> dict[str, ss.Body]:
        return ss.compute_bodies(self.p.jd_ut, self.p.lat, self.p.lon)

    @cached_property
    def sun_altitude(self) -> float:
        alt, _ = self.st.altaz(self.bodies["sun"].vec)
        return float(alt)

    @property
    def twilight(self) -> float:
        """0 = full night, 1 = full day (only meaningful in the horizontal frame)."""
        if not (self.p.daylight and self.frame == "hz"):
            return 0.0
        return float(np.clip((self.sun_altitude + 18.0) / 24.0, 0.0, 1.0))

    @property
    def hides_below_horizon(self) -> bool:
        return self.frame == "hz" and self.p.ground

    # -- limits ---------------------------------------------------------- #
    @cached_property
    def star_limit(self) -> float:
        if self.p.mag_limit is not None:
            lim = self.p.mag_limit
        else:
            lim = 6.0 + 1.2 * math.log2(180.0 / max(self.p.fov, 0.01))
            lim = float(np.clip(lim, 4.5, 10.5))
        if self.frame == "hz" and self.p.daylight:
            # naked-eye limiting magnitude vs. Sun altitude (rough twilight curve)
            cap = float(np.interp(self.sun_altitude, [-18.0, -12.0, -6.0, -2.0, 0.0], [12.0, 5.5, 2.8, 0.5, -3.0]))
            lim = min(lim, cap)
        return lim

    @cached_property
    def dso_limit(self) -> float:
        if self.p.dso_limit is not None:
            return self.p.dso_limit
        lim = 8.3 + 1.7 * math.log2(60.0 / max(self.p.fov, 0.01))
        return float(np.clip(lim, 6.0, 15.0))

    # -- conversions ------------------------------------------------------ #
    def to_chart(self, v_j2000) -> np.ndarray:
        return self.st.j2000_to_frame(v_j2000, self.frame)

    def project_j2000(self, v_j2000, margin: float = 0.0):
        return self.proj.project(self.to_chart(v_j2000), margin=margin)

    def visible_mask(self, chart_vec: np.ndarray) -> np.ndarray:
        """True where the object is above the horizon (when the ground is drawn)."""
        if self.hides_below_horizon:
            return chart_vec[:, 2] > -0.002
        return np.ones(len(chart_vec), dtype=bool)

    # -- pointer queries -------------------------------------------------- #
    def pointer(self, x: float, y: float) -> dict | None:
        """Sky coordinates under a pixel, in every frame."""
        v, valid = self.proj.unproject([x], [y])
        if not valid[0]:
            return None
        j = self.st.frame_to_j2000(v, self.frame)[0]
        ra, dec = (float(a) for a in co.vec_to_radec(j))
        alt, az = self.st.altaz(j)
        glon, glat = (float(a) for a in co.vec_to_radec(self.st.j2000_to_frame(j, "gal")))
        elon, elat = (float(a) for a in co.vec_to_radec(self.st.j2000_to_frame(j, "ecl")))
        clon, clat = (float(a) for a in co.vec_to_radec(v[0]))
        if self.frame == "hz":
            clon = (-clon) % 360.0          # report azimuth, not -azimuth
        return {
            "ra": ra, "dec": dec, "ra_hms": co.format_ra(ra), "dec_dms": co.format_dec(dec),
            "alt": float(alt), "az": float(az), "gal_l": glon, "gal_b": glat,
            "ecl_lon": elon, "ecl_lat": elat,
            "center_lon": clon, "center_lat": clat, "vec": j,
        }

    def identify(self, x: float, y: float, radius_px: float = 12.0) -> list[dict]:
        """Objects near a pixel, nearest first (solar-system bodies, DSOs, stars)."""
        ptr = self.pointer(x, y)
        if ptr is None:
            return []
        target = ptr["vec"]
        ppd = self.proj.px_per_deg
        max_sep = max(radius_px / ppd, 1e-4)
        found: list[tuple[float, dict]] = []

        def sep_deg(vecs):
            return np.degrees(np.arccos(np.clip(vecs @ target, -1.0, 1.0)))

        if self.p.planets:
            for key, b in self.bodies.items():
                if self.hides_below_horizon and self.st.altaz(b.vec)[0] < -0.1:
                    continue
                s = float(sep_deg(b.vec[None, :])[0])
                if s <= max(max_sep, b.diam_arcsec / 7200.0):
                    d = b.as_dict()
                    d["kind"] = "planet"
                    alt, az = self.st.altaz(b.vec)
                    d["alt"], d["az"] = float(alt), float(az)
                    found.append((s - 5.0, d))

        if self.p.dso:
            cat = self.cat
            seps = sep_deg(cat.dso_vec)
            mag = cat.dso_mag
            size_deg = np.nan_to_num(cat.dso["majax"].astype(float), nan=1.0) / 120.0
            lim = self.dso_limit
            for i in np.where(seps <= np.maximum(max_sep, size_deg))[0]:
                if cat.dso["messier"][i] or (not np.isnan(mag[i]) and mag[i] <= lim):
                    found.append((float(seps[i]) - 1.0, cat.dso_info(int(i))))

        if self.p.stars:
            cat = self.cat
            n = min(cat.star_count_brighter(self.star_limit), self.p.max_stars)
            if n:
                vecs = cat.stars_at_epoch(n, self.p.jd_ut)
                seps = sep_deg(vecs)
                for i in np.where(seps <= max_sep)[0]:
                    found.append((float(seps[i]), cat.star_info(int(i), self.p.jd_ut)))

        found.sort(key=lambda t: t[0])
        out = []
        for s, d in found[:8]:
            d["separation_arcmin"] = round(max(s, 0.0) * 60.0, 2) if s > 0 else 0.0
            out.append(d)
        return out
