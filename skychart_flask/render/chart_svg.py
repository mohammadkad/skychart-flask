"""SVG sky chart renderer.

Layer order (back to front): sky, Milky Way, grid, constellation boundaries,
constellation lines, deep-sky objects, stars, solar-system bodies, labels,
ground / horizon, overlay.  Stars are batched into one path per (size, colour)
so a chart with 20k stars stays around 200 KB.
"""
from __future__ import annotations

import math
from collections import defaultdict
from datetime import datetime

import numpy as np

from ..astro import coords as co
from ..astro import timeutil as tu
from ..astro.projection import PROJECTIONS
from .milkyway import milky_way_image
from .scene import Scene
from .svgutil import LabelPlacer, esc, fmt, polyline_path, segments_path
from .themes import bv_bin, bv_palette, get_theme, lerp_hex

FONT = "DejaVu Sans, Helvetica, Arial, sans-serif"
GALAXY = {"G", "GPair", "GTrpl", "GGroup"}
CLUSTER = {"OCl", "GCl", "Cl+N", "*Ass"}
NEBULA = {"Neb", "HII", "RfN", "EmN", "SNR", "DrkN"}

EQ_LON_STEPS = [90, 45, 30, 15, 7.5, 3.75, 2.5, 1.25, 0.5, 0.25, 0.125, 0.0416667, 0.0208333]
DEG_STEPS = [90, 45, 30, 20, 15, 10, 5, 2, 1, 0.5, 0.25, 0.1, 0.05, 0.02, 0.01, 0.005]
GREEK_ABBR = {}  # kept for future label styles


def _pick_step(steps, target):
    for s in steps:
        if s <= target:
            return s
    return steps[-1]


class _Svg:
    """Tiny accumulator that keeps layers in drawing order."""

    def __init__(self):
        self.parts: list[str] = []

    def add(self, s: str):
        if s:
            self.parts.append(s)


def render_svg(scene: Scene) -> tuple[str, dict]:
    """Render ``scene`` and return ``(svg_text, metadata)``."""
    return _Renderer(scene).render()


class _Renderer:
    def __init__(self, scene: Scene):
        self.sc = scene
        self.p = scene.p
        self.cat = scene.cat
        self.proj = scene.proj
        self.st = scene.st
        self.th = get_theme(self.p.theme)
        self.W, self.H = self.p.width, self.p.height
        self.k = math.sqrt(self.W * self.H) / 800.0          # global size factor
        self.placer = LabelPlacer(self.W, self.H)
        self.out = _Svg()
        self.meta: dict = {"stars_drawn": 0, "dso_drawn": 0}
        self.bg = self.th["bg"]
        tw = scene.twilight
        if tw > 0:
            self.bg = lerp_hex(self.th["bg"], self.th["sky_day"], tw)
        self.label_candidates_stars: list = []

    def _text(self, key: str) -> str:
        """Theme text colour, darkened against a bright daytime sky."""
        return lerp_hex(self.th[key], "#0b1b33", self.sc.twilight * 0.85)

    # ------------------------------------------------------------------ #
    def render(self) -> tuple[str, dict]:
        p, sc = self.p, self.sc
        o = self.out
        o.add(f'<rect width="{self.W}" height="{self.H}" fill="{self.bg}"/>')
        if p.info:                                   # keep labels out from under the info text
            self.placer.reserve(0, 0, 420 * self.k, 62 * self.k)
        if p.milkyway and p.fov >= 4 and sc.twilight < 0.5:
            self._milky_way()
        for gf in p.grid_frames:
            self._grid(gf)
        if p.const_bounds:
            self._boundaries()
        if p.const_lines:
            self._const_lines()
        if p.dso and sc.twilight < 0.7:
            self._dso()
        if p.stars:
            self._stars()
        if p.planets:
            self._bodies()
        if p.const_labels:
            self._const_labels()
        if self.sc.frame == "hz" and p.ground:
            self._ground()
        if sc.frame == "hz":
            self._cardinals()
        if p.info:
            self._info()
        self.meta.update({"star_limit": round(sc.star_limit, 2), "dso_limit": round(sc.dso_limit, 2),
                          "sun_altitude": round(sc.sun_altitude, 2)})
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.W}" height="{self.H}" '
               f'viewBox="0 0 {self.W} {self.H}" font-family="{FONT}">'
               f'<defs><clipPath id="view"><rect width="{self.W}" height="{self.H}"/></clipPath></defs>'
               f'<g clip-path="url(#view)">{"".join(o.parts)}</g></svg>')
        return svg, self.meta

    # ------------------------------------------------------------------ #
    def _milky_way(self):
        sc = self.sc
        vec = sc.to_chart(self.cat.mw_vec)
        res = milky_way_image(self.cat, self.proj, vec, self.th["mw_rgb"], self.th["mw_alpha"] * (1.0 - 2.0 * sc.twilight))
        if res:
            uri, w, h = res
            self.out.add(f'<image href="{uri}" x="0" y="0" width="{w}" height="{h}" preserveAspectRatio="none"/>')

    # ------------------------------------------------------------------ #
    def _grid(self, gf: str):
        sc, proj = self.sc, self.proj
        color = self.th["grid"][gf]
        sign = -1.0 if gf == "hz" else 1.0                     # hz frame stores -azimuth
        centre_chart = proj._c0                                # unit vector of the projection centre
        c_j = sc.st.frame_to_j2000(centre_chart, sc.frame)
        c_g = sc.st.j2000_to_frame(c_j, gf)
        lon_c, lat_c = (float(a) for a in co.frame_lonlat(c_g))
        lon_c *= sign
        radius = min(proj.half_diagonal_deg * 1.15 + 2.0, 180.0)
        fov = max(radius, 1e-3)

        lat_step = _pick_step(DEG_STEPS if gf != "eq" else [30, 15, 10, 5, 2, 1, 0.5, 0.25, 0.1, 0.05, 0.02, 0.01, 0.005],
                              max(fov / 3.0, 0.005))
        lon_steps = EQ_LON_STEPS if gf == "eq" else DEG_STEPS
        lon_step = _pick_step(lon_steps, max(fov / 3.0, 0.005))
        pole_in_view = abs(lat_c) + radius >= 89.0

        lat_lo, lat_hi = max(-90.0, lat_c - radius), min(90.0, lat_c + radius)
        if pole_in_view:
            lon_lo, lon_hi = lon_c - 180.0, lon_c + 180.0
        else:
            half = math.degrees(math.asin(min(1.0, math.sin(math.radians(radius)) / math.cos(math.radians(lat_c)))))
            lon_lo, lon_hi = lon_c - half, lon_c + half
        spacing = max(radius / 160.0, 0.004)

        d_parts: list[str] = []
        labels: list[tuple[float, float, str, str]] = []

        def emit(lons, lats, text):
            vec = co.radec_to_vec(np.asarray(lons) * sign, lats)
            chart = sc.st.j2000_to_frame(sc.st.frame_to_j2000(vec, gf), sc.frame)
            x, y, vis = proj.project(chart, margin=40)
            if sc.hides_below_horizon:
                vis &= chart[:, 2] > -0.002
                x, y = np.where(vis, x, np.nan), np.where(vis, y, np.nan)
            if not vis.any():
                return
            d_parts.append(polyline_path(x, y, break_px=0.7 * max(self.W, self.H)))
            inside = vis & (x > 4) & (x < self.W - 4) & (y > 4) & (y < self.H - 4)
            if inside.any():
                idx = np.where(inside)[0]
                edge = np.minimum.reduce([x[idx], self.W - x[idx], y[idx], self.H - y[idx]])
                j = idx[int(np.argmin(edge))]
                labels.append((float(x[j]), float(y[j]), text, gf))

        # parallels (constant latitude)
        k0, k1 = math.ceil(lat_lo / lat_step), math.floor(lat_hi / lat_step)
        if k1 - k0 <= 200:
            span = (lon_hi - lon_lo)
            n = int(np.clip(span / spacing, 60, 4000))
            lons = np.linspace(lon_lo, lon_hi, n)
            for k in range(k0, k1 + 1):
                lat = k * lat_step
                if abs(lat) >= 90.0:
                    continue
                emit(lons, np.full(n, lat), _fmt_lat(lat, lat_step))
        # meridians (constant longitude)
        m0, m1 = math.ceil(lon_lo / lon_step), math.floor(lon_hi / lon_step)
        if m1 - m0 <= 400:
            n = int(np.clip((lat_hi - lat_lo) / spacing, 60, 4000))
            lats = np.linspace(lat_lo, lat_hi, n)
            for m in range(m0, m1 + 1):
                lon = (m * lon_step) % 360.0
                emit(np.full(n, m * lon_step), lats, _fmt_lon(lon, lon_step, gf))

        self.out.add(f'<path d="{"".join(d_parts)}" fill="none" stroke="{color}" stroke-width="{fmt(0.8 * self.k)}"/>')
        fs = 10 * self.k
        txt = []
        for x, y, text, g in labels:
            near_left, near_right = x < 40, x > self.W - 40
            near_top, near_bot = y < 22, y > self.H - 22
            anchor = "start" if near_left else "end" if near_right else "middle"
            ty = y + fs + 2 if near_top else y - 4 if near_bot else y - 3
            tx = x + 3 if near_left else x - 3 if near_right else x
            txt.append(f'<text x="{fmt(tx)}" y="{fmt(ty)}" text-anchor="{anchor}">{esc(text)}</text>')
            self.placer.reserve(tx - 20, ty - fs, 40, fs * 1.2)
        self.out.add(f'<g font-size="{fmt(fs)}" fill="{self._text("grid_text")}">{"".join(txt)}</g>')

    # ------------------------------------------------------------------ #
    def _boundaries(self):
        sc, proj, cat = self.sc, self.proj, self.cat
        x, y, vis = sc.project_j2000(cat.bound_vec, margin=300)
        new = cat.const["bound_new"]
        seg_ok = vis[:-1] & vis[1:] & ~new[1:]
        seg_ok &= (np.abs(x[1:] - x[:-1]) < 0.6 * self.W) & (np.abs(y[1:] - y[:-1]) < 0.6 * self.H)
        idx = np.where(seg_ok)[0]
        if not len(idx):
            return
        d, last = [], -2
        for i in idx:
            if i == last + 1:
                d.append(f"L{fmt(x[i + 1])} {fmt(y[i + 1])}")
            else:
                d.append(f"M{fmt(x[i])} {fmt(y[i])}L{fmt(x[i + 1])} {fmt(y[i + 1])}")
            last = i
        self.out.add(f'<path d="{"".join(d)}" fill="none" stroke="{self.th["const_bound"]}" '
                     f'stroke-width="{fmt(1.0 * self.k)}" stroke-dasharray="{fmt(6 * self.k)} {fmt(3 * self.k)}"/>')

    def _const_lines(self):
        sc, cat = self.sc, self.cat
        va, vb = cat.const_line_vecs[self.p.const_style]
        ca, cb = sc.to_chart(va), sc.to_chart(vb)
        x1, y1, v1 = self.proj.project(ca, margin=200)
        x2, y2, v2 = self.proj.project(cb, margin=200)
        ok = v1 & v2 & (np.abs(x2 - x1) < 0.6 * self.W)
        if sc.hides_below_horizon:
            ok &= (ca[:, 2] > -0.002) & (cb[:, 2] > -0.002)
        if ok.any():
            self.out.add(f'<path d="{segments_path(x1[ok], y1[ok], x2[ok], y2[ok])}" fill="none" '
                         f'stroke="{self.th["const_line"]}" stroke-width="{fmt(1.1 * self.k)}" '
                         f'stroke-opacity="0.85" stroke-linecap="round"/>')

    def _const_labels(self):
        sc, cat = self.sc, self.cat
        c = cat.const
        v = co.radec_to_vec(c["label_ra"], c["label_dec"])
        chart = sc.to_chart(v)
        x, y, vis = self.proj.project(chart, margin=-20)
        vis &= sc.visible_mask(chart)
        if self.p.fov > 100:
            return
        size = 12 * self.k
        txt = []
        for i in np.where(vis)[0]:
            label = str(c["label_name"][i]).upper() if self.p.fov < 70 else str(c["label_abbr"][i]).upper()
            if self.placer.place_centered(float(x[i]), float(y[i]), label, size):
                txt.append(f'<text x="{fmt(x[i])}" y="{fmt(y[i])}">{esc(label)}</text>')
        self.out.add(f'<g font-size="{fmt(size)}" fill="{self._text("const_label")}" text-anchor="middle" '
                     f'letter-spacing="1" opacity="0.9">{"".join(txt)}</g>')

    # ------------------------------------------------------------------ #
    def _dso(self):
        sc, cat, proj, th = self.sc, self.cat, self.proj, self.th
        d = cat.dso
        chart = sc.to_chart(cat.dso_vec)
        x, y, vis = proj.project(chart, margin=40)
        vis &= sc.visible_mask(chart)
        mag = cat.dso_mag
        ppd = proj.px_per_deg
        major_px = np.nan_to_num(d["majax"].astype(float), nan=0.8) / 60.0 * ppd
        always = (d["messier"] > 0) & (self.p.fov < 120) & (sc.twilight < 0.15)   # Messier: always, but not in a bright sky
        bright = always | (np.nan_to_num(mag, nan=99.0) <= sc.dso_limit)
        want = vis & (bright | (major_px >= 14)) & ~np.isin(d["type"], ["*", "**", "Nova"])
        idx = np.where(want)[0]
        idx = idx[np.argsort(np.nan_to_num(mag[idx], nan=50.0), kind="stable")][:1500]
        if not len(idx):
            return
        north = proj.north_angle(chart[idx])
        sense = -1.0 if self.p.flip else 1.0
        groups: dict[str, list[str]] = defaultdict(list)
        sw = fmt(1.1 * self.k)
        label_items = []
        for n, i in enumerate(idx):
            t = str(d["type"][i])
            cx, cy = float(x[i]), float(y[i])
            maj = max(major_px[i], 6.0 * self.k)
            mn_raw = d["minax"][i]
            mnr = max((mn_raw / d["majax"][i]) if (not np.isnan(mn_raw) and d["majax"][i] > 0) else 1.0, 0.25)
            mnr = min(mnr, 1.0)
            if t in GALAXY:
                pa = 0.0 if np.isnan(d["pa"][i]) else math.radians(float(d["pa"][i]))
                ang = north[n] + sense * pa
                deg = -math.degrees(ang)
                groups["galaxy"].append(
                    f'<ellipse cx="{fmt(cx)}" cy="{fmt(cy)}" rx="{fmt(maj / 2)}" ry="{fmt(max(maj * mnr / 2, 1.5))}" '
                    f'transform="rotate({fmt(deg)} {fmt(cx)} {fmt(cy)})"/>')
            elif t == "OCl" or t == "*Ass":
                groups["cluster"].append(f'<circle cx="{fmt(cx)}" cy="{fmt(cy)}" r="{fmt(maj / 2)}" '
                                         f'stroke-dasharray="{fmt(2.5 * self.k)} {fmt(2 * self.k)}"/>')
            elif t == "GCl":
                r = maj / 2
                groups["cluster"].append(f'<circle cx="{fmt(cx)}" cy="{fmt(cy)}" r="{fmt(r)}"/>'
                                         f'<path d="M{fmt(cx - r)} {fmt(cy)}H{fmt(cx + r)}M{fmt(cx)} {fmt(cy - r)}V{fmt(cy + r)}"/>')
            elif t == "Cl+N":
                groups["cluster"].append(f'<rect x="{fmt(cx - maj / 2)}" y="{fmt(cy - maj / 2)}" width="{fmt(maj)}" '
                                         f'height="{fmt(maj)}" stroke-dasharray="{fmt(2.5 * self.k)} {fmt(2 * self.k)}"/>')
            elif t == "PN":
                r = max(maj / 2, 3 * self.k)
                groups["pn"].append(f'<circle cx="{fmt(cx)}" cy="{fmt(cy)}" r="{fmt(r)}"/>'
                                    f'<path d="M{fmt(cx - r - 3 * self.k)} {fmt(cy)}H{fmt(cx - r)}M{fmt(cx + r)} {fmt(cy)}H{fmt(cx + r + 3 * self.k)}'
                                    f'M{fmt(cx)} {fmt(cy - r - 3 * self.k)}V{fmt(cy - r)}M{fmt(cx)} {fmt(cy + r)}V{fmt(cy + r + 3 * self.k)}"/>')
            elif t in NEBULA:
                groups["nebula"].append(f'<rect x="{fmt(cx - maj / 2)}" y="{fmt(cy - maj * mnr / 2)}" width="{fmt(maj)}" '
                                        f'height="{fmt(max(maj * mnr, 3))}" rx="1.5"/>')
            else:
                s = 3 * self.k
                groups["other"].append(f'<path d="M{fmt(cx - s)} {fmt(cy)}H{fmt(cx + s)}M{fmt(cx)} {fmt(cy - s)}V{fmt(cy + s)}"/>')
            label_items.append((int(i), cx, cy, maj))
        g = []
        for key, items in groups.items():
            g.append(f'<g stroke="{th["dso"][key]}" fill="{th["dso"][key] if key == "galaxy" else "none"}" '
                     f'fill-opacity="0.12">{"".join(items)}</g>')
        self.out.add(f'<g stroke-width="{sw}" fill="none">{"".join(g)}</g>')
        self.meta["dso_drawn"] = len(idx)

        if self.p.dso_labels:
            fs = 10.5 * self.k
            txt = []
            label_limit = sc.dso_limit - 2.8
            for i, cx, cy, maj in label_items:
                if not ((d["messier"][i] and self.p.fov < 120 and sc.twilight < 0.15)
                        or (not np.isnan(mag[i]) and mag[i] <= label_limit) or maj > 40):
                    continue
                text = cat.dso_label(i)
                pos = self.placer.place(cx + maj / 2 * 0.7, cy, text, fs, offset=3)
                if pos:
                    tx, ty, anchor = pos
                    txt.append(f'<text x="{fmt(tx)}" y="{fmt(ty)}" text-anchor="{anchor}">{esc(text)}</text>')
            self.out.add(f'<g font-size="{fmt(fs)}" fill="{th["dso_label"]}">{"".join(txt)}</g>')

    # ------------------------------------------------------------------ #
    def _stars(self):
        sc, cat, th = self.sc, self.cat, self.th
        lim = sc.star_limit
        n = min(cat.star_count_brighter(lim), self.p.max_stars * 3)
        if n <= 0:
            return
        chart = sc.to_chart(cat.stars_at_epoch(n, self.p.jd_ut))
        x, y, vis = self.proj.project(chart, margin=10)
        vis &= sc.visible_mask(chart)
        idx = np.where(vis)[0][: self.p.max_stars]
        if not len(idx):
            return
        mag = cat.star_mag[idx].astype(float)
        diam = (0.8 + 1.2 * np.maximum(lim - mag, 0.0) ** 0.85) * self.k
        diam = np.minimum(diam, 14 * self.k)
        qd = np.round(diam * 4) / 4
        mono = th["stars"]
        pal = bv_palette()
        cb = bv_bin(cat.star_bv_filled[idx]) if mono is None else np.zeros(len(idx), dtype=int)
        buckets: dict[tuple[float, int], list[str]] = defaultdict(list)
        halo: list[str] = []
        for j in range(len(idx)):
            xs, ys = fmt(x[idx[j]]), fmt(y[idx[j]])
            buckets[(float(qd[j]), int(cb[j]))].append(f"M{xs} {ys}h.01")
            if diam[j] > 7.5 * self.k and mono is None:
                halo.append(f'<circle cx="{xs}" cy="{ys}" r="{fmt(diam[j] * 1.1)}"/>')
        self.meta["stars_drawn"] = len(idx)
        if halo:
            self.out.add(f'<g fill="#9db4ff" fill-opacity="0.10">{"".join(halo)}</g>')
        paths = []
        for (d, c), segs in sorted(buckets.items()):
            col = mono or pal[c]
            paths.append(f'<path d="{"".join(segs)}" stroke="{col}" stroke-width="{fmt(d)}" stroke-linecap="round"/>')
        self.out.add(f'<g fill="none">{"".join(paths)}</g>')

        if self.p.star_labels:
            self._star_labels(idx, x, y, mag, lim)

    def _star_labels(self, idx, x, y, mag, lim):
        cat = self.cat
        label_lim = lim - 3.0
        fs = 11 * self.k
        txt = []
        order = np.argsort(mag)
        count = 0
        for o in order:
            if mag[o] > label_lim or count > 120:
                break
            i = int(idx[o])
            lab = cat.star_label(i)
            if not lab:
                continue
            bayer = lab["bayer"]
            if bayer and bayer[0].isascii() and self.p.fov >= 15:
                bayer = ""                               # Latin-letter Bayer names only when zoomed in
            text = lab["name"] or (bayer if bayer else (lab["flam"] if self.p.fov < 25 else ""))
            if not text:
                continue
            pos = self.placer.place(float(x[i]), float(y[i]), text, fs, offset=4 + 0.35 * (11 - min(10, mag[o] + 2)))
            if pos:
                tx, ty, anchor = pos
                txt.append(f'<text x="{fmt(tx)}" y="{fmt(ty)}" text-anchor="{anchor}">{esc(text)}</text>')
                count += 1
        self.out.add(f'<g font-size="{fmt(fs)}" fill="{self.th["star_label"]}">{"".join(txt)}</g>')

    # ------------------------------------------------------------------ #
    def _bodies(self):
        sc, th, proj = self.sc, self.th, self.proj
        ppd = proj.px_per_deg
        els, labels = [], []
        order = ["sun", "moon", "mercury", "venus", "mars", "jupiter", "saturn", "uranus", "neptune", "pluto"]
        for key in order:
            b = sc.bodies[key]
            chart = sc.to_chart(b.vec[None, :])
            if sc.hides_below_horizon and chart[0, 2] < -0.002:
                continue
            x, y, vis = proj.project(chart, margin=20)
            if not vis[0]:
                continue
            cx, cy = float(x[0]), float(y[0])
            true_r = b.diam_arcsec / 7200.0 * ppd
            if key == "sun":
                r = max(true_r, 7 * self.k)
                els.append(f'<circle cx="{fmt(cx)}" cy="{fmt(cy)}" r="{fmt(r * 1.9)}" fill="{th["sun"]}" fill-opacity="0.18"/>'
                           f'<circle cx="{fmt(cx)}" cy="{fmt(cy)}" r="{fmt(r)}" fill="{th["sun"]}"/>')
            elif key == "moon":
                r = max(true_r, 7.5 * self.k)
                els.append(self._moon(b, chart, cx, cy, r))
            else:
                r = max(true_r, (2.0 + 0.55 * float(np.clip(1.6 - b.mag, 0, 6))) * self.k)
                els.append(f'<circle cx="{fmt(cx)}" cy="{fmt(cy)}" r="{fmt(r)}" fill="{th["planet"]}"/>')
                if key == "saturn":
                    els.append(f'<ellipse cx="{fmt(cx)}" cy="{fmt(cy)}" rx="{fmt(r * 2.1)}" ry="{fmt(r * 0.7)}" fill="none" '
                               f'stroke="{th["planet"]}" stroke-width="{fmt(0.9 * self.k)}" transform="rotate(-15 {fmt(cx)} {fmt(cy)})"/>')
            self.placer.reserve(cx - r, cy - r, 2 * r, 2 * r)
            labels.append((key, cx, cy, r))
        self.out.add("".join(els))
        fs = 12 * self.k
        txt = []
        for key, cx, cy, r in labels:
            name = sc.bodies[key].name
            pos = self.placer.place(cx + r, cy, name, fs, offset=5)
            if pos:
                tx, ty, anchor = pos
                txt.append(f'<text x="{fmt(tx)}" y="{fmt(ty)}" text-anchor="{anchor}">{esc(name)}</text>')
        self.out.add(f'<g font-size="{fmt(fs)}" font-weight="bold" fill="{th["planet_label"]}">{"".join(txt)}</g>')

    def _moon(self, b, chart, cx, cy, r) -> str:
        th = self.th
        north = float(self.proj.north_angle(chart)[0])
        sense = -1.0 if self.p.flip else 1.0
        theta = north + sense * math.radians(b.bright_limb_pa or 0.0)   # screen angle of the Sun's direction
        i = math.radians(b.phase_angle)
        xt = -r * math.cos(i)                       # terminator x in the sun-facing frame
        rx = abs(xt)
        sweep = 1 if xt < 0 else 0
        d = (f"M0 {fmt(-r)}A{fmt(r)} {fmt(r)} 0 0 1 0 {fmt(r)}"
             f"A{fmt(rx)} {fmt(r)} 0 0 {sweep} 0 {fmt(-r)}Z")
        return (f'<g transform="translate({fmt(cx)} {fmt(cy)}) rotate({fmt(-math.degrees(theta))})">'
                f'<circle r="{fmt(r)}" fill="{th["moon_dark"]}" stroke="{th["moon_lit"]}" stroke-opacity="0.35" stroke-width="0.8"/>'
                f'<path d="{d}" fill="{th["moon_lit"]}"/></g>')

    # ------------------------------------------------------------------ #
    def _ground(self):
        sc, proj, th = self.sc, self.proj, self.th
        step = float(np.clip(self.p.fov / 90.0, 0.1, 2.0))
        az = np.arange(0.0, 360.0 + step, step)
        rows = np.array([0, -4, -9, -16, -25, -36, -50, -65, -90], dtype=float)
        A, R = np.meshgrid(az, rows, indexing="ij")
        vec = co.radec_to_vec(-A.ravel(), R.ravel())            # hz frame: lon = -az
        chart = sc.st.j2000_to_frame(sc.st.frame_to_j2000(vec, "hz"), sc.frame)
        x, y, vis = proj.project(chart, margin=2000)
        x, y = x.reshape(A.shape), y.reshape(A.shape)
        ground = lerp_hex(th["ground"], "#3a3b30", self.sc.twilight * 0.8)      # warmer by day
        quads = []
        for i in range(len(az) - 1):
            for j in range(len(rows) - 1):
                pts = (x[i, j], y[i, j], x[i + 1, j], y[i + 1, j], x[i + 1, j + 1], y[i + 1, j + 1], x[i, j + 1], y[i, j + 1])
                if any(np.isnan(pts)):
                    continue
                xs, ys = pts[0::2], pts[1::2]
                if max(xs) < 0 or min(xs) > self.W or max(ys) < 0 or min(ys) > self.H:
                    continue
                quads.append(f"M{fmt(pts[0])} {fmt(pts[1])}L{fmt(pts[2])} {fmt(pts[3])}L{fmt(pts[4])} {fmt(pts[5])}L{fmt(pts[6])} {fmt(pts[7])}Z")
        if quads:
            self.out.add(f'<path d="{"".join(quads)}" fill="{ground}" stroke="{ground}" stroke-width="0.7"/>')
        hv = co.radec_to_vec(-az, np.zeros_like(az))
        hchart = sc.st.j2000_to_frame(sc.st.frame_to_j2000(hv, "hz"), sc.frame)
        hx, hy, _ = proj.project(hchart, margin=300)
        self.out.add(f'<path d="{polyline_path(hx, hy, break_px=0.7 * max(self.W, self.H))}" fill="none" '
                     f'stroke="{th["horizon"]}" stroke-width="{fmt(1.6 * self.k)}"/>')

    def _cardinals(self):
        sc, proj, th = self.sc, self.proj, self.th
        names = {0: "N", 45: "NE", 90: "E", 135: "SE", 180: "S", 225: "SW", 270: "W", 315: "NW"}
        fs = 15 * self.k
        txt = []
        for az, nm in names.items():
            if len(nm) == 2 and self.p.fov > 120:
                continue
            vec = co.radec_to_vec(-az, 0.0)
            chart = sc.st.j2000_to_frame(sc.st.frame_to_j2000(vec, "hz"), sc.frame)
            x, y, vis = proj.project(chart, margin=-10)
            if vis[0]:
                txt.append(f'<text x="{fmt(x[0])}" y="{fmt(y[0] - 7 * self.k)}">{nm}</text>')
        self.out.add(f'<g font-size="{fmt(fs)}" font-weight="bold" fill="{th["cardinal"]}" text-anchor="middle">{"".join(txt)}</g>')

    # ------------------------------------------------------------------ #
    def _info(self):
        sc, p, th = self.sc, self.p, self.th
        dt = tu.jd_to_datetime(p.jd_ut)
        names = {"eq": ("RA", "Dec"), "hz": ("Az", "Alt"), "gal": ("l", "b"), "ecl": ("λ", "β")}[p.frame]
        if p.frame == "eq":
            c1 = co.format_ra(p.center_lon)
            c2 = co.format_dec(p.center_lat)
        else:
            c1, c2 = f"{p.center_lon:.2f}°", f"{p.center_lat:+.2f}°"
        lines = [
            f"{dt:%Y-%m-%d %H:%M:%S} UTC   JD {p.jd_ut:.4f}",
            f"Lat {p.lat:+.3f}°  Lon {p.lon:+.3f}°" + (f"   Sun alt {sc.sun_altitude:+.1f}°" if p.frame == "hz" else ""),
            f"{names[0]} {c1}  {names[1]} {c2}   FOV {p.fov:.4g}°   mag ≤ {sc.star_limit:.1f}   {PROJECTIONS[p.projection][0].split(' ')[0]}",
        ]
        fs = 11 * self.k
        txt = "".join(f'<text x="{fmt(10 * self.k)}" y="{fmt(16 * self.k + i * fs * 1.3)}">{esc(t)}</text>' for i, t in enumerate(lines))
        self.out.add(f'<g font-size="{fmt(fs)}" fill="{self._text("info")}" fill-opacity="0.95">{txt}</g>')
        self.out.add(f'<text x="{fmt(self.W - 8)}" y="{fmt(self.H - 8)}" text-anchor="end" font-size="{fmt(9 * self.k)}" '
                     f'fill="{self._text("info")}" fill-opacity="0.7">skychart-flask · Hipparcos · OpenNGC · Cartes du Ciel data</text>')


def _fmt_lat(v: float, step: float) -> str:
    return f"{v:+g}°" if step >= 0.01 else f"{v:+.3f}°"


def _fmt_lon(v: float, step: float, frame: str) -> str:
    if frame == "eq":
        h = v / 15.0
        hh, rem = int(h + 1e-9), (h - int(h + 1e-9)) * 60.0
        if step >= 15:
            return f"{hh}h"
        mm = int(round(rem, 6) + 1e-9)
        if step >= 0.25:
            return f"{hh}h{mm:02d}m"
        ss = (rem - mm) * 60.0
        return f"{hh}h{mm:02d}m{int(round(ss)):02d}s"
    return f"{v:g}°"
