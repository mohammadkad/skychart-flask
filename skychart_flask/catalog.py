"""Catalog access: stars, deep-sky objects, constellations, Milky Way, name search.

The data files are produced by ``build_data.py`` from the Cartes du Ciel
distribution.  Everything is loaded once, lazily, and shared between requests
(numpy arrays are read-only after loading, so this is thread-safe).
"""
from __future__ import annotations

import math
import re
import threading
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

from .astro import coords as co
from .astro import solarsys as ss

DATA_DIR = Path(__file__).resolve().parent / "data"

DSO_TYPES = {
    "G": "Galaxy", "GPair": "Galaxy pair", "GTrpl": "Galaxy triplet", "GGroup": "Galaxy group",
    "OCl": "Open cluster", "GCl": "Globular cluster", "Cl+N": "Cluster with nebulosity",
    "PN": "Planetary nebula", "Neb": "Nebula", "HII": "HII region", "RfN": "Reflection nebula",
    "EmN": "Emission nebula", "SNR": "Supernova remnant", "*Ass": "Stellar association",
    "*": "Star", "**": "Double star", "Nova": "Nova", "DrkN": "Dark nebula", "Other": "Other",
}

# approximate B-V for spectral classes (when the catalog has no colour index)
_SP_BV = {"O": -0.30, "B": -0.15, "A": 0.05, "F": 0.40, "G": 0.65, "K": 1.05, "M": 1.60}


@dataclass
class SearchHit:
    kind: str            # star | dso | planet | constellation
    label: str
    ra: float            # deg, J2000
    dec: float
    detail: str = ""
    index: int = -1
    fov: float | None = None   # suggested field of view

    def as_dict(self) -> dict:
        return {"kind": self.kind, "label": self.label, "ra": self.ra, "dec": self.dec,
                "detail": self.detail, "index": self.index, "fov": self.fov}


class Catalog:
    """Process-wide singleton holding all sky data."""

    _instance: "Catalog | None" = None
    _lock = threading.Lock()

    @classmethod
    def get(cls) -> "Catalog":
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def __init__(self, data_dir: Path | None = None):
        d = Path(data_dir) if data_dir else DATA_DIR
        for name in ("stars", "dso", "constellations", "milkyway"):
            if not (d / f"{name}.npz").exists():
                raise FileNotFoundError(
                    f"{d / (name + '.npz')} missing - run: python3 -I build_data.py /path/to/skychart")
        s = np.load(d / "stars.npz")
        self.star_ra = s["ra"]
        self.star_dec = s["dec"]
        self.star_mag = s["mag"]
        self.star_bv = s["bv"]
        self.star_pmra = s["pmra"]
        self.star_pmde = s["pmde"]
        self.star_plx = s["plx"]
        self.star_hip, self.star_hr, self.star_hd = s["hip"], s["hr"], s["hd"]
        self.star_sp = s["sp"]
        self.star_epoch = float(s["epoch"])
        self.label_idx = s["label_idx"]
        self.label_name, self.label_bayer = s["label_name"], s["label_bayer"]
        self.label_flam, self.label_const = s["label_flam"], s["label_const"]
        self._label_row = {int(i): r for r, i in enumerate(self.label_idx)}

        o = np.load(d / "dso.npz")
        self.dso = {k: o[k] for k in o.files}
        c = np.load(d / "constellations.npz")
        self.const = {k: c[k] for k in c.files}
        m = np.load(d / "milkyway.npz")
        self.mw_ra, self.mw_dec, self.mw_val = m["ra"], m["dec"], m["val"]
        self.mw_radius = float(m["radius"])

    # ------------------------------------------------------------------ #
    # derived arrays (computed on first use)
    @cached_property
    def star_vec(self) -> np.ndarray:
        """Unit vectors at the catalog epoch (2016.0), J2000 equinox."""
        return co.radec_to_vec(self.star_ra, self.star_dec)

    @cached_property
    def star_bv_filled(self) -> np.ndarray:
        bv = self.star_bv.astype(float).copy()
        miss = np.isnan(bv)
        if miss.any():
            letters = np.char.upper(np.char.strip(self.star_sp.astype("U1")))
            fill = np.array([_SP_BV.get(x, 0.6) for x in letters])
            bv[miss] = fill[miss]
        return bv

    @cached_property
    def dso_vec(self) -> np.ndarray:
        return co.radec_to_vec(self.dso["ra"], self.dso["dec"])

    @cached_property
    def dso_mag(self) -> np.ndarray:
        """V magnitude, else B magnitude, else NaN."""
        v, b = self.dso["vmag"].astype(float), self.dso["bmag"].astype(float)
        return np.where(np.isnan(v), b, v)

    @cached_property
    def const_line_vecs(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        out = {}
        for k, arr in self.const.items():
            if k.startswith("lines_"):
                out[k[6:]] = (co.radec_to_vec(arr[:, 0], arr[:, 1]), co.radec_to_vec(arr[:, 2], arr[:, 3]))
        return out

    @cached_property
    def bound_vec(self) -> np.ndarray:
        return co.radec_to_vec(self.const["bound_ra"], self.const["bound_dec"])

    @cached_property
    def mw_vec(self) -> np.ndarray:
        return co.radec_to_vec(self.mw_ra, self.mw_dec)

    # ------------------------------------------------------------------ #
    def star_count_brighter(self, mag: float) -> int:
        """Stars are stored brightest-first, so a magnitude cut is a slice."""
        return int(np.searchsorted(self.star_mag, mag, side="right"))

    def stars_at_epoch(self, n: int, jd_ut: float) -> np.ndarray:
        """Unit vectors of the first ``n`` stars with proper motion applied to ``jd_ut``."""
        years = 2000.0 + (jd_ut - 2451545.0) / 365.25 - self.star_epoch
        if abs(years) < 0.05:
            return self.star_vec[:n]
        dec = np.radians(self.star_dec[:n])
        dra = np.where(np.cos(dec) > 1e-6, self.star_pmra[:n] / np.cos(dec), 0.0) * years / 3600.0
        ddec = self.star_pmde[:n] * years / 3600.0
        return co.radec_to_vec(self.star_ra[:n] + dra, np.clip(self.star_dec[:n] + ddec, -90, 90))

    def star_label(self, i: int) -> dict | None:
        r = self._label_row.get(int(i))
        if r is None:
            return None
        return {"name": str(self.label_name[r]), "bayer": str(self.label_bayer[r]),
                "flam": str(self.label_flam[r]), "const": str(self.label_const[r])}

    def star_display_name(self, i: int) -> str:
        lab = self.star_label(i)
        if lab:
            if lab["name"]:
                return lab["name"]
            if lab["bayer"]:
                return f"{lab['bayer']} {lab['const']}"
            if lab["flam"]:
                return f"{lab['flam']} {lab['const']}"
        if self.star_hip[i]:
            return f"HIP {self.star_hip[i]}"
        return f"Star {i}"

    def star_info(self, i: int, jd_ut: float) -> dict:
        i = int(i)
        v = self.stars_at_epoch(i + 1, jd_ut)[i]
        ra, dec = (float(x) for x in co.vec_to_radec(v))
        info = {
            "kind": "star", "name": self.star_display_name(i), "index": i,
            "mag": round(float(self.star_mag[i]), 2),
            "spectral_type": str(self.star_sp[i]) or None,
            "ra": ra, "dec": dec, "ra_hms": co.format_ra(ra), "dec_dms": co.format_dec(dec),
            "hip": int(self.star_hip[i]) or None, "hr": int(self.star_hr[i]) or None,
            "hd": int(self.star_hd[i]) or None,
        }
        plx = float(self.star_plx[i])
        if plx > 0.001:
            info["distance_ly"] = round(3.26156 / plx, 1)
        lab = self.star_label(i)
        if lab:
            info["constellation"] = lab["const"] or None
            info["bayer"] = lab["bayer"] or None
        return info

    def dso_label(self, i: int) -> str:
        d = self.dso
        return f"M{int(d['messier'][i])}" if d["messier"][i] else str(d["name"][i])

    def dso_info(self, i: int) -> dict:
        i = int(i)
        d = self.dso
        m = self.dso_mag[i]
        out = {
            "kind": "dso", "index": i, "name": str(d["name"][i]),
            "messier": f"M {int(d['messier'][i])}" if d["messier"][i] else None,
            "common_name": str(d["common"][i]) or None,
            "type": str(d["type"][i]), "type_name": DSO_TYPES.get(str(d["type"][i]), str(d["type"][i])),
            "constellation": str(d["const"][i]) or None,
            "ra": float(d["ra"][i]), "dec": float(d["dec"][i]),
            "ra_hms": co.format_ra(float(d["ra"][i])), "dec_dms": co.format_dec(float(d["dec"][i])),
            "mag": None if np.isnan(m) else round(float(m), 2),
            "size_arcmin": None if np.isnan(d["majax"][i]) else [float(d["majax"][i]),
                                                              None if np.isnan(d["minax"][i]) else float(d["minax"][i])],
            "identifiers": str(d["ids"][i]) or None,
        }
        return out

    # ------------------------------------------------------------------ #
    # name search
    @cached_property
    def _search_index(self) -> list[tuple[str, SearchHit]]:
        items: list[tuple[str, SearchHit]] = []

        def add(key: str, hit: SearchHit):
            items.append((key.casefold(), hit))

        for r, i in enumerate(self.label_idx):
            i = int(i)
            ra, dec = float(self.star_ra[i]), float(self.star_dec[i])
            nm, bay, fl, con = (str(x[r]) for x in (self.label_name, self.label_bayer, self.label_flam, self.label_const))
            disp = nm or (f"{bay} {con}" if bay else f"{fl} {con}")
            detail = f"star, mag {self.star_mag[i]:.1f}" + (f", {bay} {con}" if nm and bay else "")
            hit = SearchHit("star", disp, ra, dec, detail, i, 8.0)
            if nm:
                add(nm, hit)
            if bay:
                add(f"{bay} {con}", hit)
                add(f"{_greek_name(bay)} {con}", hit)
            if fl:
                add(f"{fl} {con}", hit)
        for i in np.where(self.star_hip > 0)[0][:60000]:
            if self.star_mag[i] > 8.0:
                break
            hit = SearchHit("star", self.star_display_name(int(i)), float(self.star_ra[i]), float(self.star_dec[i]),
                            f"star, mag {self.star_mag[i]:.1f}", int(i), 8.0)
            add(f"hip {self.star_hip[i]}", hit)
            if self.star_hr[i]:
                add(f"hr {self.star_hr[i]}", hit)

        d = self.dso
        for i in range(len(d["name"])):
            size = d["majax"][i]
            fov = float(np.clip((size / 60.0) * 4 if not np.isnan(size) else 2.0, 0.5, 30.0))
            tname = DSO_TYPES.get(str(d["type"][i]), str(d["type"][i]))
            hit = SearchHit("dso", self.dso_label(i), float(d["ra"][i]), float(d["dec"][i]),
                            f"{tname} in {d['const'][i]}" + (f" ({d['common'][i]})" if d["common"][i] else ""), i, fov)
            add(str(d["name"][i]), hit)
            if d["messier"][i]:
                add(f"m{int(d['messier'][i])}", hit)
                add(f"m {int(d['messier'][i])}", hit)
            for common in str(d["common"][i]).split(","):
                if common.strip():
                    add(common.strip(), hit)

        cl = self.const
        for ra, dec, ab, nm in zip(cl["label_ra"], cl["label_dec"], cl["label_abbr"], cl["label_name"]):
            hit = SearchHit("constellation", str(nm), float(ra), float(dec), f"constellation ({ab})", -1, 40.0)
            add(str(nm), hit)
            add(str(ab), hit)
        return items

    def search(self, query: str, limit: int = 12) -> list[SearchHit]:
        q = re.sub(r"\s+", " ", query.strip().casefold())
        if len(q) < 1:
            return []
        qn = re.sub(r"^(ngc|ic|m|hip|hr)\s*0*(\d+)$", r"\1 \2", q)       # 'ngc224', 'M031' -> 'ngc 224'
        ranked: list[tuple[int, int, SearchHit]] = []
        seen: set[tuple[str, int, str]] = set()
        for key, hit in self._search_index:
            if key == q or key == qn:
                score = 0
            elif key.startswith(q) or key.startswith(qn):
                score = 1
            elif len(q) >= 3 and (q in key):
                score = 2
            else:
                continue
            ident = (hit.kind, hit.index, hit.label)
            if ident in seen:
                continue
            seen.add(ident)
            ranked.append((score, len(key), hit))
        ranked.sort(key=lambda t: (t[0], t[1]))
        return [h for _, _, h in ranked[:limit]]


_GREEK_FULL = {"α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "ε": "epsilon", "ζ": "zeta", "η": "eta",
               "θ": "theta", "ι": "iota", "κ": "kappa", "λ": "lambda", "μ": "mu", "ν": "nu", "ξ": "xi",
               "ο": "omicron", "π": "pi", "ρ": "rho", "σ": "sigma", "τ": "tau", "υ": "upsilon", "φ": "phi",
               "χ": "chi", "ψ": "psi", "ω": "omega"}


def _greek_name(bayer: str) -> str:
    """'α¹' -> 'alpha1' (so 'alpha cen' finds Rigil Kentaurus)."""
    sup = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")
    if not bayer:
        return ""
    return _GREEK_FULL.get(bayer[0], bayer[0]) + bayer[1:].translate(sup)


def planet_hits(query: str, jd_ut: float, lat: float, lon: float) -> list[SearchHit]:
    q = query.strip().casefold()
    if not q:
        return []
    hits = []
    for key, name in ss.NAMES.items():
        if name.casefold().startswith(q):
            b = ss.compute_bodies(jd_ut, lat, lon, keys=(key,))[key]
            hits.append(SearchHit("planet", name, b.ra, b.dec, "solar system", -1, 10.0))
    return hits
