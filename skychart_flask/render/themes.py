"""Colour themes (the equivalent of CdC's colour configuration files)."""
from __future__ import annotations

import numpy as np

# B-V colour index -> sRGB anchors (blackbody-ish, as used by most planetarium software)
_BV_ANCHORS = [
    (-0.40, (155, 176, 255)), (-0.10, (170, 191, 255)), (0.15, (202, 216, 255)),
    (0.40, (235, 238, 255)), (0.58, (255, 244, 234)), (0.80, (255, 229, 207)),
    (1.15, (255, 210, 161)), (1.60, (255, 190, 127)), (2.00, (255, 160, 100)),
]
BV_BINS = 12


def bv_palette() -> list[str]:
    """12 hex colours spanning B-V -0.4 .. 2.0."""
    xs = [a for a, _ in _BV_ANCHORS]
    cols = np.array([c for _, c in _BV_ANCHORS], dtype=float)
    out = []
    for k in range(BV_BINS):
        bv = -0.4 + (k + 0.5) * 2.4 / BV_BINS
        rgb = [np.interp(bv, xs, cols[:, i]) for i in range(3)]
        out.append("#%02x%02x%02x" % tuple(int(round(v)) for v in rgb))
    return out


def bv_bin(bv):
    return np.clip(((np.asarray(bv) + 0.4) / 2.4 * BV_BINS).astype(int), 0, BV_BINS - 1)


THEMES: dict[str, dict] = {
    "night": {
        "label": "Night",
        "bg": "#02040b", "sky_day": "#5d8fd4", "stars": None,          # None -> spectral colours
        "grid": {"eq": "#1b3c68", "hz": "#6a5120", "gal": "#5b2f66", "ecl": "#2d6b52"},
        "grid_text": "#4f7fb8",
        "const_line": "#2f66ad", "const_bound": "#5c5a2b", "const_label": "#5e86bb",
        "star_label": "#a7c3ec", "dso_label": "#d3ad78",
        "dso": {"galaxy": "#d98f52", "cluster": "#e8d46c", "nebula": "#62c27d", "pn": "#52d6d6", "other": "#8fa6bf"},
        "sun": "#ffd84a", "moon_lit": "#f1efe6", "moon_dark": "#2a2d36", "planet": "#ffe7a3",
        "planet_label": "#ffe7a3", "ground": "#0b0d10", "horizon": "#86642c", "cardinal": "#f0b94f",
        "info": "#7c9cc7", "mw_rgb": (150, 172, 218), "mw_alpha": 0.62,
    },
    "red": {
        "label": "Night vision (red)",
        "bg": "#000000", "sky_day": "#2a0000", "stars": "#ff5a4a",
        "grid": {"eq": "#4a0d0d", "hz": "#5a1a05", "gal": "#4a0d2a", "ecl": "#4a2a0d"},
        "grid_text": "#a03a30",
        "const_line": "#8a2018", "const_bound": "#5a1a14", "const_label": "#a03a30",
        "star_label": "#e0685a", "dso_label": "#c8553f",
        "dso": {"galaxy": "#c8553f", "cluster": "#d6703c", "nebula": "#b03a3a", "pn": "#c8553f", "other": "#9a3a30"},
        "sun": "#ff7a3a", "moon_lit": "#ff9a80", "moon_dark": "#2a0808", "planet": "#ff8a70",
        "planet_label": "#ff8a70", "ground": "#120000", "horizon": "#6a1a10", "cardinal": "#ff6a50",
        "info": "#a03a30", "mw_rgb": (150, 40, 30), "mw_alpha": 0.5,
    },
    "day": {
        "label": "Day (print)",
        "bg": "#ffffff", "sky_day": "#bcd7f4", "stars": "#10141c",
        "grid": {"eq": "#9fb8da", "hz": "#d1b27a", "gal": "#c9a1d1", "ecl": "#9fd1b8"},
        "grid_text": "#5f7fa8",
        "const_line": "#5b87c9", "const_bound": "#b9b27a", "const_label": "#4a6fa8",
        "star_label": "#1c2a44", "dso_label": "#8a5a1c",
        "dso": {"galaxy": "#b8651c", "cluster": "#9a8a10", "nebula": "#1c8a45", "pn": "#16808a", "other": "#5f7285"},
        "sun": "#f2b800", "moon_lit": "#fffdf2", "moon_dark": "#9aa3b2", "planet": "#a05a00",
        "planet_label": "#7a4400", "ground": "#d9c7a6", "horizon": "#8a6a2c", "cardinal": "#7a4400",
        "info": "#4a5f80", "mw_rgb": (110, 128, 170), "mw_alpha": 0.42,
    },
}
DEFAULT_THEME = "night"


def get_theme(name: str) -> dict:
    return THEMES.get(name, THEMES[DEFAULT_THEME])


def lerp_hex(c1: str, c2: str, t: float) -> str:
    t = max(0.0, min(1.0, t))
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#%02x%02x%02x" % tuple(int(round(x + (y - x) * t)) for x, y in zip(a, b))
