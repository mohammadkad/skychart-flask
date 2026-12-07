"""Small SVG helpers: path building, label placement, escaping."""
from __future__ import annotations

from xml.sax.saxutils import escape

import numpy as np


def esc(text: str) -> str:
    return escape(str(text), {'"': "&quot;"})


def fmt(v: float) -> str:
    """Compact number: one decimal, no trailing '.0'."""
    s = f"{v:.1f}"
    return s[:-2] if s.endswith(".0") else s


def segments_path(x1, y1, x2, y2) -> str:
    """Disjoint line segments as a single path ``d`` string."""
    return "".join(f"M{fmt(a)} {fmt(b)}L{fmt(c)} {fmt(d)}" for a, b, c, d in zip(x1, y1, x2, y2))


def polyline_path(x, y, break_px: float | None = None, closed: bool = False) -> str:
    """Polyline(s) from arrays that may contain NaN (=> pen up).

    ``break_px``: also lift the pen when two consecutive points are further apart
    than this (wrap-around of cylindrical projections, far-side jumps, ...).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    parts: list[str] = []
    pen_down = False
    px = py = None
    first = None
    for i in range(len(x)):
        if not ok[i]:
            pen_down = False
            continue
        if pen_down and break_px is not None and (abs(x[i] - px) > break_px or abs(y[i] - py) > break_px):
            pen_down = False
        parts.append(("L" if pen_down else "M") + fmt(x[i]) + " " + fmt(y[i]))
        if not pen_down:
            first = (x[i], y[i])
        pen_down = True
        px, py = x[i], y[i]
    if closed and first is not None and pen_down:
        parts.append("Z")
    return "".join(parts)


class LabelPlacer:
    """Greedy collision-free label placement (text rectangles never overlap)."""

    def __init__(self, width: int, height: int, char_w: float = 0.58):
        self.w, self.h, self.char_w = width, height, char_w
        self.boxes: list[tuple[float, float, float, float]] = []

    def reserve(self, x: float, y: float, w: float, h: float):
        self.boxes.append((x, y, x + w, y + h))

    def _free(self, x0, y0, x1, y1) -> bool:
        if x0 < 2 or y0 < 2 or x1 > self.w - 2 or y1 > self.h - 2:
            return False
        for bx0, by0, bx1, by1 in self.boxes:
            if x0 < bx1 and x1 > bx0 and y0 < by1 and y1 > by0:
                return False
        return True

    def place_centered(self, x: float, y: float, text: str, size: float) -> bool:
        """Reserve a box centred on (x, y); False if it collides or leaves the chart."""
        tw, th = len(text) * size * self.char_w, size * 1.15
        x0, y0 = x - tw / 2, y - size * 0.85
        if self._free(x0, y0, x0 + tw, y0 + th):
            self.boxes.append((x0, y0, x0 + tw, y0 + th))
            return True
        return False

    def place(self, x: float, y: float, text: str, size: float, offset: float = 4.0):
        """Try right, left, above, below.  Returns ``(tx, ty, anchor)`` or ``None``."""
        tw = len(text) * size * self.char_w
        th = size * 1.15
        for tx, ty, anchor, bx in (
            (x + offset, y - offset * 0.2, "start", x + offset),
            (x - offset, y - offset * 0.2, "end", x - offset - tw),
            (x, y - offset - 1, "middle", x - tw / 2),
            (x, y + offset + size, "middle", x - tw / 2),
        ):
            by = ty - size * 0.85
            if self._free(bx, by, bx + tw, by + th):
                self.boxes.append((bx, by, bx + tw, by + th))
                return tx, ty, anchor
        return None
