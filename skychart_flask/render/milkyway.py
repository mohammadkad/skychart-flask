"""Milky Way glow: the CdC dot file is splatted into a small RGBA raster.

The 88k dots (CdC ``milkyway.dat``, each with an intensity value) are accumulated
into a coarse pixel grid as a *surface density* (value per square degree) and
blurred, so the brightness does not change with the zoom level.
"""
from __future__ import annotations

import base64
import math
import struct
import zlib

import numpy as np

CELL = 4          # raster cell size in screen pixels


def encode_png(rgba: np.ndarray) -> bytes:
    """Minimal PNG writer (RGBA, 8 bit) - avoids a Pillow dependency."""
    h, w, _ = rgba.shape
    raw = b"".join(b"\x00" + rgba[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def _box_blur(a: np.ndarray, r: int, axis: int) -> np.ndarray:
    if r < 1:
        return a
    a = np.moveaxis(a, axis, 0)
    n = a.shape[0]
    pad = np.concatenate([np.zeros((r + 1,) + a.shape[1:]), a, np.zeros((r,) + a.shape[1:])])
    c = np.cumsum(pad, axis=0)
    out = (c[2 * r + 1: 2 * r + 1 + n] - c[:n]) / (2 * r + 1)
    return np.moveaxis(out, 0, axis)


def _gauss_blur(a: np.ndarray, sigma: float) -> np.ndarray:
    """Three box passes approximate a Gaussian of the given sigma (in cells)."""
    if sigma < 0.4:
        return a
    r = max(1, int(round(math.sqrt(12 * sigma * sigma / 3 + 1) / 2 - 0.5)))
    for _ in range(3):
        a = _box_blur(_box_blur(a, r, 0), r, 1)
    return a


def reference_density(catalog) -> float:
    """Peak smoothed density (value per deg^2) over the whole sky, computed once."""
    cached = getattr(catalog, "_mw_ref", None)
    if cached:
        return cached
    from ..astro.coords import _EQ_TO_GAL
    v = catalog.mw_vec @ _EQ_TO_GAL.T
    lon = np.degrees(np.arctan2(v[:, 1], v[:, 0])) % 360.0
    lat = np.degrees(np.arcsin(np.clip(v[:, 2], -1, 1)))
    # 0.5 deg bins, smoothed with sigma ~0.25 deg = the smoothing used when rendering
    hist, _, _ = np.histogram2d(lon, lat, bins=[720, 360], range=[[0, 360], [-90, 90]],
                                weights=catalog.mw_val.astype(float))
    coslat = np.cos(np.radians(np.linspace(-89.75, 89.75, 360)))[None, :]
    dens = hist / (0.25 * np.maximum(coslat, 0.05))               # value per deg^2
    dens = _gauss_blur(dens, 0.5)
    ref = float(np.percentile(dens, 99.7))
    catalog._mw_ref = ref
    return ref


def milky_way_image(catalog, proj, frame_vecs: np.ndarray, rgb, alpha_max: float) -> tuple[str, int, int] | None:
    """Return ``(data_uri, width_px, height_px)`` of the glow covering the whole viewport."""
    sigma_deg = 0.55 * catalog.mw_radius * 2.0
    sigma_cells = max(0.7, sigma_deg * proj.px_per_deg / CELL)
    pad = int(3 * sigma_cells * CELL) + CELL
    x, y, vis = proj.project(frame_vecs, margin=pad)
    gw, gh = math.ceil(proj.width / CELL), math.ceil(proj.height / CELL)
    if not vis.any():
        return None
    # work on a grid that includes the padding so edge dots still contribute
    pc = int(math.ceil(pad / CELL))
    W, H = gw + 2 * pc, gh + 2 * pc
    ix = ((x[vis] / CELL).astype(int) + pc).clip(0, W - 1)
    iy = ((y[vis] / CELL).astype(int) + pc).clip(0, H - 1)
    acc = np.bincount(iy * W + ix, weights=catalog.mw_val[vis].astype(float), minlength=W * H).reshape(H, W)

    cell_area_deg2 = (CELL / proj.px_per_deg) ** 2
    density = _gauss_blur(acc, sigma_cells) / cell_area_deg2
    density = density[pc:pc + gh, pc:pc + gw]

    ref = reference_density(catalog)
    a = np.clip(density / (0.85 * ref), 0.0, 1.0) ** 0.9 * alpha_max
    if a.max() < 0.01:
        return None
    rgba = np.empty((gh, gw, 4), dtype=np.uint8)
    rgba[..., 0], rgba[..., 1], rgba[..., 2] = rgb
    rgba[..., 3] = (a * 255).astype(np.uint8)
    png = encode_png(rgba)
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii"), gw * CELL, gh * CELL
