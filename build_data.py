#!/usr/bin/env python3
"""Convert Cartes du Ciel (pchev/skychart) data files into the compact assets
used by skychart_flask.

Usage:
    python3 -I build_data.py /path/to/skychart            # writes skychart_flask/data/*.npz

Inputs read from the skychart checkout (all under ``tools/``):
    cat/xhip/star*.dat            Hipparcos (extended) binary catalog, 118k stars
    cat/openngc/src/NGC.csv       OpenNGC (NGC/IC) fixed-width table
    cat/openngc/src/addendum.csv  OpenNGC addendum (Messier objects without NGC/IC id)
    data/constellation/*          constellation lines, boundaries and labels
    data/milkyway/milkyway.dat    Milky Way intensity dots

This script is standalone on purpose (numpy only, no package imports) so it can
be run with ``python3 -I`` against an untrusted checkout.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------- #
# Star catalog (CdC binary "CDCSTAR1" format, 176-byte records, no file header)
# Field offsets come from tools/cat/xhip/star.hdr (fpos is 1-based there).
# --------------------------------------------------------------------------- #
STAR_DTYPE = np.dtype(
    {
        "names": ["ra", "dec", "magv", "bv", "magb", "sp", "pmra", "pmde", "px",
                  "hd", "name", "fl", "bayer", "const", "hip", "hr"],
        "formats": ["<u4", "<u4", "<i2", "<i2", "<i2", "S26", "<f4", "<f4", "<f4",
                    "S6", "S26", "S7", "S9", "S3", "S6", "S4"],
        "offsets": [0, 4, 8, 10, 12, 14, 40, 44, 48, 58, 75, 101, 108, 117, 120, 148],
        "itemsize": 176,
    }
)

GREEK = {
    "alp": "α", "bet": "β", "gam": "γ", "del": "δ", "eps": "ε", "zet": "ζ",
    "eta": "η", "tet": "θ", "the": "θ", "iot": "ι", "kap": "κ", "lam": "λ",
    "mu": "μ", "nu": "ν", "xi": "ξ", "omi": "ο", "pi": "π", "rho": "ρ",
    "sig": "σ", "tau": "τ", "ups": "υ", "phi": "φ", "chi": "χ", "psi": "ψ",
    "ome": "ω", "ksi": "ξ", "omk": "ο",
}
SUPERSCRIPT = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")


def _s(a: np.ndarray) -> np.ndarray:
    """bytes array -> stripped unicode array."""
    return np.char.strip(np.char.decode(a, "latin1"))


def _int(a: np.ndarray) -> np.ndarray:
    out = np.zeros(len(a), dtype=np.int32)
    for i, v in enumerate(_s(a)):
        v = v.replace("HIP", "").strip()
        out[i] = int(v) if v.isdigit() else 0
    return out


def pretty_bayer(raw: str, const: str) -> str:
    """'alp01CMa' -> 'α¹'  (the constellation is shown separately)."""
    raw = raw.strip()
    if const and raw.endswith(const):
        raw = raw[: -len(const)]
    m = re.match(r"^([A-Za-z]{1,3}?)(\d*)$", raw)
    if not m:
        return raw
    letters = m.group(1)
    greek = GREEK.get(letters.lower())
    if greek is None:
        if len(letters) != 1:
            return raw
        greek = letters                      # Latin-letter Bayer designation (e.g. 'b Ori')
    num = m.group(2).lstrip("0")
    return greek + num.translate(SUPERSCRIPT)


def build_stars(tools: Path, out: Path) -> np.ndarray:
    files = sorted((tools / "cat/xhip").glob("star[0-9]*.dat"))
    if not files:
        raise SystemExit(f"no star*.dat in {tools / 'cat/xhip'}")
    a = np.concatenate([np.fromfile(f, dtype=STAR_DTYPE) for f in files])

    ra = a["ra"] / 3_600_000.0
    dec = a["dec"] / 3_600_000.0 - 90.0
    mag = a["magv"] / 1000.0
    magb = a["magb"] / 1000.0
    mag = np.where(mag > 32, magb, mag)          # CdC falls back to B magnitude
    ok = mag < 32
    bv = np.where(a["bv"] / 1000.0 > 32, np.nan, a["bv"] / 1000.0)

    a, ra, dec, mag, bv = a[ok], ra[ok], dec[ok], mag[ok], bv[ok]
    order = np.argsort(mag, kind="stable")        # brightest first -> cheap limit-mag cuts
    a, ra, dec, mag, bv = a[order], ra[order], dec[order], mag[order], bv[order]

    name, fl, bayer, const = _s(a["name"]), _s(a["fl"]), _s(a["bayer"]), _s(a["const"])
    labelled = np.where((name != "") | (bayer != "") | (fl != ""))[0]
    bayer_pretty = np.array([pretty_bayer(bayer[i], const[i]) for i in labelled])

    np.savez_compressed(
        out / "stars.npz",
        ra=ra.astype(np.float64), dec=dec.astype(np.float64),
        mag=mag.astype(np.float32), bv=bv.astype(np.float32),
        pmra=a["pmra"].astype(np.float32), pmde=a["pmde"].astype(np.float32),
        plx=a["px"].astype(np.float32),
        hip=_int(a["hip"]), hr=_int(a["hr"]), hd=_int(a["hd"]),
        sp=_s(a["sp"]).astype("U8"),
        label_idx=labelled.astype(np.int32),
        label_name=name[labelled].astype("U26"),
        label_bayer=bayer_pretty.astype("U8"),
        label_flam=fl[labelled].astype("U7"),
        label_const=const[labelled].astype("U3"),
        epoch=np.float64(2016.0),
    )
    print(f"stars: {len(mag)} (labelled {len(labelled)}), mag {mag.min():.2f}..{mag.max():.2f}")
    return a


# --------------------------------------------------------------------------- #
# OpenNGC fixed-width CSV
# --------------------------------------------------------------------------- #
def _hms(s: str) -> float:
    h, m, sec = s.split(":")
    return (int(h) + int(m) / 60 + float(sec) / 3600) * 15.0


def _dms(s: str) -> float:
    sign = -1.0 if s.strip().startswith("-") else 1.0
    d, m, sec = s.strip().lstrip("+-").split(":")
    return sign * (int(d) + int(m) / 60 + float(sec) / 3600)


def _flt(s: str) -> float:
    try:
        return float(s)
    except ValueError:
        return float("nan")


def read_fixed_width(path: Path):
    lines = path.read_text(encoding="latin1").split("\n")
    header = lines[0]
    starts = [m.start() for m in re.finditer(r"(?<=\s{2})\S|^\S", header)]
    names = [header[s: (starts[i + 1] if i + 1 < len(starts) else len(header))].strip()
             for i, s in enumerate(starts)]
    for line in lines[1:]:
        if not line.strip():
            continue
        row = {}
        for i, n in enumerate(names):
            end = starts[i + 1] if i + 1 < len(starts) else len(line)
            row[n] = line[starts[i]:end].strip()
        yield row


def build_dso(tools: Path, out: Path) -> None:
    rows = []
    src = tools / "cat/openngc/src"
    for fn in ("NGC.csv", "addendum.csv"):
        p = src / fn
        if p.exists():
            rows.extend(read_fixed_width(p))

    keep = []
    for r in rows:
        if r.get("Type") in ("Dup", "NonEx", "") or not r.get("RA") or not r.get("Dec"):
            continue
        try:
            ra, dec = _hms(r["RA"]), _dms(r["Dec"])
        except ValueError:
            continue
        m = r.get("M", "")
        keep.append((
            r["Name"], r["Type"], ra, dec, r.get("Const", ""),
            _flt(r.get("MajAx", "")), _flt(r.get("MinAx", "")), _flt(r.get("PosAng", "")),
            _flt(r.get("B-Mag", "")), _flt(r.get("V-Mag", "")),
            int(m) if m.isdigit() else 0, r.get("Common names", ""),
            r.get("Identifiers", "")[:120],
        ))
    cols = list(zip(*keep))
    np.savez_compressed(
        out / "dso.npz",
        name=np.array(cols[0], dtype="U16"), type=np.array(cols[1], dtype="U8"),
        ra=np.array(cols[2]), dec=np.array(cols[3]), const=np.array(cols[4], dtype="U3"),
        majax=np.array(cols[5], dtype=np.float32), minax=np.array(cols[6], dtype=np.float32),
        pa=np.array(cols[7], dtype=np.float32),
        bmag=np.array(cols[8], dtype=np.float32), vmag=np.array(cols[9], dtype=np.float32),
        messier=np.array(cols[10], dtype=np.int16), common=np.array(cols[11], dtype="U64"),
        ids=np.array(cols[12], dtype="U120"),
    )
    print(f"deep-sky objects: {len(keep)}")


# --------------------------------------------------------------------------- #
# Constellations, Milky Way
# --------------------------------------------------------------------------- #
def read_coord_lines(path: Path) -> np.ndarray:
    segs = []
    for line in path.read_text(encoding="latin1").splitlines():
        parts = line.split()
        if len(parts) == 4 and not line.lstrip().startswith(";"):
            r1, d1, r2, d2 = map(float, parts)
            segs.append((r1 * 15.0, d1, r2 * 15.0, d2))
    return np.array(segs, dtype=np.float64)


def read_hr_lines(path: Path, hr_pos: dict[int, tuple[float, float]]) -> np.ndarray:
    segs, missing = [], 0
    for line in path.read_text(encoding="latin1").splitlines():
        if line.lstrip().startswith(";") or not line.strip():
            continue
        parts = line.split()
        if len(parts) < 3 or not (parts[1].isdigit() and parts[2].isdigit()):
            continue
        p1, p2 = hr_pos.get(int(parts[1])), hr_pos.get(int(parts[2]))
        if p1 is None or p2 is None:
            missing += 1
            continue
        segs.append((p1[0], p1[1], p2[0], p2[1]))
    if missing:
        print(f"  IAU lines: {missing} segment(s) skipped (HR star not in catalog)")
    return np.array(segs, dtype=np.float64)


def build_constellations(tools: Path, out: Path, stars: np.ndarray) -> None:
    cdir = tools / "data/constellation"
    ra_deg = stars["ra"] / 3_600_000.0
    dec_deg = stars["dec"] / 3_600_000.0 - 90.0
    hr_pos = {}
    for i, h in enumerate(_s(stars["hr"])):
        if h.isdigit():
            hr_pos[int(h)] = (float(ra_deg[i]), float(dec_deg[i]))

    lines = {
        "default": read_coord_lines(cdir / "DefaultConstLCoord.cln"),
        "tirion": read_coord_lines(cdir / "TirionConstLCoord.cln"),
        "rey": read_coord_lines(cdir / "ReyConstLCoord.cln"),
        "iau": read_hr_lines(cdir / "IAU_ConstL.cln", hr_pos),
    }

    b_ra, b_dec, b_new, cur = [], [], [], None
    for line in (cdir / "constb.cby").read_text(encoding="latin1").splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        b_ra.append(float(parts[0]) * 15.0)
        b_dec.append(float(parts[1]))
        b_new.append(parts[2] != cur)
        cur = parts[2]

    lab_ra, lab_dec, lab_abbr, lab_name = [], [], [], []
    for line in (cdir / "constlabel.cla").read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith(";") or line.count(";") < 3:
            continue
        r, d, ab, nm = [x.strip() for x in line.split(";")[:4]]
        lab_ra.append(float(r) * 15.0); lab_dec.append(float(d))
        lab_abbr.append(ab); lab_name.append(nm)

    np.savez_compressed(
        out / "constellations.npz",
        **{f"lines_{k}": v for k, v in lines.items()},
        bound_ra=np.array(b_ra), bound_dec=np.array(b_dec), bound_new=np.array(b_new),
        label_ra=np.array(lab_ra), label_dec=np.array(lab_dec),
        label_abbr=np.array(lab_abbr, dtype="U3"), label_name=np.array(lab_name, dtype="U24"),
    )
    print("constellation line styles:", {k: len(v) for k, v in lines.items()},
          "| boundary points:", len(b_ra), "| labels:", len(lab_ra))


def build_milkyway(tools: Path, out: Path) -> None:
    rows = (tools / "data/milkyway/milkyway.dat").read_text().splitlines()
    radius = float(rows[0])
    arr = np.array([r.split() for r in rows[1:] if r.strip()], dtype=np.float64)
    np.savez_compressed(
        out / "milkyway.npz",
        ra=(arr[:, 0] * 15.0).astype(np.float32), dec=arr[:, 1].astype(np.float32),
        val=arr[:, 2].astype(np.uint8), radius=np.float32(radius),
    )
    print(f"milky way dots: {len(arr)} (radius {radius} deg)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("skychart", type=Path, help="path to a pchev/skychart checkout")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "skychart_flask" / "data")
    args = ap.parse_args()
    tools = args.skychart / "tools"
    if not tools.is_dir():
        sys.exit(f"{tools} not found - is this a skychart checkout?")
    args.out.mkdir(parents=True, exist_ok=True)
    stars = build_stars(tools, args.out)
    build_dso(tools, args.out)
    build_constellations(tools, args.out, stars)
    build_milkyway(tools, args.out)


if __name__ == "__main__":
    main()
