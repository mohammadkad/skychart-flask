import math
from datetime import datetime, timezone

import numpy as np
import pytest

from skychart_flask.astro import coords as co
from skychart_flask.astro import riseset as rs
from skychart_flask.astro import solarsys as ss
from skychart_flask.astro import timeutil as tu
from skychart_flask.astro.projection import PROJECTIONS, Projection


def utc(*a):
    return datetime(*a, tzinfo=timezone.utc)


# ------------------------------------------------------------------ time
def test_julian_date_reference_values():
    assert tu.datetime_to_jd(utc(2000, 1, 1, 12)) == pytest.approx(2451545.0)
    assert tu.datetime_to_jd(utc(1987, 1, 27)) == pytest.approx(2446822.5)
    assert tu.jd_to_datetime(2436116.31).isoformat().startswith("1957-10-04T19:26:24")


def test_gmst_meeus_example():
    # Meeus ex. 12.b: 1987-04-10 19:21:00 UT -> 8h34m57.0896s
    gmst = tu.gmst_deg(tu.datetime_to_jd(utc(1987, 4, 10, 19, 21)))
    assert gmst == pytest.approx((8 + 34 / 60 + 57.0896 / 3600) * 15, abs=1e-4)


# ------------------------------------------------------------------ coordinates
def test_galactic_centre():
    st = co.SkyTransform(tu.J2000, 0, 0)
    v = st.j2000_to_frame(co.radec_to_vec(266.40499, -28.93617), "gal")
    lon, lat = co.vec_to_radec(v)
    assert min(lon, 360 - lon) < 0.01 and abs(lat) < 0.01


def test_frame_roundtrip():
    st = co.SkyTransform(2461382.3, 50.1, 8.7, refraction=True)
    v = co.radec_to_vec([10, 100, 200, 300], [-60, 0, 30, 80])
    for f in co.FRAMES:
        back = st.frame_to_j2000(st.j2000_to_frame(v, f), f)
        assert np.allclose(back, v, atol=1e-6), f


def test_format_ra_never_prints_60_seconds():
    assert "60" not in co.format_ra(83.9999999)
    assert co.format_ra(0.0) == "00h00m00.0s"
    assert co.format_dec(-5.4) == "-05°24′00.0″"


def test_altitude_of_celestial_pole_equals_latitude():
    st = co.SkyTransform(2461382.3, 50.11, 8.68, equinox="date")
    pole = co.radec_to_vec(0, 90)
    # pole of date -> J2000 vector
    alt, az = st.altaz(st.frame_to_j2000(pole, "eq"))
    assert alt == pytest.approx(50.11, abs=1e-6)
    assert min(az, 360 - az) < 1e-4


# ------------------------------------------------------------------ solar system
def test_sun_meeus_example():
    jd_tt = 2448908.5                                       # 1992-10-13 0h TD
    jd_ut = jd_tt - tu.delta_t(1992.78) / 86400
    sun = ss.compute_bodies(jd_ut, keys=("sun",))["sun"]
    st = co.SkyTransform(jd_ut, 0, 0, equinox="date")
    ra, dec = co.vec_to_radec(st.j2000_to_frame(sun.vec, "eq"))
    assert ra == pytest.approx(198.38083, abs=0.01)
    assert dec == pytest.approx(-7.78507, abs=0.01)
    assert sun.dist_au == pytest.approx(0.99766, abs=1e-4)


def test_march_equinox_2024():
    jd = tu.datetime_to_jd(utc(2024, 3, 20, 3, 6))
    sun = ss.compute_bodies(jd, keys=("sun",))["sun"]
    ecl = co.SkyTransform(jd, 0, 0).j2000_to_frame(sun.vec, "ecl")
    lon, _ = co.frame_lonlat(ecl)
    assert abs(lon) < 0.02


def test_moon_meeus_example():
    vec, r = ss.moon_geocentric_date(2448724.5)             # 1992-04-12 0h TD
    ra, dec = co.vec_to_radec(vec / np.linalg.norm(vec))
    assert ra == pytest.approx(134.6885, abs=0.1)
    assert dec == pytest.approx(13.7684, abs=0.1)
    assert r * ss.EARTH_RADIUS_KM == pytest.approx(368409.7, rel=0.005)


@pytest.mark.parametrize("key,when,min_elong,mag", [
    ("jupiter", (2024, 12, 7), 178.0, -2.8), ("mars", (2025, 1, 16), 174.0, -1.4),
    ("saturn", (2025, 9, 21), 176.0, 0.6), ("uranus", (2025, 11, 21), 178.0, 5.6),
])
def test_oppositions(key, when, min_elong, mag):
    b = ss.compute_bodies(tu.datetime_to_jd(utc(*when, 12)), keys=(key,))[key]
    assert b.elongation > min_elong
    assert b.mag == pytest.approx(mag, abs=0.4)


def test_greatest_elongations():
    venus = ss.compute_bodies(tu.datetime_to_jd(utc(2025, 6, 1, 12)), keys=("venus",))["venus"]
    assert venus.elongation == pytest.approx(45.9, abs=0.5)
    merc = ss.compute_bodies(tu.datetime_to_jd(utc(2025, 3, 8, 12)), keys=("mercury",))["mercury"]
    assert merc.elongation == pytest.approx(18.2, abs=0.5)


def test_moon_phase_at_known_syzygies():
    new = ss.compute_bodies(tu.datetime_to_jd(utc(2024, 4, 8, 18, 21)), keys=("moon",))["moon"]
    full = ss.compute_bodies(tu.datetime_to_jd(utc(2024, 9, 18, 2, 34)), keys=("moon",))["moon"]
    assert new.illuminated < 0.01 and full.illuminated > 0.99


def test_sunrise_sunset_greenwich_midsummer():
    ev = rs.events("sun", tu.datetime_to_jd(utc(2024, 6, 21)), 51.4779, 0.0, semidiameter_deg=0.2666)
    rise, sset = tu.jd_to_datetime(ev["rise"]), tu.jd_to_datetime(ev["set"])
    assert (rise.hour, rise.minute) in {(3, 42), (3, 43), (3, 44)}
    assert (sset.hour, sset.minute) in {(20, 20), (20, 21), (20, 22)}


def test_polar_night_state():
    ev = rs.events("sun", tu.datetime_to_jd(utc(2024, 12, 21)), 78.2, 15.6, semidiameter_deg=0.2666)
    assert ev["rise"] is None and ev["state"] == "never_rises"


# ------------------------------------------------------------------ projections
@pytest.mark.parametrize("kind", list(PROJECTIONS))
@pytest.mark.parametrize("flip", [False, True])
def test_projection_roundtrip(kind, flip):
    fov = min(60.0, PROJECTIONS[kind][1])
    proj = Projection(kind, 900, 600, fov, lon0=40.0, lat0=25.0, rotation=17.0 if kind not in ("car", "mer") else 0.0, flip=flip)
    rng = np.random.default_rng(1)
    x, y = rng.uniform(50, 850, 200), rng.uniform(50, 550, 200)
    v, ok = proj.unproject(x, y)
    assert ok.all()
    x2, y2, vis = proj.project(v)
    assert vis.all()
    assert np.allclose(x2, x, atol=1e-6) and np.allclose(y2, y, atol=1e-6)


def test_projection_centre_and_orientation():
    proj = Projection("arc", 1000, 600, 60, lon0=0.0, lat0=0.0)
    c = co.radec_to_vec(0, 0)
    x, y, _ = proj.project(c)
    assert (x[0], y[0]) == pytest.approx((500, 300))
    north = proj.project(co.radec_to_vec(0, 5))[1][0]
    east = proj.project(co.radec_to_vec(5, 0))[0][0]
    assert north < 300            # north is up
    assert east < 500             # east is to the left


def test_wide_field_arc_shows_far_hemisphere_but_tan_does_not():
    arc = Projection("arc", 800, 800, 360, lon0=0, lat0=0)
    tan = Projection("tan", 800, 800, 120, lon0=0, lat0=0)
    behind = co.radec_to_vec(170, 0)
    assert arc.project(behind)[2][0]
    assert not tan.project(behind)[2][0]
