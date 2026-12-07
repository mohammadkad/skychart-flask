import re
from xml.dom import minidom

import pytest

from skychart_flask import create_app

DATE = "2026-12-07T20:00:00Z"


@pytest.fixture(scope="module")
def client():
    app = create_app({"TESTING": True})
    return app.test_client()


def test_health_and_meta(client):
    assert client.get("/api/health").get_json()["status"] == "ok"
    m = client.get("/api/meta").get_json()
    assert {"arc", "stg", "tan", "sin", "car", "mer"} <= set(m["projections"])
    assert set(m["frames"]) == {"eq", "hz", "gal", "ecl"}


def test_index_page(client):
    r = client.get("/")
    assert r.status_code == 200 and b"SkyChart" in r.data
    assert client.get("/static/app.js").status_code == 200


@pytest.mark.parametrize("query", [
    "frame=eq&center_lon=83&center_lat=3&fov=40",
    "frame=hz&center_lon=180&center_lat=40&fov=100&projection=stg",
    "frame=hz&center_lon=0&center_lat=90&fov=180&projection=arc",
    "frame=gal&center_lon=0&center_lat=0&fov=120&projection=sin",
    "frame=ecl&center_lon=90&center_lat=0&fov=90&projection=mer",
    "frame=eq&center_lon=180&center_lat=0&fov=300&projection=car&const_bounds=1",
    "frame=eq&center_lon=83.8&center_lat=-5.4&fov=0.5&theme=red",
    "frame=eq&center_lon=10&center_lat=41&fov=5&theme=day&flip=1&rotation=30",
    "frame=hz&center_lon=90&center_lat=5&fov=60&refraction=1&grid=eq,hz",
])
def test_chart_svg_is_valid_xml(client, query):
    r = client.get(f"/api/chart.svg?date={DATE}&width=640&height=420&{query}")
    assert r.status_code == 200 and r.mimetype == "image/svg+xml"
    doc = minidom.parseString(r.data)                       # well-formed XML
    assert doc.documentElement.tagName == "svg"
    no_image = re.sub(rb"<image[^>]*>", b"", r.data)         # base64 PNG may contain 'nan' by chance
    assert not re.search(rb"(?<![A-Za-z])-?(nan|inf)(?![A-Za-z])", no_image, re.I)


def test_chart_has_content(client):
    r = client.get(f"/api/chart.svg?date={DATE}&center_lon=83&center_lat=3&fov=40")
    assert r.data.count(b"<path") > 5 and b"Betelgeuse" in r.data and b"Rigel" in r.data


def test_moon_and_planets_drawn(client):
    r = client.get(f"/api/chart.svg?date={DATE}&center_lon=0&center_lat=0&fov=360&projection=arc")
    for name in (b"Venus", b"Jupiter", b"Saturn"):
        assert name in r.data


@pytest.mark.parametrize("query,needle", [
    ("fov=abc", "fov"), ("projection=bogus", "projection"), ("frame=xx", "frame"),
    ("flip=maybe", "flip"), ("date=yesterday", "date"), ("grid=eq,zz", "grid"),
])
def test_bad_params_give_400_json(client, query, needle):
    r = client.get(f"/api/chart.svg?{query}")
    assert r.status_code == 400 and needle in r.get_json()["error"]


def test_values_are_clamped_not_rejected(client):
    r = client.get(f"/api/chart.svg?date={DATE}&fov=9999&width=99999&height=1&lat=500")
    assert r.status_code == 200
    m = re.search(rb'width="(\d+)" height="(\d+)"', r.data)
    assert (int(m.group(1)), int(m.group(2))) == (2400, 200)


def test_identify_finds_sirius_at_centre(client):
    hit = client.get("/api/search?q=sirius").get_json()["results"][0]
    assert hit["label"] == "Sirius"
    d = client.get(f"/api/identify?date={DATE}&center_lon={hit['ra']}&center_lat={hit['dec']}&fov=2").get_json()
    assert d["objects"][0]["name"] == "Sirius"
    assert d["objects"][0]["mag"] == pytest.approx(-1.44, abs=0.05)


def test_identify_planet(client):
    jup = next(b for b in client.get(f"/api/planets?date={DATE}").get_json()["bodies"] if b["key"] == "jupiter")
    d = client.get(f"/api/identify?date={DATE}&center_lon={jup['ra']}&center_lat={jup['dec']}&fov=10").get_json()
    assert d["objects"][0]["kind"] == "planet" and d["objects"][0]["name"] == "Jupiter"


def test_identify_pointer_only_and_outside(client):
    d = client.get(f"/api/identify?date={DATE}&objects=0&x=500&y=350").get_json()
    assert d["pointer"]["center_lon"] == pytest.approx(0.0, abs=1.0) or d["pointer"]["center_lon"] > 359
    out = client.get(f"/api/identify?date={DATE}&projection=sin&fov=120&x=2&y=2").get_json()
    assert out["pointer"] is None


def test_search(client):
    r = client.get("/api/search?q=M31").get_json()["results"][0]
    assert r["kind"] == "dso" and r["ra"] == pytest.approx(10.68, abs=0.02) and r["dec"] == pytest.approx(41.27, abs=0.02)
    assert client.get("/api/search?q=ngc224").get_json()["results"][0]["label"] == "M31"
    assert client.get("/api/search?q=orion").get_json()["results"][0]["kind"] in ("constellation", "dso")
    assert client.get("/api/search?q=jupi").get_json()["results"][0]["kind"] == "planet"
    assert client.get("/api/search?q=zzzzqqq").get_json()["results"] == []
    assert client.get("/api/search?q=").get_json()["results"] == []


def test_planets_endpoint(client):
    d = client.get(f"/api/planets?date={DATE}&lat=50.11&lon=8.68&tz=1").get_json()
    keys = [b["key"] for b in d["bodies"]]
    assert keys == ["sun", "moon", "mercury", "venus", "mars", "jupiter", "saturn", "uranus", "neptune", "pluto"]
    sun = d["bodies"][0]
    assert sun["alt"] < 0 and sun["rise"] and sun["set"]
    assert sun["rise"] < sun["transit"] < sun["set"]


def test_convert(client):
    d = client.get("/api/convert?ra=266.405&dec=-28.936&date=2000-01-01T12:00:00Z").get_json()
    assert min(d["galactic"]["l"], 360 - d["galactic"]["l"]) < 0.05 and abs(d["galactic"]["b"]) < 0.05
    assert d["j2000"]["ra_hms"].startswith("17h45m")


def test_chart_json_and_png_fallback(client):
    j = client.get(f"/api/chart.json?date={DATE}").get_json()
    assert len(j["bodies"]) == 10 and "star_limit" in j["info"]
    assert client.get(f"/api/chart.png?date={DATE}").status_code in (200, 501)


def test_unknown_route_is_json_404(client):
    r = client.get("/api/nope")
    assert r.status_code == 404 and r.get_json()["error"] == "not found"
