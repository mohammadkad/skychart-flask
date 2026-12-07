# skychart-flask

A Python/Flask port of the core of [Cartes du Ciel / SkyChart](https://github.com/pchev/skychart)
(Free Pascal + Lazarus desktop planetarium). It keeps the **real data** and the **core sky
computation**, and serves them as an SVG-chart web app with a JSON API.

```
pip install -r requirements.txt
python run.py                 # http://127.0.0.1:5000
```

Production: `gunicorn "skychart_flask:create_app()"`. Tests: `pytest`.

## What it does

* **Charts** (SVG, ~100 KB, ~150 ms): 118 k Hipparcos stars with proper motion and B-V colours,
  13.4 k NGC/IC objects (OpenNGC) drawn with type-specific symbols, constellation lines
  (4 styles), boundaries and names, Milky Way glow, coordinate grids (equatorial, horizontal,
  galactic, ecliptic), Sun / Moon (with phase) / planets.
* **Frames & projections**: chart centred in equatorial, horizontal, galactic or ecliptic
  coordinates; ARC, STG, TAN, SIN, CAR, Mercator; field rotation and mirror image.
* **Horizontal view**: ground, horizon, cardinal points, optional refraction, twilight sky
  colour and daylight limiting magnitude driven by the Sun's altitude.
* **Tools**: name search (stars, Bayer/Flamsteed, HIP/HR, NGC/IC/Messier, common names,
  constellations, planets), click-to-identify, drag-to-pan / wheel-to-zoom, rise / transit / set,
  coordinate converter. Themes: night, red night-vision, day/print.

## API

| Endpoint | Purpose |
|---|---|
| `GET /api/chart.svg` | the chart (all parameters below) |
| `GET /api/chart.png?scale=2` | PNG (needs optional `cairosvg`) |
| `GET /api/chart.json` | chart metadata, body positions, sidereal time |
| `GET /api/identify?x&y[&objects=0]` | sky coordinates + nearby objects under a pixel |
| `GET /api/search?q=` | find objects by name |
| `GET /api/planets?tz=` | Sun/Moon/planet positions, magnitudes, rise/transit/set for the local day |
| `GET /api/convert?ra&dec` | J2000 ↔ of-date ↔ Alt/Az ↔ galactic ↔ ecliptic |
| `GET /api/meta`, `/api/health` | enumerations / liveness |

Chart parameters (all optional): `date` (ISO-8601, default now) or `jd`, `lat`, `lon` (east +),
`frame` (`eq|hz|gal|ecl`), `center_lon`, `center_lat` (RA / **azimuth** / l / λ and Dec / altitude / b / β,
degrees), `fov` (degrees across the width), `projection`, `rotation`, `flip`, `width`, `height`,
`equinox` (`j2000|date`), `theme` (`night|red|day`), `mag` / `dso_mag` (limits, default automatic),
layer switches `stars star_labels dso dso_labels const_lines const_bounds const_labels milkyway planets
ground daylight refraction info`, `const_style` (`default|iau|tirion|rey`), `grid` (`auto`, `none`, or
a list such as `eq,hz`). Invalid values return HTTP 400 `{"error": …}`; out-of-range numbers are clamped.

```
/api/chart.svg?date=2026-12-07T20:00:00Z&frame=hz&center_lon=180&center_lat=40&fov=100&projection=stg&lat=50.11&lon=8.68
```

## Layout

```
build_data.py            CdC binary/text data -> compact .npz (run once; output is committed)
skychart_flask/
  __init__.py            create_app() factory
  api.py  views.py       blueprints (/api, /)
  chart.py               ChartParams: parsing + validation
  catalog.py             lazy catalog singleton, proper motion, search
  astro/                 timeutil · coords · projection · solarsys · riseset  (numpy, no Flask)
  render/                scene · chart_svg · milkyway · themes · svgutil
  templates/ static/     single-page UI (vanilla JS)
tests/                   59 tests: astronomy vs Meeus / known events, projections, API
```

Where the Pascal code went: `u_projection.pas` (Jd, SidTim, Proj2/InvProj2, precession) →
`astro/timeutil, coords, projection`; `cu_planet.pas` → `astro/solarsys`; `cu_skychart.pas` /
`cu_plot.pas` (drawing) → `render/`; `cu_catalog.pas` + `gcatunit.pas` (catalog readers) →
`build_data.py` + `catalog.py`.

To regenerate the data from a skychart checkout: `python3 -I build_data.py /path/to/skychart`.

## Accuracy

Validated in `tests/` against Meeus' worked examples and real events: Sun within 0.001°, Moon within
~0.02° (series truncated), planets within a few arc-minutes (oppositions, greatest elongations, and
magnitudes match published values), sunrise/sunset within a minute. Objects are drawn at the mean
equator/equinox of date: **no nutation or aberration** (≤ 30″), which is invisible on a chart.
Swap `astro/solarsys.py` for Skyfield/Astropy if you need arc-second ephemerides.

## Not ported (deliberately)

The Lazarus GUI, telescope control (INDI/ASCOM), printing, the plugin system, the large optional
catalogs (Tycho-2, GAIA, USNO…), horizon profiles, comets/asteroids/satellites, planet images,
Saturn-ring/Jupiter-moon detail, and eyepiece/FOV overlays. The catalog layer (`catalog.py`) is the
natural extension point for the big star catalogs.

## License

GPL-2.0-or-later, as the original (see `LICENSE`, `NOTICE`). OpenNGC data is CC-BY-SA-4.0.

## Author + Claude

Mohammad Kadkhodaei.
