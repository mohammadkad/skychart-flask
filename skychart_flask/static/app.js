(() => {
  const $ = (id) => document.getElementById(id);
  const stage = $('stage'), chart = $('chart');
  const LAYERS = [
    ['stars', 'Stars'], ['star_labels', 'Star names'], ['dso', 'Deep sky'], ['dso_labels', 'DSO labels'],
    ['const_lines', 'Const. lines'], ['const_bounds', 'Boundaries'], ['const_labels', 'Const. names'],
    ['milkyway', 'Milky Way'], ['planets', 'Sun/Moon/planets'], ['ground', 'Ground (Alt-Az)'],
    ['daylight', 'Daylight sky'], ['refraction', 'Refraction'], ['info', 'Info text'],
  ];
  const DEFAULTS = {
    lat: 50.11, lon: 8.682, frame: 'hz', center_lon: 180, center_lat: 40, fov: 100, projection: 'stg',
    rotation: 0, flip: false, theme: 'night', const_style: 'default', equinox: 'j2000', mag: null,
    layers: { stars: 1, star_labels: 1, dso: 1, dso_labels: 1, const_lines: 1, const_bounds: 0, const_labels: 1,
              milkyway: 1, planets: 1, ground: 1, daylight: 1, refraction: 0, info: 1 },
  };
  let meta = null;
  const S = Object.assign({ date: Date.now() }, structuredClone(DEFAULTS));
  try { Object.assign(S, JSON.parse(localStorage.getItem('skychart-flask') || '{}')); } catch (e) {}
  S.date = Date.now();

  const MIN_FOV = 0.05;
  const maxFov = () => (meta ? meta.projections[S.projection].max_fov : 180);
  const fovFromSlider = (v) => MIN_FOV * Math.pow(maxFov() / MIN_FOV, v / 1000);
  const sliderFromFov = (f) => Math.round(1000 * Math.log(f / MIN_FOV) / Math.log(maxFov() / MIN_FOV));
  const save = () => { const { date, ...rest } = S; localStorage.setItem('skychart-flask', JSON.stringify(rest)); };

  // ---------------------------------------------------------------- query
  function query(extra = {}) {
    const r = stage.getBoundingClientRect();
    const p = new URLSearchParams({
      date: new Date(S.date).toISOString(), lat: S.lat, lon: S.lon, frame: S.frame,
      center_lon: S.center_lon, center_lat: S.center_lat, fov: S.fov, projection: S.projection,
      rotation: S.rotation, flip: +S.flip, theme: S.theme, const_style: S.const_style, equinox: S.equinox,
      width: Math.max(200, Math.round(r.width)), height: Math.max(200, Math.round(r.height)),
      mag: S.mag == null ? 'auto' : S.mag,
    });
    for (const [k] of LAYERS) p.set(k, +S.layers[k]);
    for (const [k, v] of Object.entries(extra)) p.set(k, v);
    return p;
  }

  // ---------------------------------------------------------------- render
  let seq = 0, timer = null;
  function render() {
    const my = ++seq;
    $('busy').hidden = false;
    const url = '/api/chart.svg?' + query();
    const img = new Image();
    img.onload = () => { if (my !== seq) return; chart.src = url; chart.style.transform = ''; $('busy').hidden = true; };
    img.onerror = () => { if (my === seq) { $('busy').textContent = 'render failed'; } };
    img.src = url;
    save();
  }
  const scheduleRender = (ms = 120) => { clearTimeout(timer); timer = setTimeout(render, ms); };

  // ---------------------------------------------------------------- UI <-> state
  const pad = (n) => String(n).padStart(2, '0');
  function localInputValue(ms) {
    const d = new Date(ms);
    return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}T${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
  }
  function syncUI() {
    $('dt').value = localInputValue(S.date);
    $('lat').value = S.lat; $('lon').value = S.lon;
    for (const k of ['frame', 'projection', 'theme', 'const_style']) $(k).value = S[k];
    $('fov').value = sliderFromFov(S.fov); $('fovv').textContent = (+S.fov).toPrecision(3);
    $('rotation').value = S.rotation; $('rotv').textContent = S.rotation;
    $('flip').checked = S.flip; $('date_equinox').checked = S.equinox === 'date';
    $('mag_auto').checked = S.mag == null; $('mag').disabled = S.mag == null;
    if (S.mag != null) { $('mag').value = S.mag; $('magv').textContent = S.mag; } else $('magv').textContent = 'auto';
    for (const [k] of LAYERS) $('l_' + k).checked = !!S.layers[k];
  }
  function fillSelect(id, map) {
    $(id).innerHTML = Object.entries(map).map(([k, v]) => `<option value="${k}">${typeof v === 'string' ? v : v.label}</option>`).join('');
  }

  function bind() {
    const changed = () => { syncUI(); scheduleRender(); scheduleBodies(); };
    $('dt').onchange = (e) => { const t = new Date(e.target.value).getTime(); if (!isNaN(t)) { S.date = t; changed(); } };
    document.querySelectorAll('[data-step]').forEach((b) => b.onclick = () => { S.date += (+b.dataset.step) * 1000; changed(); });
    $('now').onclick = () => { S.date = Date.now(); changed(); };
    $('lat').onchange = (e) => { S.lat = Math.max(-90, Math.min(90, +e.target.value || 0)); changed(); };
    $('lon').onchange = (e) => { S.lon = Math.max(-180, Math.min(180, +e.target.value || 0)); changed(); };
    $('city').onchange = (e) => { if (!e.target.value) return; [S.lat, S.lon] = e.target.value.split(',').map(Number); e.target.value = ''; changed(); };
    $('geo').onclick = () => navigator.geolocation
      ? navigator.geolocation.getCurrentPosition((p) => { S.lat = +p.coords.latitude.toFixed(4); S.lon = +p.coords.longitude.toFixed(4); changed(); },
                                                 () => alert('Location unavailable'))
      : alert('Geolocation not supported');
    for (const k of ['frame', 'projection', 'theme', 'const_style']) {
      $(k).onchange = (e) => {
        S[k] = e.target.value;
        if (k === 'projection') S.fov = Math.min(S.fov, maxFov());
        if (k === 'frame') { S.center_lon = S.frame === 'hz' ? 180 : 0; S.center_lat = S.frame === 'hz' ? 40 : 0; if (S.frame === 'hz') S.fov = Math.min(S.fov, 130); }
        changed();
      };
    }
    $('fov').oninput = (e) => { S.fov = fovFromSlider(+e.target.value); $('fovv').textContent = S.fov.toPrecision(3); scheduleRender(); };
    $('rotation').oninput = (e) => { S.rotation = +e.target.value; $('rotv').textContent = S.rotation; scheduleRender(); };
    $('flip').onchange = (e) => { S.flip = e.target.checked; scheduleRender(); };
    $('date_equinox').onchange = (e) => { S.equinox = e.target.checked ? 'date' : 'j2000'; scheduleRender(); };
    $('mag_auto').onchange = (e) => { S.mag = e.target.checked ? null : +$('mag').value; changed(); };
    $('mag').oninput = (e) => { S.mag = +e.target.value; $('magv').textContent = S.mag; scheduleRender(); };
    for (const [k] of LAYERS) $('l_' + k).onchange = (e) => { S.layers[k] = e.target.checked ? 1 : 0; scheduleRender(); };
    window.addEventListener('resize', () => scheduleRender(250));
  }

  // ---------------------------------------------------------------- pointer interaction
  let drag = null, moveTimer = null;
  const api = async (path, params) => (await fetch(path + '?' + params)).json();

  stage.addEventListener('pointerdown', (e) => { stage.setPointerCapture(e.pointerId); drag = { x: e.clientX, y: e.clientY, moved: false }; });
  stage.addEventListener('pointermove', (e) => {
    const r = stage.getBoundingClientRect();
    if (drag) {
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      if (Math.abs(dx) + Math.abs(dy) > 3) { drag.moved = true; stage.classList.add('drag'); }
      if (drag.moved) chart.style.transform = `translate(${dx}px, ${dy}px)`;
      return;
    }
    clearTimeout(moveTimer);
    moveTimer = setTimeout(async () => {
      const d = await api('/api/identify', query({ x: e.clientX - r.left, y: e.clientY - r.top, objects: 0 }));
      if (!d.pointer) { $('readout').textContent = ''; return; }
      const q = d.pointer;
      $('readout').textContent = `RA ${q.ra_hms}  Dec ${q.dec_dms}  |  Alt ${q.alt.toFixed(1)}°  Az ${q.az.toFixed(1)}°  |  l ${q.gal_l.toFixed(1)}° b ${q.gal_b.toFixed(1)}°`;
    }, 60);
  });
  stage.addEventListener('pointerup', async (e) => {
    if (!drag) return;
    const d0 = drag; drag = null; stage.classList.remove('drag');
    const r = stage.getBoundingClientRect();
    if (d0.moved) {
      const dx = e.clientX - d0.x, dy = e.clientY - d0.y;
      const d = await api('/api/identify', query({ x: r.width / 2 - dx, y: r.height / 2 - dy, objects: 0 }));
      if (d.pointer) { S.center_lon = +d.pointer.center_lon.toFixed(4); S.center_lat = +d.pointer.center_lat.toFixed(4); }
      render();
    } else {
      const d = await api('/api/identify', query({ x: e.clientX - r.left, y: e.clientY - r.top }));
      showObjects(d);
    }
  });
  stage.addEventListener('wheel', (e) => {
    e.preventDefault();
    S.fov = Math.max(MIN_FOV, Math.min(maxFov(), S.fov * Math.exp(e.deltaY * 0.0015)));
    syncUI(); scheduleRender(150);
  }, { passive: false });

  function showObjects(d) {
    const box = $('obj');
    if (!d.pointer) { box.textContent = 'Outside the projected sky.'; return; }
    const p = d.pointer;
    let html = `<div class="o"><span class="k">Position</span><br>RA ${p.ra_hms} · Dec ${p.dec_dms}<br>Alt ${p.alt.toFixed(2)}° · Az ${p.az.toFixed(2)}°<br>Gal l ${p.gal_l.toFixed(2)}° b ${p.gal_b.toFixed(2)}°</div>`;
    for (const o of d.objects) {
      const bits = [];
      if (o.kind === 'planet') bits.push(`mag ${o.mag.toFixed(1)}`, `${o.distance_au.toFixed(3)} AU`, `alt ${o.alt.toFixed(1)}°`, `illuminated ${(o.illuminated * 100).toFixed(0)}%`);
      if (o.kind === 'dso') bits.push(o.type_name, o.constellation, o.mag != null ? `mag ${o.mag}` : '', o.size_arcmin ? `${o.size_arcmin[0]}′` : '');
      if (o.kind === 'star') bits.push(`mag ${o.mag}`, o.spectral_type || '', o.distance_ly ? `${o.distance_ly} ly` : '', o.hip ? `HIP ${o.hip}` : '', o.hr ? `HR ${o.hr}` : '');
      const title = o.common_name ? `${o.messier || o.name} — ${o.common_name}` : (o.messier ? `${o.messier} (${o.name})` : o.name);
      html += `<div class="o"><b>${esc(title)}</b><br><span class="k">${esc(bits.filter(Boolean).join(' · '))}</span><br>${o.ra_hms} ${o.dec_dms}</div>`;
    }
    box.innerHTML = html;
    $('objbox').open = true;
  }
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

  // ---------------------------------------------------------------- centre on a sky position (J2000 ra/dec)
  async function centerOn(ra, dec, fov) {
    const c = await api('/api/convert', new URLSearchParams({ ra, dec, date: new Date(S.date).toISOString(), lat: S.lat, lon: S.lon }));
    const pick = { eq: S.equinox === 'date' ? [c.of_date.ra, c.of_date.dec] : [c.j2000.ra, c.j2000.dec],
                   hz: [c.horizontal.az, c.horizontal.alt], gal: [c.galactic.l, c.galactic.b], ecl: [c.ecliptic.lon, c.ecliptic.lat] }[S.frame];
    [S.center_lon, S.center_lat] = pick.map((v) => +v.toFixed(4));
    if (fov) S.fov = Math.min(maxFov(), fov);
    syncUI(); render();
  }

  // ---------------------------------------------------------------- search
  let sTimer = null;
  $('q').addEventListener('input', (e) => {
    clearTimeout(sTimer);
    const q = e.target.value.trim();
    if (!q) { $('hits').hidden = true; return; }
    sTimer = setTimeout(async () => {
      const d = await api('/api/search', new URLSearchParams({ q, date: new Date(S.date).toISOString(), lat: S.lat, lon: S.lon }));
      const ul = $('hits');
      ul.innerHTML = '';
      for (const h of d.results) {
        const li = document.createElement('li');
        li.innerHTML = `${esc(h.label)}<small>${esc(h.detail)}</small>`;
        li.onclick = () => { ul.hidden = true; $('q').value = h.label; centerOn(h.ra, h.dec, h.fov); };
        ul.appendChild(li);
      }
      ul.hidden = !d.results.length;
    }, 180);
  });
  document.addEventListener('click', (e) => { if (!e.target.closest('.search')) $('hits').hidden = true; });

  // ---------------------------------------------------------------- bodies table
  let bTimer = null;
  const scheduleBodies = () => { clearTimeout(bTimer); bTimer = setTimeout(loadBodies, 400); };
  const hhmm = (iso) => iso ? new Date(iso).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }) : '–';
  async function loadBodies() {
    const d = await api('/api/planets', new URLSearchParams({
      date: new Date(S.date).toISOString(), lat: S.lat, lon: S.lon, tz: -new Date(S.date).getTimezoneOffset() / 60 }));
    const tb = document.querySelector('#bodies tbody');
    tb.innerHTML = '';
    for (const b of d.bodies) {
      const tr = document.createElement('tr');
      const note = b.visibility === 'circumpolar' ? 'up all day' : b.visibility === 'never_rises' ? 'below horizon' : '';
      tr.innerHTML = `<td>${b.name}</td><td>${b.mag.toFixed(1)}</td><td>${b.alt.toFixed(0)}°</td>` +
        (note ? `<td colspan="3">${note}</td>` : `<td>${hhmm(b.rise)}</td><td>${hhmm(b.transit)}</td><td>${hhmm(b.set)}</td>`);
      tr.onclick = () => centerOn(b.ra, b.dec);
      tb.appendChild(tr);
    }
  }

  // ---------------------------------------------------------------- boot
  (async function init() {
    meta = await (await fetch('/api/meta')).json();
    fillSelect('frame', meta.frames); fillSelect('projection', meta.projections);
    fillSelect('theme', meta.themes); fillSelect('const_style', Object.fromEntries(meta.const_styles.map((s) => [s, s])));
    $('layers').innerHTML = LAYERS.map(([k, t]) => `<label class="chk"><input type="checkbox" id="l_${k}"> ${t}</label>`).join('');
    bind(); syncUI(); render(); loadBodies();
  })();
})();
