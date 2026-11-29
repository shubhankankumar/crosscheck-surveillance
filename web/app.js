// Crosscheck front end: receives one frame per radar sweep from py/server.py and draws
// the air picture (MapLibre) plus the aircraft list. All colours come from tokens.css.
"use strict";

const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);
const state = {
  view: params.get("view") === "alerts" ? "alerts" : "all", sel: params.get("sel"), region: params.get("region"),
  regions: [], frame: null, world: [], connected: false, ws: null,
};
const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;
const css = getComputedStyle(document.documentElement);

const ATTACK = { ghost: "a plane that does not exist", offset: "a real plane dragged off course", clone: "one plane copied in two places" };
const STATEMENT = {
  caught: (n) => `Caught ${n}: its broadcast does not match what radar sees.`,
  false: (n) => `False alarm on ${n}: a real plane we wrongly flagged.`,
};

// One verdict per aircraft. `planted` is the answer key, never seen by the detector.
function kindOf(a) {
  if (a.planted) return a.alert || a.test === "caught" ? "caught" : a.test === "missed" ? "missed" : "planted";
  if (a.alert) return "false";
  return a.trust != null && a.trust > 0.9 ? "verified" : "unconfirmed";  // 0.9 is the prior: not yet matched
}
const VERDICT = { caught: "Caught fake", missed: "Missed fake", planted: "Planted, checking", false: "False alarm", verified: "Verified", unconfirmed: "Unconfirmed" };
const RANK = { caught: 5, missed: 4, false: 3, planted: 2, unconfirmed: 1, verified: 0 };
const dist = (m) => (m < 1000 ? `${m} m` : `${(m / 1000).toFixed(1)} km`);
const LIE = { ghost: (m) => `fake plane ${dist(m)} beside a real one`, offset: (m) => `dragged ${dist(m)} off course`,
              clone: (m) => `copied ${dist(m)} away` };
const CALLED = { ghost: "a fake plane", offset: "dragged", clone: "copied" };
const nameOf = (a) => a.cs || a.icao.toUpperCase();
const level = (m) => `FL ${String(Math.max(0, Math.round((m * 3.28084) / 100))).padStart(3, "0")}`;
const clock = (t) => `${Math.floor(t / 60)} min ${String(Math.floor(t % 60)).padStart(2, "0")} s`;

function setUrl() {
  const p = new URLSearchParams();
  if (state.region) p.set("region", state.region);
  if (state.view === "alerts") p.set("view", "alerts");
  if (state.sel) p.set("sel", state.sel);
  history.replaceState(null, "", p.toString() ? `?${p}` : location.pathname);
}

// ---------- map ----------
let map = null, mapReady = false;
const tags = new Map();  // icao -> MapLibre marker carrying the callsign plate

function tokenRgb(name) {
  // MapLibre cannot parse oklch(): resolve the token through a canvas.
  const c = document.createElement("canvas").getContext("2d");
  c.fillStyle = css.getPropertyValue(name).trim();
  c.fillRect(0, 0, 1, 1);
  const [r, g, b] = c.getImageData(0, 0, 1, 1).data;
  return `rgb(${r},${g},${b})`;
}

function planeIcon() {
  // A plane pointing north, drawn once as a signed-distance image so each verdict can recolour it.
  const s = 64, c = document.createElement("canvas");
  c.width = c.height = s;
  const g = c.getContext("2d");
  g.fillStyle = "#000";
  g.beginPath();
  for (const [x, y] of [[32, 4], [37, 24], [60, 38], [60, 44], [37, 37], [36, 52], [44, 58], [44, 62], [32, 59],
                        [20, 62], [20, 58], [28, 52], [27, 37], [4, 44], [4, 38], [27, 24]]) g.lineTo(x, y);
  g.closePath();
  g.fill();
  return g.getImageData(0, 0, s, s);
}

function circle(lon, lat, metres, n = 96) {
  const out = [];
  for (let i = 0; i <= n; i++) {
    const a = (i / n) * 2 * Math.PI, dLat = (metres * Math.cos(a)) / 111320;
    out.push([lon + (metres * Math.sin(a)) / (111320 * Math.cos((lat * Math.PI) / 180)), lat + dLat]);
  }
  return out;
}

const fc = (features) => ({ type: "FeatureCollection", features });
const point = (lon, lat, props) => ({ type: "Feature", geometry: { type: "Point", coordinates: [lon, lat] }, properties: props });

function initMap() {
  if (!window.maplibregl) { $("map-fallback").hidden = false; return; }
  try {
    const col = Object.fromEntries(["--color-ink", "--color-muted", "--color-accent", "--color-accent-2", "--color-error",
      "--color-paper-3"].map((t) => [t, tokenRgb(t)]));
    map = new maplibregl.Map({
      container: "map",
      style: "https://basemaps.cartocdn.com/gl/positron-gl-style/style.json",
      center: [-77.04, 38.85], zoom: 6.4, minZoom: 1.5, maxZoom: 12,
      attributionControl: { compact: false },
      dragRotate: false, pitchWithRotate: false,
    });
    map.touchZoomRotate.disableRotation();
    map.addControl(new maplibregl.NavigationControl({ showCompass: false }), "top-right");
    map.on("error", (e) => console.error(e.error || e));
    map.on("load", () => {
      map.addImage("plane", planeIcon(), { sdf: true, pixelRatio: 2 });
      for (const id of ["world", "cover", "radars", "tracks", "planes"]) map.addSource(id, { type: "geojson", data: fc([]) });
      // Every airborne plane on Earth (OpenSky, live mode only): faint context under the tracked region.
      map.addLayer({ id: "world", type: "circle", source: "world", paint: {
        "circle-radius": ["interpolate", ["linear"], ["zoom"], 2, 1.3, 8, 2.5], "circle-color": col["--color-muted"], "circle-opacity": 0.75 } });
      map.addLayer({ id: "cover-fill", type: "fill", source: "cover", paint: { "fill-color": col["--color-accent"], "fill-opacity": 0.04 } });
      map.addLayer({ id: "cover-line", type: "line", source: "cover",
        paint: { "line-color": col["--color-accent"], "line-width": 1.5, "line-opacity": 0.5, "line-dasharray": [3, 2] } });
      map.addLayer({ id: "radars", type: "circle", source: "radars",
        paint: { "circle-radius": 6, "circle-color": col["--color-paper-3"], "circle-stroke-color": col["--color-ink"], "circle-stroke-width": 3 } });
      map.addLayer({ id: "tracks", type: "circle", source: "tracks",
        paint: { "circle-radius": ["interpolate", ["linear"], ["zoom"], 5, 2.5, 10, 5], "circle-color": col["--color-accent"] } });
      const by = (k) => ["match", ["get", "kind"], ...k, col["--color-muted"]];
      map.addLayer({ id: "planes", type: "symbol", source: "planes", layout: {
        "icon-image": "plane", "icon-rotate": ["coalesce", ["get", "hdg"], 0], "icon-rotation-alignment": "map",
        "icon-allow-overlap": true, "icon-ignore-placement": true,
        "icon-size": ["interpolate", ["linear"], ["zoom"], 5, ["case", ["get", "big"], 0.75, 0.5], 10, ["case", ["get", "big"], 1.2, 0.9]],
        "symbol-sort-key": ["get", "rank"],
      }, paint: {
        "icon-color": by(["verified", col["--color-ink"], "caught", col["--color-error"], "planted", col["--color-paper-3"], "missed", col["--color-paper-3"],
                          "false", col["--color-accent-2"]]),
        "icon-opacity": ["case", ["==", ["get", "kind"], "unconfirmed"], 0.6, 1],
        "icon-halo-color": by(["caught", col["--color-paper-3"], "planted", col["--color-error"], "missed", col["--color-error"], "false", col["--color-ink"],
                               "verified", col["--color-paper-3"]]),
        "icon-halo-width": ["case", ["in", ["get", "kind"], ["literal", ["planted", "missed"]]], 3, 1.5],
      } });
      map.on("click", "planes", (e) => select(e.features[0].properties.icao, true));
      map.on("mouseenter", "planes", () => { map.getCanvas().style.cursor = "pointer"; });
      map.on("mouseleave", "planes", () => { map.getCanvas().style.cursor = ""; });
      mapReady = true;
      drawWorld();
      if (state.frame) drawMap(state.frame);
    });
  } catch (err) {
    console.error(err);
    map = null;
    $("map-fallback").hidden = false;
  }
}

let framedRegion;
function frameRegion(f) {
  const key = f.region && (f.region.id ?? f.region.name);
  if (key === framedRegion || !f.radars.length) return;
  framedRegion = key;
  const pts = f.radars.flatMap((r) => circle(r.lon, r.lat, r.range, 16));
  const b = pts.reduce((b, p) => b.extend(p), new maplibregl.LngLatBounds(pts[0], pts[0]));
  map.fitBounds(b, { padding: 32, duration: reduceMotion ? 0 : 1200 });
}

function drawMap(f) {
  if (!mapReady) return;
  frameRegion(f);
  map.getSource("cover").setData(fc(f.radars.map((r) => ({ type: "Feature", properties: {},
    geometry: { type: "Polygon", coordinates: [circle(r.lon, r.lat, r.range)] } }))));
  map.getSource("radars").setData(fc(f.radars.map((r) => point(r.lon, r.lat, { id: r.id }))));
  map.getSource("tracks").setData(fc(f.tracks.map((t) => point(t.lon, t.lat, {}))));
  map.getSource("planes").setData(fc(f.aircraft.map((a) => {
    const kind = kindOf(a);
    return point(a.lon, a.lat, { icao: a.icao, kind, hdg: a.hdg, rank: RANK[kind], big: RANK[kind] >= 2 || a.icao === state.sel });
  })));
  // Callsign plates only where they matter: flagged aircraft and the selected one.
  const want = new Set();
  for (const a of f.aircraft) {
    const kind = kindOf(a);
    if (kind !== "caught" && kind !== "false" && a.icao !== state.sel) continue;
    want.add(a.icao);
    let m = tags.get(a.icao);
    if (!m) {
      const el = document.createElement("div");
      el.className = "tag";
      m = new maplibregl.Marker({ element: el, anchor: "bottom" }).setLngLat([a.lon, a.lat]).addTo(map);
      tags.set(a.icao, m);
    }
    m.setLngLat([a.lon, a.lat]);
    const el = m.getElement();
    el.textContent = nameOf(a);  // callsigns come from the network: never innerHTML
    el.dataset.kind = kind;
  }
  for (const [k, m] of tags) if (!want.has(k)) { m.remove(); tags.delete(k); }
}

function drawWorld() {
  if (mapReady) map.getSource("world").setData(fc(state.world.map(([lon, lat]) => point(lon, lat, {}))));
}

// ---------- regions ----------
function cell(label, pressed, onClick, cls = "region-btn") {
  const b = document.createElement("button");
  b.type = "button";
  b.className = cls;
  b.textContent = label;
  b.setAttribute("aria-pressed", String(pressed));
  b.addEventListener("click", onClick);
  return b;
}

function renderRegions() {
  const box = $("regions");
  const current = state.frame && state.frame.region ? state.frame.region.id : null;
  const areas = [...new Set(state.regions.map((r) => r.area))];
  const here = state.regions.find((r) => r.id === (state.region || current));
  if (!state.area) state.area = here ? here.area : areas[0];
  // Continent cells only browse; a region cell is what asks the server to move.
  const areaCells = areas.length > 1
    ? areas.map((a) => cell(a, a === state.area, () => { state.area = a; renderRegions(); }, "region-btn region-btn--area")) : [];
  const regionCells = state.regions.filter((r) => r.area === state.area).map((r) => {
    const b = cell(r.name, r.id === current, () => pickRegion(r.id));
    b.disabled = state.region === r.id && current !== r.id;  // asked for, not arrived yet
    return b;
  });
  const g1 = document.createElement("div"), g2 = document.createElement("div");
  g1.className = g2.className = "region-group";
  g1.setAttribute("aria-label", "Continent");
  g2.setAttribute("aria-label", `${state.area} regions`);
  g1.replaceChildren(...areaCells);
  g2.replaceChildren(...regionCells);
  box.replaceChildren(...(areaCells.length ? [g1, g2] : [g2]));
}

function pickRegion(id) {
  state.region = id;
  state.sel = null;
  setUrl();
  if (state.ws && state.ws.readyState === 1) state.ws.send(JSON.stringify({ region: id }));
  renderRegions();
}

// ---------- panel ----------
function render() {
  const f = state.frame;
  const st = $("status");
  if (!state.connected) {
    st.dataset.state = f ? "error" : "connecting";
    st.textContent = f ? "Lost the tracker. Reconnecting" : "Connecting to the tracker";
  } else {
    st.dataset.state = "live";
    st.textContent = f ? `${f.source} over ${f.region ? f.region.name : "the area"}, three simulated radars` : "Connected, waiting for the first sweep";
  }
  renderRegions();
  if (!f) return renderLedgerState();

  $("clock").textContent = clock(f.t);
  $("latency").textContent = `${(f.latency_us / 1000).toFixed(2)} ms`;
  $("credit").hidden = f.source === "Simulation";
  const n = { caught: 0, missed: 0, planted: 0, false: 0, verified: 0, unconfirmed: 0 };
  for (const a of f.aircraft) n[kindOf(a)]++;
  const plantedAll = n.caught + n.planted + n.missed;
  $("s-reported").textContent = f.aircraft.length;
  $("s-verified").textContent = n.verified;
  $("s-planted").innerHTML = plantedAll ? `${n.caught}<small> of ${plantedAll} caught</small>` : "0";
  $("s-unconfirmed").textContent = n.unconfirmed;
  $("scoreline").textContent = `False alarms: ${n.false}`;
  $("scoreline").hidden = !!f.exam;
  renderExam(f.exam);

  const flagged = f.aircraft.filter((a) => a.alert);
  if (flagged.length) {
    const first = flagged.reduce((x, y) => (x.alert_t <= y.alert_t ? x : y));
    const kind = kindOf(first);
    $("statement-text").textContent = STATEMENT[kind](nameOf(first));
    $("statement-meta").textContent = (first.planted ? `We planted it as ${ATTACK[first.planted]}. ` : "") +
      `Flagged ${clock(Math.max(0, f.t - first.alert_t))} ago` + (flagged.length > 1 ? `, with ${flagged.length - 1} more flagged.` : ".");
  } else if (f.aircraft.length) {
    $("statement-text").textContent = "Every plane in radar range matches what it says.";
    $("statement-meta").textContent = `${n.verified} of ${f.aircraft.length} verified; the rest are out of radar range or still settling.`;
  } else {
    $("statement-text").textContent = "No planes reporting in this area yet.";
    $("statement-meta").textContent = "Live data arrives every few seconds; a simulation fills within a minute.";
  }
  renderLedger(f);
  drawMap(f);
}

function renderExam(x) {
  $("exam").hidden = !x;
  if (!x) return;
  const judged = x.caught + x.missed;
  $("exam-seed").textContent = `Round ${x.round}, test no. ${x.seed}`;
  $("x-caught").innerHTML = judged ? `${x.caught}<small> of ${judged}</small>` : "0";
  $("x-missed").textContent = x.missed;
  $("x-median").textContent = x.median_s == null ? "None yet" : `${x.median_s} s`;
  $("x-false").innerHTML = x.checked ? `${(100 * x.false / x.checked).toFixed(1)}%<small>${x.false} of ${x.checked}</small>` : "0";
  $("exam-log").replaceChildren(...(x.log.length ? x.log.map((e) => {
    const li = document.createElement("li");
    const b = document.createElement("button");
    b.type = "button";
    b.className = "exam-row";
    b.dataset.status = e.status;
    const result = e.status === "caught"
      ? `Caught in ${e.after} s` + (e.called !== e.kind ? `, called it ${CALLED[e.called]}` : "")
      : e.status === "missed" ? "Missed" : "Running";
    b.innerHTML = `<span class="exam-name"></span><span class="exam-lie"></span><span class="exam-result"></span>`;
    b.querySelector(".exam-name").textContent = e.cs || e.icao.toUpperCase();  // network text: never innerHTML
    b.querySelector(".exam-lie").textContent = LIE[e.kind](e.size);
    b.querySelector(".exam-result").textContent = result;
    b.addEventListener("click", () => select(e.icao, true));
    li.append(b);
    return li;
  }) : [Object.assign(document.createElement("li"), { className: "exam-empty", textContent: "First fakes go in within a few minutes." })]));
}

const SKELETON = $("ledger-state").innerHTML;
const NO_SERVER = `<p>No connection to the tracker. Start it with <code>.venv\\Scripts\\python py\\server.py</code>; this page reconnects on its own.</p>`;

function renderLedgerState(html) {
  const box = $("ledger-state");
  $("ledger").hidden = true;
  box.hidden = false;
  box.innerHTML = html || (state.failed && !state.connected ? NO_SERVER : SKELETON);
}

function renderLedger(f) {
  const rows = f.aircraft
    .filter((a) => state.view === "all" || a.alert)
    // Stable order: flagged by when they were flagged, the rest by whole-percent trust, so rows never jitter.
    .sort((x, y) => RANK[kindOf(y)] - RANK[kindOf(x)] ||
      (x.alert ? x.alert_t - y.alert_t : Math.round((x.trust ?? 2) * 100) - Math.round((y.trust ?? 2) * 100)) ||
      nameOf(x).localeCompare(nameOf(y)));
  if (!rows.length) {
    return renderLedgerState(state.view === "alerts"
      ? "<p>Nothing flagged right now.</p>"
      : "<p>No planes reporting inside radar range yet.</p>");
  }
  $("ledger-state").hidden = true;
  $("ledger").hidden = false;
  const tbody = $("rows");
  const focusedKey = document.activeElement && document.activeElement.dataset ? document.activeElement.dataset.icao : null;
  tbody.replaceChildren(...rows.map((a) => {
    const tr = document.createElement("tr");
    tr.dataset.icao = a.icao;
    tr.tabIndex = 0;
    tr.setAttribute("aria-selected", String(a.icao === state.sel));
    const kind = kindOf(a);
    const trust = a.trust == null ? `<span class="visually-hidden">No score, out of radar range</span>`
      : `<span class="figure">${Math.round(a.trust * 100)}%</span>`;
    tr.innerHTML =
      `<td><span class="cs"></span><span class="icao"></span></td>` +
      `<td class="trust">${trust}</td>` +
      `<td><span class="verdict" data-kind="${kind}">${VERDICT[kind]}</span></td>` +
      `<td class="num">${level(a.alt)}</td>`;
    tr.querySelector(".cs").textContent = nameOf(a);
    tr.querySelector(".icao").textContent = a.cs ? a.icao.toUpperCase() : "";  // simulated aircraft have no callsign
    return tr;
  }));
  if (focusedKey) { const el = tbody.querySelector(`tr[data-icao="${CSS.escape(focusedKey)}"]`); if (el) el.focus(); }
}

function select(icao, fromMap) {
  state.sel = state.sel === icao && !fromMap ? null : icao;
  setUrl();
  const a = state.frame && state.frame.aircraft.find((x) => x.icao === state.sel);
  if (a && mapReady) map.easeTo({ center: [a.lon, a.lat], zoom: Math.max(map.getZoom(), 8), duration: reduceMotion ? 0 : 900 });
  render();
}

$("rows").addEventListener("click", (e) => { const tr = e.target.closest("tr"); if (tr) select(tr.dataset.icao); });
$("rows").addEventListener("keydown", (e) => {
  const tr = e.target.closest("tr");
  if (!tr) return;
  if (e.key === "Enter" || e.key === " ") { e.preventDefault(); select(tr.dataset.icao); }
  if (e.key === "ArrowDown" && tr.nextElementSibling) { e.preventDefault(); tr.nextElementSibling.focus(); }
  if (e.key === "ArrowUp" && tr.previousElementSibling) { e.preventDefault(); tr.previousElementSibling.focus(); }
});
for (const b of document.querySelectorAll(".toggle-btn")) {
  b.setAttribute("aria-pressed", String(b.dataset.view === state.view));
  b.addEventListener("click", () => {
    state.view = b.dataset.view;
    for (const o of document.querySelectorAll(".toggle-btn")) o.setAttribute("aria-pressed", String(o === b));
    setUrl();
    render();
  });
}

// ---------- connection ----------
function connect() {
  const port = (Number(location.port) || 8000) + 1;
  const ws = new WebSocket(`ws://${location.hostname || "127.0.0.1"}:${port}`);
  state.ws = ws;
  ws.onopen = () => { state.connected = true; render(); };
  ws.onmessage = (m) => {
    let msg;
    try { msg = JSON.parse(m.data); } catch { return; }
    if (msg.world) { state.world = msg.world; return drawWorld(); }
    if (msg.regions) {
      state.regions = msg.regions;
      // A shared link names a region: ask the server for it.
      if (state.region && msg.regions.some((r) => r.id === state.region)) ws.send(JSON.stringify({ region: state.region }));
      return render();
    }
    if (state.frame && msg.region && state.frame.region && msg.region.id !== state.frame.region.id) state.sel = null;
    state.frame = msg;
    if (msg.region && msg.region.id && !state.region) { state.region = msg.region.id; setUrl(); }
    render();
  };
  ws.onclose = () => {
    state.connected = false;
    state.failed = true;
    render();
    setTimeout(connect, 2000);
  };
}

initMap();
connect();
