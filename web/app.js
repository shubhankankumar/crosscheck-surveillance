// Crosscheck front end: receives one frame per radar sweep from py/server.py and draws
// the air picture (MapLibre) plus the aircraft list. All colours come from tokens.css.
"use strict";

const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);
const state = {
  view: params.get("view") === "alerts" ? "alerts" : "all", sel: params.get("sel"), region: params.get("region"),
  regions: [], frame: null, world: [], hist: new Map(),
  buf: [], at: null, playing: false, events: [], seenEvents: new Set(),  // rewind: at = null means live
  connected: false, ws: null, busy: 0,  // busy: refused, the server's per-visitor view limit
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
      for (const id of ["world", "gap", "cover", "radars", "tracks", "planes"]) map.addSource(id, { type: "geojson", data: fc([]) });
      // Every airborne plane on Earth (OpenSky, live mode only): faint context under the tracked region.
      map.addLayer({ id: "world", type: "circle", source: "world", paint: {
        "circle-radius": ["interpolate", ["linear"], ["zoom"], 2, 1.3, 8, 2.5], "circle-color": col["--color-muted"], "circle-opacity": 0.75 } });
      map.addLayer({ id: "cover-fill", type: "fill", source: "cover", paint: { "fill-color": col["--color-accent"], "fill-opacity": 0.04 } });
      map.addLayer({ id: "cover-line", type: "line", source: "cover",
        paint: { "line-color": col["--color-accent"], "line-width": 1.5, "line-opacity": 0.5, "line-dasharray": [3, 2] } });
      map.addLayer({ id: "radars", type: "circle", source: "radars",
        paint: { "circle-radius": 6, "circle-color": col["--color-paper-3"], "circle-stroke-color": col["--color-ink"], "circle-stroke-width": 3 } });
      // Selected plane: a dashed line from where it says it is to where radar sees the closest plane.
      map.addLayer({ id: "gap-line", type: "line", source: "gap", filter: ["==", ["geometry-type"], "LineString"],
        paint: { "line-color": col["--color-ink"], "line-width": 2, "line-dasharray": [2, 1.5] } });
      map.addLayer({ id: "gap-end", type: "circle", source: "gap", filter: ["==", ["geometry-type"], "Point"],
        paint: { "circle-radius": 7, "circle-color": "rgba(0,0,0,0)", "circle-stroke-color": col["--color-accent"], "circle-stroke-width": 2.5 } });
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
      if (state.frame) drawMap(shown());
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
  // Radar sites never move within a region: draw them once here, not on every sweep.
  map.getSource("cover").setData(fc(f.radars.map((r) => ({ type: "Feature", properties: {},
    geometry: { type: "Polygon", coordinates: [circle(r.lon, r.lat, r.range)] } }))));
  map.getSource("radars").setData(fc(f.radars.map((r) => point(r.lon, r.lat, { id: r.id }))));
}

function drawMap(f) {
  if (!mapReady) return;
  frameRegion(f);
  map.getSource("tracks").setData(fc(f.tracks.map(([lon, lat]) => point(lon, lat, {}))));
  map.getSource("planes").setData(fc(f.aircraft.map((a) => {
    const kind = kindOf(a);
    return point(a.lon, a.lat, { icao: a.icao, kind, hdg: a.hdg, rank: RANK[kind], big: RANK[kind] >= 2 || a.icao === state.sel });
  })));
  // Callsign plates only where they matter: flagged aircraft and the selected one.
  const want = new Set();
  for (const a of f.aircraft) {
    const kind = kindOf(a);
    if (!a.alert && a.icao !== state.sel) continue;  // flagged right now, or selected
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
  const s = f.aircraft.find((a) => a.icao === state.sel);
  map.getSource("gap").setData(fc(s && s.near ? [
    { type: "Feature", properties: {}, geometry: { type: "LineString", coordinates: [[s.lon, s.lat], s.near] } },
    point(s.near[0], s.near[1], {})] : []));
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
  const f = shown();
  const st = $("status");
  if (state.busy) {
    st.dataset.state = "error";
    st.textContent = `The site is full: at most ${state.busy} views per visitor. Close another tab; retrying`;
  } else if (!state.connected) {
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
  renderTime();
  renderDetail(f);
  renderLedger(f);
  drawMap(f);
}

// ---------- rewind ----------
// The page keeps the last ten minutes of frames with their arrival times, so playback runs at the pace they came in.
const BUF_SECONDS = 600, LEAD_IN = 20;
const shown = () => (state.at == null ? state.frame : state.buf[state.at].f);
let playTimer = null;

function buffer(msg) {
  state.buf.push({ f: msg, ms: performance.now() });
  let drop = 0;
  while (state.buf.length > 1 && msg.t - state.buf[drop].f.t > BUF_SECONDS) drop++;
  if (drop) {
    state.buf.splice(0, drop);
    if (state.at != null) state.at = Math.max(0, state.at - drop);
  }
  state.events = state.events.filter((e) => e.t >= state.buf[0].f.t);
  for (const a of msg.aircraft) {
    const key = `${a.icao}@${a.alert_t}`;
    if (!a.alert || a.alert_t == null || state.seenEvents.has(key)) continue;
    state.seenEvents.add(key);
    state.events.push({ t: a.alert_t, icao: a.icao, name: nameOf(a), kind: a.planted ? "caught" : "false" });
  }
}

function resetTime() {
  clearTimeout(playTimer);
  Object.assign(state, { buf: [], at: null, playing: false, events: [], seenEvents: new Set() });
}

function goLive() {
  clearTimeout(playTimer);
  state.at = null;
  state.playing = false;
  render();
}

function seek(i, play) {
  clearTimeout(playTimer);
  state.at = Math.max(0, Math.min(i, state.buf.length - 1));
  state.playing = play;
  if (play) step();
  render();
}

function step() {
  // Show the next buffered frame after the same gap it originally arrived with; rejoin live at the end.
  if (state.at == null || state.at >= state.buf.length - 1) return goLive();
  const gap = state.buf[state.at + 1].ms - state.buf[state.at].ms;
  playTimer = setTimeout(() => { state.at++; render(); step(); }, Math.min(gap, 3000));
}

function indexAt(t) {
  const i = state.buf.findIndex((b) => b.f.t >= t);
  return i < 0 ? state.buf.length - 1 : i;
}

function renderTime() {
  const n = state.buf.length, live = state.at == null, i = live ? n - 1 : state.at;
  const range = $("t-range");
  range.max = Math.max(0, n - 1);
  range.value = Math.max(0, i);
  range.disabled = n < 2;
  const behind = n ? state.frame.t - state.buf[Math.max(0, i)].f.t : 0;
  const label = live ? (state.connected ? "Live" : "Last picture") : `${clock(behind)} behind live`;
  $("t-label").textContent = label;
  range.setAttribute("aria-valuetext", label);
  $("t-play").textContent = live || state.playing ? "Pause" : "Play";
  $("t-play").disabled = n < 2;
  $("t-live").disabled = live;
  $("timebar").dataset.live = String(live);
  const t0 = n ? state.buf[0].f.t : 0, span = n > 1 ? state.buf[n - 1].f.t - t0 : 1;
  $("t-ticks").replaceChildren(...state.events.map((e) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "time-tick";
    b.dataset.kind = e.kind;
    b.style.left = `${((e.t - t0) / span) * 100}%`;
    b.setAttribute("aria-label", `${e.kind === "caught" ? "Catch" : "False alarm"}: ${e.name}, ${clock(state.frame.t - e.t)} ago. Replay it.`);
    b.title = `${e.kind === "caught" ? "Caught" : "False alarm on"} ${e.name}`;
    b.addEventListener("click", () => { state.sel = e.icao; setUrl(); seek(indexAt(e.t - LEAD_IN), true); });
    return b;
  }));
}

$("t-range").addEventListener("input", (e) => seek(Number(e.target.value), false));
$("t-play").addEventListener("click", () => {
  if (state.at == null) return seek(state.buf.length - 1, false);  // pause on the current moment
  if (state.playing) { clearTimeout(playTimer); state.playing = false; render(); } else seek(state.at, true);
});
$("t-live").addEventListener("click", goLive);

// ---------- why: the selected plane ----------
const HIST_MAX = 400;  // about ten minutes of sweeps per plane
function remember(f) {
  for (const a of f.aircraft) {
    if (a.trust == null) continue;
    let h = state.hist.get(a.icao);
    if (!h) state.hist.set(a.icao, (h = []));
    if (!h.length || h[h.length - 1][0] < f.t) h.push([f.t, a.trust]);
    if (h.length > HIST_MAX) h.shift();
  }
  // A page left open for hours would otherwise keep every plane that ever flew past.
  for (const [k, h] of state.hist) if (f.t - h[h.length - 1][0] > BUF_SECONDS) state.hist.delete(k);
}

function why(a, kind) {
  const gap = a.gap == null ? null : dist(a.gap);
  if (a.alert === "ghost") return "Radar sees no plane where it says it is" + (gap ? `. The closest radar plane is ${gap} away.` : ", or anywhere near.");
  if (a.alert === "offset" && a.gap != null && a.gap < 300 && a.bias_m != null)
    return `Its broadcast sits on average ${dist(a.bias_m)} to one side of the radar plane, report after report. Random error would average out; a steady lean like this is a drag.`;
  if (a.alert === "offset") return `Radar sees an unidentified plane ${gap || "nearby"} from where this one says it is. It looks like a real plane whose broadcast was pushed off course.`;
  if (a.alert === "clone") return "This identity is broadcast from two places at once: its reports jump further than any plane can fly.";
  if (a.trust == null) return "It's outside radar range, so nothing can be checked yet.";
  if (a.trust > 0.9) return `Radar sees a plane ${gap || "right"} from where it says it is: within normal GPS and radar error.` +
    (a.bias_m != null ? ` Averaged over its last 12 reports, it leans ${dist(a.bias_m)}, which is noise, not a drag.` : "");
  return "Radar hasn't confirmed it yet: it's new, near the edge of range, or radar keeps missing it.";
}

function renderDetail(f) {
  const a = state.sel && f.aircraft.find((x) => x.icao === state.sel);
  $("detail").hidden = !a;
  if (!a) return;
  const kind = kindOf(a);
  $("detail-name").textContent = nameOf(a);  // network text: never innerHTML
  $("detail-verdict").textContent = VERDICT[kind];
  $("detail-verdict").dataset.kind = kind;
  $("detail-why").textContent = why(a, kind);
  $("detail-key").hidden = !a.planted;
  $("detail-key").textContent = a.planted ? `Answer key: we planted this as ${ATTACK[a.planted]}` +
    (a.test === "missed" ? ". The detector never flagged it." : a.alert ? ", and the detector caught it."
      : a.test === "caught" ? ". The detector caught it; the fake has since ended and the broadcast is honest again." : ". Still waiting to see if it gets caught.") : "";
  $("d-trust").textContent = a.trust == null ? "Not checked" : `${Math.round(a.trust * 100)}%`;
  $("d-gap").textContent = a.gap == null ? "None in range" : dist(a.gap);
  $("d-level").textContent = level(a.alt);
  drawSpark((state.hist.get(a.icao) || []).filter((p) => p[0] <= f.t), f.t);
}

// One series, so no legend: the caption names it. The dashed line is the alarm level.
function drawSpark(h, now) {
  const svg = $("spark"), W = svg.clientWidth || 380, H = 96, L = 34, R = 8, T = 8, B = 20;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const t0 = h.length ? Math.min(h[0][0], now - 60) : now - 60;
  const x = (t) => L + ((t - t0) / Math.max(1, now - t0)) * (W - L - R);
  const y = (v) => T + (1 - v) * (H - T - B);
  const pts = h.map(([t, v]) => `${x(t).toFixed(1)},${y(v).toFixed(1)}`).join(" ");
  const NS = "http://www.w3.org/2000/svg";
  const el = (tag, attrs, text) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (text) e.textContent = text; return e; };
  const desc = $("spark-desc");
  desc.textContent = h.length ? `Trust went from ${Math.round(h[0][1] * 100)}% to ${Math.round(h[h.length - 1][1] * 100)}% over ${clock(now - h[0][0])}.` : "No trust history yet.";
  svg.replaceChildren(desc,
    el("line", { x1: L, x2: W - R, y1: y(1), y2: y(1), class: "spark-grid" }),
    el("line", { x1: L, x2: W - R, y1: y(0), y2: y(0), class: "spark-axis" }),
    el("line", { x1: L, x2: W - R, y1: y(0.2), y2: y(0.2), class: "spark-alarm" }),
    el("text", { x: L - 6, y: y(1) + 4, class: "spark-label", "text-anchor": "end" }, "100%"),
    el("text", { x: L - 6, y: y(0) + 4, class: "spark-label", "text-anchor": "end" }, "0%"),
    el("text", { x: W - R, y: y(0.2) - 4, class: "spark-label", "text-anchor": "end" }, "alarm below 20%"),
    el("text", { x: L, y: H - 4, class: "spark-label" }, `${clock(now - t0)} ago`),
    el("text", { x: W - R, y: H - 4, class: "spark-label", "text-anchor": "end" }, "now"),
    el("polyline", { points: pts, class: "spark-line" }),
    el("circle", { r: 4, class: "spark-dot", cx: -10, cy: -10, id: "spark-dot" }));
  svg.onpointermove = (e) => {
    if (!h.length) return;
    const r = svg.getBoundingClientRect(), px = ((e.clientX - r.left) / r.width) * W;
    const p = h.reduce((b, q) => (Math.abs(x(q[0]) - px) < Math.abs(x(b[0]) - px) ? q : b));
    $("spark-dot").setAttribute("cx", x(p[0]));
    $("spark-dot").setAttribute("cy", y(p[1]));
    const tip = $("spark-tip");
    tip.hidden = false;
    tip.textContent = `${clock(now - p[0])} ago: ${Math.round(p[1] * 100)}%`;
    tip.style.left = `${(x(p[0]) / W) * 100}%`;
  };
  svg.onpointerleave = () => { $("spark-tip").hidden = true; $("spark-dot").setAttribute("cx", -10); };
}
const closeDetail = () => { state.sel = null; setUrl(); render(); };
$("detail-close").addEventListener("click", closeDetail);
document.addEventListener("keydown", (e) => { if (e.key === "Escape" && state.sel) closeDetail(); });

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
  const a = shown() && shown().aircraft.find((x) => x.icao === state.sel);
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
  const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host || "127.0.0.1:8000"}/ws`);
  state.ws = ws;
  ws.onopen = () => { state.connected = true; render(); };
  ws.onmessage = (m) => {
    let msg;
    try { msg = JSON.parse(m.data); } catch { return; }
    if (msg.busy) { state.busy = Number(msg.busy) || 4; return render(); }
    state.busy = 0;
    if (msg.world) { state.world = msg.world; return drawWorld(); }
    if (msg.regions) {
      state.regions = msg.regions;
      // A shared link names a region: ask the server for it.
      if (state.region && msg.regions.some((r) => r.id === state.region)) ws.send(JSON.stringify({ region: state.region }));
      return render();
    }
    // A new region, or a fresh run of the same one (the clock starts again): old history no longer fits.
    if (state.frame && msg.region && state.frame.region &&
        (msg.region.id !== state.frame.region.id || msg.region.run !== state.frame.region.run)) {
      state.sel = null;
      state.hist.clear();
      resetTime();
    }
    state.frame = msg;
    remember(msg);
    buffer(msg);
    if (msg.region && msg.region.id && !state.region) { state.region = msg.region.id; setUrl(); }
    if (!document.hidden) render();  // a background tab only keeps the history; it draws when shown again
  };
  ws.onclose = () => {
    state.connected = false;
    state.failed = true;
    render();
    setTimeout(connect, state.busy ? 15000 : 2000);  // a full site: knock less often
  };
}

document.addEventListener("visibilitychange", () => { if (!document.hidden) render(); });
initMap();
connect();
