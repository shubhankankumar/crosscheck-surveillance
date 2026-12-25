"""Real-time air picture server: source -> radars -> C++ tracker -> trust engine -> browser.

    .venv\\Scripts\\python py\\server.py                          # synthetic traffic + attacks
    .venv\\Scripts\\python py\\server.py --source live --attacks  # live adsb.fi (recorded) + planted fakes
    .venv\\Scripts\\python py\\server.py --source replay --file recordings\\<file>.jsonl --attacks

Then open http://localhost:8000
"""
import argparse
import asyncio
import json
import math
import os
import secrets
import signal
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import requests
from websockets.asyncio.server import broadcast, serve
from websockets.datastructures import Headers

from evaluate import default_radars
from geo import LocalFrame
from exam import Exam
from radar import TrackerProcess
from scenario import Claim, make_scenario
from trust import TrustEngine

ROOT = Path(__file__).resolve().parent.parent
ADSBFI = "https://opendata.adsb.fi/api/v3/lat/{lat}/lon/{lon}/dist/{dist}"  # 1 req/s, personal use, credit required
OPENSKY = "https://opensky-network.org/api/states/all"  # fallback when adsb.fi fails
TOKEN_URL = "https://auth.opensky-network.org/auth/realms/opensky-network/protocol/openid-connect/token"
BOX_DEG = 1.35  # half-size of the OpenSky box (~150 km); keeps each request at the 1-credit tier
DIST_NM = 160   # adsb.fi radius: radar sites sit 80 km out and see 200 km
# City-area hubs, not countries: only the watched one is fetched, so more hubs cost no extra requests.
REGIONS = {
    "dc": ("Washington", 38.85, -77.04, "USA"), "nyc": ("New York", 40.70, -73.90, "USA"),
    "atl": ("Atlanta", 33.64, -84.43, "USA"), "chi": ("Chicago", 41.88, -87.80, "USA"),
    "dfw": ("Dallas", 32.85, -97.04, "USA"), "lax": ("Los Angeles", 33.94, -118.20, "USA"),
    "lon": ("London", 51.47, -0.30, "Europe"), "par": ("Paris", 48.85, 2.45, "Europe"),
    "ams": ("Amsterdam", 52.31, 4.76, "Europe"), "fra": ("Frankfurt", 50.03, 8.57, "Europe"),
}
KEEP_HOURS = 24  # live recordings older than this are deleted (rename one to keep it)
REC_EVERY = 3600.0  # s before a new recording file: one still being written never looks old, so would never be deleted
# A whole-world OpenSky call costs 4 credits; 4000/day allows one every 86 s, so 90 s leaves room for fallbacks.
WORLD_EVERY = 90
RADAR_DELAY = 20.0     # s the live radar picture runs behind the feed (see LiveSource)
JUDGE_AFTER = 60.0     # s of radar picture before broadcasts are judged: tracks for every plane must form first
MAX_VIEWERS = 32       # open page connections; each one costs a copy of every frame
PER_ADDRESS = 4        # connections from one address: a single script cannot take every seat
BUSY = json.dumps({"busy": PER_ADDRESS})  # told to a refused viewer: the page shows it and retries slowly
MSG_BURST, MSG_WINDOW = 20, 10.0  # more messages than this in this many seconds is a flood: drop the connection
LINGER = 30.0          # s a hub keeps running after its last viewer leaves: reloads and switch floods restart nothing
FORGET_AFTER = 600     # s without a report before a plane's memory is dropped
_token = {"value": None, "exp": 0}
_last_call, _call_lock = {}, threading.Lock()


def throttle(name, gap):
    """Keep calls to one upstream API at least `gap` s apart, however fast viewers switch regions (worker threads)."""
    with _call_lock:
        now = time.monotonic()
        wait = _last_call.get(name, now - gap) + gap - now
        _last_call[name] = now + max(0.0, wait)
    if wait > 0:
        time.sleep(wait)


# adsb.fi position sources an aircraft broadcast itself. The rest (mlat: worked out by ground receivers from signal
# timing, tisb: relayed ground radar, mode_s: no position) are not claims, so there is nothing of theirs to check.
# Around London they are a quarter of all planes, mostly light aircraft and helicopters with late, jumpy positions.
BROADCAST = {"adsb_icao", "adsb_icao_nt", "adsb_other", "adsr_icao", "adsr_other"}


def adsbfi_snapshot(j):
    """adsb.fi aircraft that broadcast their own position, as OpenSky state vectors (one format for ingest and
    recordings; index 16 = position source 0, ADS-B)."""
    now = j["now"] / 1000
    states = []
    for a in j.get("ac") or []:
        try:  # one malformed aircraft is skipped, not the whole snapshot
            if "lat" not in a or "seen_pos" not in a or a.get("type", "adsb_icao") not in BROADCAST:
                continue
            ground = a.get("alt_baro") == "ground"
            alt = a.get("alt_geom", a.get("alt_baro"))
            alt = None if ground or alt is None else alt * 0.3048            # ft -> m
            rate = a.get("geom_rate", a.get("baro_rate"))
            states.append([a["hex"], a.get("flight", ""), None, now - a["seen_pos"], now, a["lon"], a["lat"], alt,
                           ground, a["gs"] * 0.514444 if "gs" in a else None,  # kt -> m/s
                           a.get("track"), rate * 0.00508 if rate is not None else None, None, alt,  # ft/min -> m/s
                           None, False, 0])
        except (TypeError, KeyError, AttributeError):
            continue
    return {"time": int(now), "states": states, "feed": "adsb.fi"}


def clean_state(s, now):
    """One OpenSky-format state (from the network or a recording) -> (icao, cs, tpos, lat, lon, alt, spd, trk, vr),
    or None if it is on the ground, incomplete, not a number or impossible. Network data is untrusted: a single
    NaN reaching the tracker would stop it."""
    try:
        if s[8] or (len(s) > 16 and s[16] not in (0, None)):
            return None  # on the ground, or a position the aircraft did not broadcast (OpenSky: 2 = MLAT)
        icao, cs = str(s[0])[:16], str(s[1] or "").strip()[:16]
        tpos, lon, lat, alt, spd, trk = (float(v) for v in (s[3], s[5], s[6], s[13] if s[13] is not None else s[7],
                                                              s[9], s[10]))
        vr = float(s[11] or 0.0)
    except (TypeError, ValueError, IndexError, KeyError):
        return None
    ok = (all(map(math.isfinite, (tpos, lon, lat, alt, spd, trk, vr))) and abs(lat) <= 90 and abs(lon) <= 180
          and -500 < alt < 25e3 and 0 <= spd < 700 and abs(vr) < 200 and now - 300 < tpos <= now + 10)
    return (icao, cs, tpos, lat, lon, alt, spd, trk, vr) if ok else None


def load_env(path=ROOT / ".env"):
    """KEY=value lines from .env into the environment (real environment variables win). No dependency."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        key, sep, val = line.strip().partition("=")
        if sep and key and not key.startswith("#"):
            os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


class SimSource:
    """Synthetic traffic, played at `speed`x real time. Fakes come from the exam, like in live mode."""

    name = "Simulation"
    # Planes enter in the first 40% of the hour, so the sky thins out: start a fresh one before it empties.
    end = 2400.0

    def __init__(self, seed, speed):
        self.sc = make_scenario(n_aircraft=100, duration=3600.0, n_ghost=0, n_offset=0, n_clone=0, seed=seed)
        self.speed, self.ci, self.start = speed, 0, time.monotonic()
        self.callsigns = {}

    def now(self):
        # Start 5 min in so the sky is already busy; the tracker fast-forwards through it.
        return 300.0 + (time.monotonic() - self.start) * self.speed

    def truth(self, t):
        return np.array([p for ac in self.sc.truth if (p := ac.at(t)) is not None]).reshape(-1, 3)

    def claims_until(self, t):
        out = []
        while self.ci < len(self.sc.claims) and self.sc.claims[self.ci].t <= t:
            out.append(self.sc.claims[self.ci])
            self.ci += 1
        return out


class LiveSource:
    """Live adsb.fi aircraft (OpenSky as fallback), recorded to JSONL; or a recording replayed at its own pace.
    Truth for the simulated radars = each aircraft's path through its reports. The picture runs RADAR_DELAY behind
    the feed so that most moments sit between two reports: the path curves through both (cubic, using each report's
    velocity) instead of running straight ahead from the last one, which is 1-2 km wrong after 15 s of a turn and
    made the radar see planes where none were."""

    def __init__(self, frame, lat, lon, interval, replay=None, attacks=False):
        self.name = ("Replay" if replay else "Live") + (" with planted fakes" if attacks else "") +             f", radar {RADAR_DELAY:.0f} s behind"
        self.frame, self.lat, self.lon, self.interval = frame, lat, lon, interval
        self.state, self.callsigns, self.pending = {}, {}, []  # state: icao -> its recent reports (t, pos, vel)
        self.t0 = None
        if replay:
            self.snaps = [json.loads(l) for l in Path(replay).read_text().splitlines() if l.strip()]
            self.rec = None
        else:
            self.snaps = None
            (ROOT / "recordings").mkdir(exist_ok=True)
            self._open_rec()
        self.clock_start = time.monotonic()

    def _open_rec(self):
        self.rec = open(ROOT / "recordings" / time.strftime("live_%Y%m%d_%H%M%S.jsonl"), "a")
        self.rec_start = time.monotonic()

    def _record(self, snap):
        if time.monotonic() - self.rec_start > REC_EVERY:
            old = self.rec
            self._open_rec()
            old.close()
        self.rec.write(json.dumps(snap) + "\n")
        self.rec.flush()

    def wall(self):
        return time.monotonic() - self.clock_start  # feed time: when snapshots arrive

    def now(self):
        return self.wall() - RADAR_DELAY  # radar time: the pipeline runs this far behind the feed

    def _fetch(self):
        try:
            return self._fetch_adsbfi()
        except Exception as e:
            print(f"adsb.fi failed ({e}), trying OpenSky")
            return self._fetch_opensky()

    def _fetch_adsbfi(self):
        """adsb.fi aircraft, converted to OpenSky state vectors so ingest and recordings keep one format."""
        throttle("adsb.fi", 1.1)
        r = requests.get(ADSBFI.format(lat=self.lat, lon=self.lon, dist=DIST_NM), timeout=20,
                         headers={"User-Agent": "crosscheck-portfolio"})
        r.raise_for_status()
        return adsbfi_snapshot(r.json())

    def _fetch_opensky(self):
        box = dict(lamin=self.lat - BOX_DEG, lamax=self.lat + BOX_DEG,
                   lomin=self.lon - BOX_DEG * 1.5, lomax=self.lon + BOX_DEG * 1.5)
        throttle("opensky", 10.0)  # fallback only: region switching must never burn the daily credits
        r = requests.get(OPENSKY, params=box, headers=opensky_auth(), timeout=30)
        if r.status_code == 429:
            raise RuntimeError("OpenSky rate limit reached - use --source replay")
        r.raise_for_status()
        return r.json()

    async def run(self):
        """Background task: ingest snapshots (live polling or replay timing)."""
        if self.snaps is not None:
            base = self.snaps[0]["time"]
            for snap in self.snaps:
                await asyncio.sleep(max(0.0, (snap["time"] - base) - self.wall()))
                self._ingest(snap, base)
            print("replay finished")
            return
        while True:
            try:
                snap = await asyncio.to_thread(self._fetch)
                if self.t0 is None:
                    self.t0 = snap["time"] - self.wall()
                self._ingest(snap, self.t0)
                self._record(snap)  # last, so a full disk cannot stop the picture; not in the thread: a cancelled region never writes
            except Exception as e:  # keep serving the last picture; report and retry
                print(f"live fetch failed: {e}")
            await asyncio.sleep(self.interval)

    def _ingest(self, snap, base):
        try:
            now = float(snap["time"])
        except (TypeError, ValueError, KeyError):
            return
        for s in snap.get("states") or []:
            if not (row := clean_state(s, now)):
                continue
            icao, cs, tpos, lat, lon, alt, spd, trk, vr = row
            t = tpos - base
            reports = self.state.setdefault(icao, [])
            if reports and reports[-1][0] >= t:
                continue  # no new position report
            p = self.frame.to_enu(lat, lon, alt)
            h = np.radians(trk)  # true track, clockwise from north
            v = np.array([spd * np.sin(h), spd * np.cos(h), vr or 0.0])
            reports.append((t, p, v))
            self.callsigns[icao] = cs
            self.pending.append(Claim(t, icao, p.copy()))

    def truth(self, t):
        pts = []
        for k in list(self.state):
            reps = self.state[k]
            while len(reps) > 1 and reps[1][0] <= t:
                reps.pop(0)  # keep the last report at or before t, and the ones after it
            t0, p0, v0 = reps[0]
            if t - reps[-1][0] > 300:
                del self.state[k]  # gone 5 min: forgotten
            elif t0 > t:
                continue  # first report still ahead of the radar's clock
            elif len(reps) > 1 and reps[1][0] - t0 <= 60:
                t1, p1, v1 = reps[1]
                h, s = t1 - t0, (t - t0) / (t1 - t0)  # cubic Hermite through both reports and their velocities
                pts.append((2 * s**3 - 3 * s**2 + 1) * p0 + (s**3 - 2 * s**2 + s) * h * v0
                           + (3 * s**2 - 2 * s**3) * p1 + (s**3 - s**2) * h * v1)
            elif t - t0 < 60:
                pts.append(p0 + v0 * (t - t0))  # newest report (or a long gap follows): straight ahead
        return np.array(pts).reshape(-1, 3)

    def claims_until(self, t):
        out, self.pending = [c for c in self.pending if c.t <= t], [c for c in self.pending if c.t > t]
        return out


def opensky_auth():
    """Bearer header from the .env OpenSky login (token cached until shortly before it expires); {} if none."""
    cid, sec = os.environ.get("OPENSKY_CLIENT_ID"), os.environ.get("OPENSKY_CLIENT_SECRET")
    if not cid or not sec:
        return {}
    if time.time() > _token["exp"] - 60:
        r = requests.post(TOKEN_URL, data={"grant_type": "client_credentials", "client_id": cid,
                                           "client_secret": sec}, timeout=20)
        r.raise_for_status()
        j = r.json()
        _token["value"], _token["exp"] = j["access_token"], time.time() + j.get("expires_in", 1800)
    return {"Authorization": f"Bearer {_token['value']}"}


def world_dots(states):
    """Airborne aircraft as [lon, lat] pairs, rounded to ~1 km: display only, never tracked."""
    return [[round(s[5], 2), round(s[6], 2)] for s in states or []
            if s[5] is not None and s[6] is not None and math.isfinite(s[5]) and math.isfinite(s[6]) and not s[8]]


async def world_forever(clients, last):
    """Every WORLD_EVERY s fetch every aircraft on Earth from OpenSky and push the dots to all viewers."""
    while True:
        wait = WORLD_EVERY
        try:
            r = await asyncio.to_thread(lambda: requests.get(OPENSKY, headers=opensky_auth(), timeout=60))  # login off the event loop
            if r.status_code == 429:  # out of credits: OpenSky says when to come back
                wait = max(wait, int(r.headers.get("X-Rate-Limit-Retry-After-Seconds", 3600)))
                print(f"world dots paused {wait // 60} min: OpenSky credits used up")
            else:
                r.raise_for_status()
                last["msg"] = json.dumps({"world": world_dots(r.json().get("states"))}, separators=(",", ":"), allow_nan=False)
                broadcast(clients, last["msg"])
        except Exception as e:  # dots are decoration: keep the regional picture running
            print(f"world dots fetch failed: {e}")
        await asyncio.sleep(wait)


# Only our own files, the pinned map library, its CARTO map and Google Fonts; the page can never be framed.
# The library's exact folder, not all of jsdelivr: that serves every npm package, so anyone's script.
MAPLIBRE = "https://cdn.jsdelivr.net/npm/maplibre-gl@4.7.1/dist/"  # same version as web/index.html
CSP = (f"default-src 'self'; script-src 'self' {MAPLIBRE}; "
       f"style-src 'self' {MAPLIBRE} https://fonts.googleapis.com; font-src https://fonts.gstatic.com; "
       "img-src 'self' data: blob: https://*.cartocdn.com; connect-src 'self' https://*.cartocdn.com; "
       "worker-src blob:; child-src blob:; object-src 'none'; base-uri 'none'; form-action 'none'; "
       "frame-ancestors 'none'")


# The page and the live feed share one port (free hosts give only one): a plain GET gets a file, /ws the feed.
PAGE_FILES = {"index.html": "text/html; charset=utf-8", "app.js": "text/javascript; charset=utf-8",
              "app.css": "text/css", "base.css": "text/css", "tokens.css": "text/css"}


def respond(conn, status, body, ctype):
    """Every plain HTTP answer, error pages too, carries the same protective headers."""
    r = conn.respond(status, "")
    r.body, r.headers = body, Headers([
        ("Date", r.headers["Date"]), ("Connection", "close"), ("Content-Type", ctype),
        ("Content-Length", str(len(body))), ("Cache-Control", "no-cache"),  # never serve an updated page stale
        ("Content-Security-Policy", CSP), ("X-Content-Type-Options", "nosniff"), ("Referrer-Policy", "no-referrer"),
        ("Strict-Transport-Security", "max-age=31536000; includeSubDomains"),  # ignored over plain http (local runs)
        ("Permissions-Policy", "camera=(), microphone=(), geolocation=()"), ("X-Frame-Options", "DENY"),
        ("Cross-Origin-Opener-Policy", "same-origin"), ("Cross-Origin-Resource-Policy", "same-origin")]
        + ([("Allow", "GET, HEAD")] if status == 405 else []))
    return r


def serve_page(conn, request):
    if request.path == "/ws":
        return None  # carry on with the WebSocket handshake (websockets itself accepts only GET there)
    if request.method not in ("GET", "HEAD"):  # nothing here takes input over plain HTTP
        return respond(conn, 405, b"method not allowed\n", "text/plain; charset=utf-8")
    name = request.path.split("?")[0].lstrip("/") or "index.html"
    if name not in PAGE_FILES:  # a fixed list: no path from the browser ever reaches the disk
        return respond(conn, 404, b"not found\n", "text/plain; charset=utf-8")
    return respond(conn, 200, (ROOT / "web" / name).read_bytes(), PAGE_FILES[name])  # read each time: edits show on reload


def client_ip(headers, peer):
    """The visitor's address. Render sits behind Cloudflare, which overwrites CF-Connecting-IP with the address it
    really saw; X-Forwarded-For is never used, since Render keeps whatever the visitor put in it. Anywhere else every
    such header is the visitor's own words, so only the socket's peer counts.
    shortcut: trusts Cloudflare to be in front of Render; if Render ever drops Cloudflare, every visitor shares the
    fallback "?" bucket (fails closed: PER_ADDRESS then caps everyone together, not no one)."""
    if os.environ.get("RENDER_EXTERNAL_HOSTNAME"):
        return (headers.get("CF-Connecting-IP") or "?").strip()
    return peer[0] if peer else "?"


NEAR_SHOWN = 30e3  # a radar return further than this is not "nearby": show no gap


def nearest_returns(claims, conf):
    """Per (t, pos, hdg) claim: (horizontal metres, ENU point) of the closest radar track, moved back to the
    claim's own time so a plane flying 250 m/s is not counted as 1 km off just because the report is 4 s old."""
    if not claims or not conf:
        return []
    P = np.array([tr["pos"] for tr in conf])
    V = np.array([tr["vel"] for tr in conf])
    T = np.array([tr["t"] for tr in conf])
    ct = np.array([c[0] for c in claims])
    pos = np.array([c[1] for c in claims])
    back = P - V * (T - ct[:, None])[..., None]                              # (claims, tracks, 3)
    d = np.hypot(back[..., 0] - pos[:, None, 0], back[..., 1] - pos[:, None, 1])
    j = d.argmin(axis=1)
    k = np.arange(len(claims))
    return list(zip(d[k, j].tolist(), back[k, j]))


def frame_msg(t, frame, radars, tracks, verdicts, src, latency, last_claim, planted, region, exam, card):
    conf = [tr for tr in tracks if tr["confirmed"]]
    msg = {"t": round(t, 1), "source": src.name, "region": region, "radars": [], "aircraft": [],
           "latency_us": latency, "exam": card}
    for r in radars:
        la, lo, _ = frame.to_lla(r.pos)
        msg["radars"].append({"id": r.id, "lat": float(la), "lon": float(lo), "range": r.max_range})
    # Radar tracks as [lon, lat] dots: the page draws nothing else of them. Rounding is done per array, not per number.
    msg["tracks"] = (np.round(np.stack(frame.to_lla(np.array([tr["pos"] for tr in conf]))[1::-1], axis=-1), 4).tolist()
                     if conf else [])
    live = [(icao, c) for icao, c in last_claim.items() if t - c[0] <= 30]
    gaps = nearest_returns([c for _, c in live], conf)
    if live:
        lat, lon, alt = frame.to_lla(np.array([c[1] for _, c in live]))
        lat, lon, alt = np.round(lat, 5).tolist(), np.round(lon, 5).tolist(), np.round(alt).astype(int).tolist()
    if gaps:
        nlat, nlon, _ = frame.to_lla(np.array([g[1] for g in gaps]))
        nlat, nlon = np.round(nlat, 5).tolist(), np.round(nlon, 5).tolist()
    for k, (icao, (ct, pos, hdg)) in enumerate(live):
        vd = verdicts.get(icao, {"trust": None, "alert": None, "alert_t": None})
        gap = gaps[k][0] if gaps and gaps[k][0] < NEAR_SHOWN else None
        msg["aircraft"].append({"icao": icao, "cs": src.callsigns.get(icao, ""), "lat": lat[k], "lon": lon[k],
                                "alt": alt[k], "hdg": hdg,
                                # where radar sees the closest plane, at the moment of this broadcast
                                "gap": None if gap is None else round(gap),
                                "near": None if gap is None else [nlon[k], nlat[k]],
                                "planted": planted.get(icao),  # answer key: which fakes we planted
                                "test": exam.status(icao) if exam else None,  # active | caught | missed
                                "trust": vd["trust"], "alert": vd["alert"], "bias_m": vd.get("bias_m"),
                                "alert_t": vd["alert_t"] if vd["alert"] else None})
    return json.dumps(msg, separators=(",", ":"))


def remember(claims, last_claim, planted):
    """Latest claim per aircraft, its heading from the last move, and the sticky answer key."""
    for c in claims:
        prev = last_claim.get(c.icao)
        hdg = prev[2] if prev else None
        if prev:
            d = c.pos - prev[1]
            if np.hypot(d[0], d[1]) > 50:  # ignore GPS jitter
                hdg = round(float(np.degrees(np.arctan2(d[0], d[1])) % 360))
        last_claim[c.icao] = (c.t, c.pos, hdg)
        if c.label != "genuine":
            planted.setdefault(c.icao, c.label)


def prune_recordings(now=None):
    """Delete live_*.jsonl recordings older than KEEP_HOURS. Other files (samples, renamed demos) are kept."""
    cutoff = (now or time.time()) - KEEP_HOURS * 3600
    for f in (ROOT / "recordings").glob("live_*.jsonl"):
        try:
            if f.stat().st_mtime < cutoff:
                f.unlink()
                print(f"deleted old recording {f.name}")
        except OSError:  # file in use or already gone: try again next hour
            pass


async def prune_forever():
    while True:
        await asyncio.to_thread(prune_recordings)
        await asyncio.sleep(3600)


def replay_centre(path):
    """Mean position in the recording's first snapshot; ValueError if the file holds no usable aircraft."""
    snap = json.loads(Path(path).read_text().splitlines()[0])
    pts = [r[3:5] for s in snap.get("states") or [] if (r := clean_state(s, float(snap["time"])))]
    if not pts:
        raise ValueError("no airborne aircraft in the first snapshot")
    return float(np.mean([p[0] for p in pts])), float(np.mean([p[1] for p in pts]))


async def run_region(a, rid, radars, viewers, home):
    """Run the whole pipeline centred on one region, sending each frame to the viewers watching it, until it has had
    none for LINGER s (the starting region runs on regardless, so a visitor arriving finds a warm picture)."""
    if a.source == "replay":
        lat, lon = replay_centre(a.file)
        region = {"id": None, "name": "Recording", "lat": lat, "lon": lon}
    else:
        name, lat, lon, _ = REGIONS[rid]
        region = {"id": rid, "name": name, "lat": lat, "lon": lon}
    frame = LocalFrame(lat, lon, 0.0)
    task = None
    seed = a.seed if a.seed is not None else secrets.randbelow(10**6)  # a fresh exam every run
    region["run"] = secrets.token_hex(4)  # the page resets its history when this changes
    if a.source == "sim":
        src = await asyncio.to_thread(SimSource, seed, a.speed)  # ~2 s of work: keep the event loop serving
    else:
        src = LiveSource(frame, lat, lon, a.interval, a.file if a.source == "replay" else None, a.attacks)
        task = asyncio.create_task(src.run())
    trust, rng, last_claim, planted = TrustEngine(radars), np.random.default_rng(seed), {}, {}
    exam = Exam(trust.covered, np.random.default_rng(seed + 1), src.callsigns) if a.source == "sim" or a.attacks else None
    card = None
    print(f"watching {region['name']}" + (f", exam seed {seed} (rerun it with --seed {seed})" if exam else ""))
    # The sim starts 5 min in; the tracker and detector need only the last minute of that to warm up.
    warm = max(0.0, src.now() - 60.0)
    src.claims_until(warm)  # older broadcasts are dropped, not dumped on the first sweep as a pile of misses
    nxt = {r.id: r.phase + r.period * math.ceil(max(0.0, warm - r.phase) / r.period) for r in radars}
    next_forget, judge_from, seen = 0.0, None, time.monotonic()
    try:
        with TrackerProcess(radars) as tp:
            while src.now() < getattr(src, "end", math.inf):
                if rid == home or rid in viewers.values():
                    seen = time.monotonic()
                elif time.monotonic() - seen > LINGER:
                    break
                r = min(radars, key=lambda r: nxt[r.id])
                t = nxt[r.id]
                nxt[r.id] += r.period
                # Catching up (the sim starts 5 min in): run the pipeline flat out and send no frames until level.
                behind = src.now() - t > 2 * r.period
                await asyncio.sleep(max(0.0, (t - src.now()) / getattr(src, "speed", 1.0)))
                dets, _ = r.scan(src.truth(t), rng)
                tracks, us = tp.scan(r.id, t, dets)
                claims = src.claims_until(t)
                if exam:
                    claims = exam.apply(claims, t)
                remember(claims, last_claim, planted)
                judge_from = t + JUDGE_AFTER if judge_from is None else judge_from
                if t >= judge_from:  # until then planes are shown, unchecked, while radar tracks form
                    trust.process(claims, tracks)
                v = trust.verdicts()
                if exam:
                    card = dict(exam.score(t, v), seed=seed)
                if t >= next_forget:  # a live run lasts days: drop planes long gone so memory and per-scan work stay flat
                    next_forget = t + 60
                    trust.forget(t - FORGET_AFTER)
                    for k in [k for k, c in last_claim.items() if t - c[0] > FORGET_AFTER]:
                        del last_claim[k]
                # who watches is read now, after the sleep: a viewer who just switched hub gets no stale frame
                audience = [ws for ws, r in viewers.items() if r == rid]
                if audience and not behind:
                    broadcast(audience, frame_msg(t, frame, radars, tracks, v, src, us, last_claim, planted, region, exam, card))
    finally:
        if task:
            task.cancel()
        if getattr(src, "rec", None):
            src.rec.close()


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["sim", "live", "replay"], default="sim")
    ap.add_argument("--file", help="recording for --source replay")
    ap.add_argument("--region", choices=list(REGIONS), default="dc", help="starting region; viewers can switch")
    ap.add_argument("--interval", type=float, default=5.0, help="live poll period (s); adsb.fi allows 1 per second")
    ap.add_argument("--attacks", action="store_true", help="run the random exam (planted fakes) on live data")
    ap.add_argument("--speed", type=float, default=2.0, help="sim playback speed")
    ap.add_argument("--seed", type=int, help="repeat an exam exactly (default: a new random one)")
    ap.add_argument("--port", type=int, default=8000, help="port for the page and its live feed")
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 inside a container; keep the default otherwise")
    a = ap.parse_args()
    load_env()
    if a.source == "replay" and not a.file:
        ap.error("--source replay needs --file")
    if a.source == "replay":
        try:
            replay_centre(a.file)
        except (OSError, ValueError, KeyError, TypeError, IndexError) as e:
            ap.error(f"cannot replay {a.file}: {e}")
    if not a.speed > 0 or not a.interval >= 1:
        ap.error("--speed must be above 0 and --interval at least 1 s (adsb.fi allows 1 request per second)")

    radars, world = default_radars(), {"msg": None}
    viewers, pipes = {}, {}  # open connection -> the hub it watches; hub -> its running pipeline
    home = None if a.source == "replay" else a.region  # replay has one picture, which everyone watches
    stop = asyncio.get_running_loop().create_future()  # set if the server cannot go on (tracker not built)
    hello = json.dumps({"regions": [{"id": k, "name": n, "area": ar} for k, (n, _, _, ar) in REGIONS.items()]
                        if a.source != "replay" else []})

    async def keep_running(rid):
        """One hub's pipeline, restarted while anyone watches it (sim hours end, a bad scan); gone once nobody does."""
        try:
            while rid == home or rid in viewers.values():
                try:
                    await run_region(a, rid, radars, viewers, home)
                except FileNotFoundError as e:
                    if not stop.done():
                        stop.set_exception(e)  # tracker not built: restarting cannot help
                    return
                except Exception as e:  # one bad scan must not take the page down: log it and restart the pipeline
                    print(f"pipeline {rid} stopped ({e!r}), restarting in 2 s")
                    await asyncio.sleep(2)
        finally:
            del pipes[rid]

    def watch(ws, rid):
        viewers[ws] = rid
        if rid not in pipes:  # at most one pipeline per hub, however many watch it
            pipes[rid] = asyncio.create_task(keep_running(rid))

    async def handler(ws):
        ip = client_ip(ws.request.headers, ws.remote_address)
        if len(viewers) >= MAX_VIEWERS or sum(w.ip == ip for w in viewers) >= PER_ADDRESS:
            # Render's proxy loses a close frame sent right after the handshake, so say it as a message first.
            await ws.send(BUSY)
            return await ws.close(1013, "too many viewers")
        ws.ip = ip
        watch(ws, home)
        try:
            await ws.send(hello)
            if world["msg"]:
                await ws.send(world["msg"])
            recent = deque(maxlen=MSG_BURST)
            async for m in ws:
                recent.append(time.monotonic())
                if len(recent) == MSG_BURST and recent[-1] - recent[0] < MSG_WINDOW:
                    return await ws.close(1008, "too many messages")
                try:
                    rid = json.loads(m).get("region")
                except (ValueError, AttributeError, RecursionError):  # bad JSON, not an object, nested too deep
                    continue
                # only known hubs (the browser never picks coordinates), and only this viewer moves
                if a.source != "replay" and isinstance(rid, str) and rid in REGIONS:
                    watch(ws, rid)
        finally:
            viewers.pop(ws, None)

    # Browsers send the page's origin with every WebSocket, and connections without one are refused. Only our own
    # page may connect from a browser: any other website open in it could otherwise read the feed. A script can
    # claim any Origin, so this stops other websites, not scripts; PER_ADDRESS and MAX_VIEWERS bound those.
    hosts = {"localhost", "127.0.0.1", "[::1]"} | ({a.host} if a.host not in ("0.0.0.0", "::") else set())
    origins = [f"http://{h}:{a.port}" for h in sorted(hosts)]
    if os.environ.get("RENDER_EXTERNAL_HOSTNAME"):  # set by Render to the public name: only the public page may connect
        origins = [f"https://{os.environ['RENDER_EXTERNAL_HOSTNAME']}"]
    background = [asyncio.create_task(prune_forever())]  # kept: asyncio may drop a task nothing refers to
    if a.source == "live" and os.environ.get("OPENSKY_CLIENT_ID"):
        background.append(asyncio.create_task(world_forever(viewers, world)))
    elif a.source == "live":
        print("world dots off: add OPENSKY_CLIENT_ID/SECRET to .env")
    async with serve(handler, a.host, a.port, origins=origins, max_size=4096, max_queue=4,
                     process_request=serve_page, server_header=None):  # messages are {"region": id}
        print(f"open http://localhost:{a.port}   (source: {a.source})")
        pipes[home] = asyncio.create_task(keep_running(home))
        await stop

if __name__ == "__main__":
    # In a container this is process 1, which ignores a stop request by default: treat it like Ctrl+C.
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
