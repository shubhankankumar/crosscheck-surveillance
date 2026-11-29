"""Real-time air picture server: source -> radars -> C++ tracker -> trust engine -> browser.

    .venv\\Scripts\\python py\\server.py                          # synthetic traffic + attacks
    .venv\\Scripts\\python py\\server.py --source live --attacks  # live adsb.fi (recorded) + planted fakes
    .venv\\Scripts\\python py\\server.py --source replay --file recordings\\<file>.jsonl --attacks

Then open http://localhost:8000
"""
import argparse
import asyncio
import functools
import http.server
import json
import os
import secrets
import threading
import time
from pathlib import Path

import numpy as np
import requests
from websockets.asyncio.server import broadcast, serve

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
# A whole-world OpenSky call costs 4 credits; 4000/day allows one every 86 s, so 90 s leaves room for fallbacks.
WORLD_EVERY = 90
_token = {"value": None, "exp": 0}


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
    Truth for the simulated radars = each aircraft's last report extrapolated along its velocity."""

    def __init__(self, frame, lat, lon, interval, replay=None, attacks=False):
        self.name = ("Replay" if replay else "Live") + (" with planted fakes" if attacks else "")
        self.frame, self.lat, self.lon, self.interval = frame, lat, lon, interval
        self.state, self.callsigns, self.pending = {}, {}, []
        self.t0 = None
        if replay:
            self.snaps = [json.loads(l) for l in Path(replay).read_text().splitlines() if l.strip()]
            self.rec = None
        else:
            self.snaps = None
            (ROOT / "recordings").mkdir(exist_ok=True)
            self.rec = open(ROOT / "recordings" / time.strftime("live_%Y%m%d_%H%M%S.jsonl"), "a")
        self.clock_start = time.monotonic()

    def now(self):
        return time.monotonic() - self.clock_start

    def _fetch(self):
        try:
            snap = self._fetch_adsbfi()
        except Exception as e:
            print(f"adsb.fi failed ({e}), trying OpenSky")
            snap = self._fetch_opensky()
        self.rec.write(json.dumps(snap) + "\n")
        self.rec.flush()
        return snap

    def _fetch_adsbfi(self):
        """adsb.fi aircraft, converted to OpenSky state vectors so ingest and recordings keep one format."""
        r = requests.get(ADSBFI.format(lat=self.lat, lon=self.lon, dist=DIST_NM), timeout=20,
                         headers={"User-Agent": "crosscheck-portfolio"})
        r.raise_for_status()
        j = r.json()
        now = j["now"] / 1000
        states = []
        for a in j.get("ac") or []:
            if "lat" not in a or "seen_pos" not in a:
                continue
            ground = a.get("alt_baro") == "ground"
            alt = a.get("alt_geom", a.get("alt_baro"))
            alt = None if ground or alt is None else alt * 0.3048            # ft -> m
            rate = a.get("geom_rate", a.get("baro_rate"))
            states.append([a["hex"], a.get("flight", ""), None, now - a["seen_pos"], now, a["lon"], a["lat"], alt,
                           ground, a["gs"] * 0.514444 if "gs" in a else None,  # kt -> m/s
                           a.get("track"), rate * 0.00508 if rate is not None else None, None, alt])  # ft/min -> m/s
        return {"time": int(now), "states": states, "feed": "adsb.fi"}

    def _fetch_opensky(self):
        box = dict(lamin=self.lat - BOX_DEG, lamax=self.lat + BOX_DEG,
                   lomin=self.lon - BOX_DEG * 1.5, lomax=self.lon + BOX_DEG * 1.5)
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
                await asyncio.sleep(max(0.0, (snap["time"] - base) - self.now()))
                self._ingest(snap, base)
            print("replay finished")
            return
        while True:
            try:
                snap = await asyncio.to_thread(self._fetch)
                if self.t0 is None:
                    self.t0 = snap["time"] - self.now()
                self._ingest(snap, self.t0)
            except Exception as e:  # keep serving the last picture; report and retry
                print(f"live fetch failed: {e}")
            await asyncio.sleep(self.interval)

    def _ingest(self, snap, base):
        for s in snap.get("states") or []:
            icao, cs, tpos, lon, lat, alt, ground, spd, trk, vr, geo = (
                s[0], s[1], s[3], s[5], s[6], s[7], s[8], s[9], s[10], s[11], s[13])
            alt = geo if geo is not None else alt
            if ground or None in (tpos, lon, lat, alt, spd, trk):
                continue
            t = tpos - base
            prev = self.state.get(icao)
            if prev and prev[0] >= t:
                continue  # no new position report
            p = self.frame.to_enu(lat, lon, alt)
            h = np.radians(trk)  # true track, clockwise from north
            v = np.array([spd * np.sin(h), spd * np.cos(h), vr or 0.0])
            self.state[icao] = (t, p, v)
            self.callsigns[icao] = (cs or "").strip()
            self.pending.append(Claim(t, icao, p.copy()))

    def truth(self, t):
        pts = [p + v * (t - t0) for t0, p, v in self.state.values() if t - t0 < 60]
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
            if s[5] is not None and s[6] is not None and not s[8]]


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
                last["msg"] = json.dumps({"world": world_dots(r.json().get("states"))}, separators=(",", ":"))
                broadcast(clients, last["msg"])
        except Exception as e:  # dots are decoration: keep the regional picture running
            print(f"world dots fetch failed: {e}")
        await asyncio.sleep(wait)


class NoCacheHandler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")  # revalidate, so an updated page is never served stale
        super().end_headers()


def serve_static(host, port):
    handler = functools.partial(NoCacheHandler, directory=str(ROOT / "web"))
    httpd = http.server.ThreadingHTTPServer((host, port), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()


NEAR_SHOWN = 30e3  # a radar return further than this is not "nearby": show no gap


def nearest_returns(claims, conf):
    """Per (t, pos, hdg) claim: (horizontal metres, ENU point) of the closest radar track, moved back to the
    claim's own time so a plane flying 250 m/s is not counted as 1 km off just because the report is 4 s old."""
    if not claims or not conf:
        return []
    P = np.array([tr["pos"] for tr in conf])
    V = np.array([tr["vel"] for tr in conf])
    T = np.array([tr["t"] for tr in conf])
    out = []
    for ct, pos, _ in claims:
        back = P - V * (T - ct)[:, None]
        d = np.hypot(back[:, 0] - pos[0], back[:, 1] - pos[1])
        j = int(np.argmin(d))
        out.append((float(d[j]), back[j]))
    return out


def frame_msg(t, frame, radars, tracks, verdicts, src, latency, last_claim, planted, region, exam, card):
    conf = [tr for tr in tracks if tr["confirmed"]]
    msg = {"t": round(t, 1), "source": src.name, "region": region, "radars": [], "tracks": [], "aircraft": [],
           "latency_us": latency, "exam": card}
    for r in radars:
        la, lo, _ = frame.to_lla(r.pos)
        msg["radars"].append({"id": r.id, "lat": float(la), "lon": float(lo), "range": r.max_range})
    if conf:
        lla = np.atleast_2d(np.stack(frame.to_lla(np.array([tr["pos"] for tr in conf])), axis=-1))
        for tr, (la, lo, al) in zip(conf, lla):
            v = tr["vel"]
            msg["tracks"].append({
                "id": tr["id"], "lat": round(float(la), 5), "lon": round(float(lo), 5), "alt": round(float(al)),
                "spd": round(float(np.hypot(v[0], v[1]))), "hdg": round(float(np.degrees(np.arctan2(v[0], v[1])) % 360)),
                "vz": round(float(v[2]), 1), "sigma": round(float(np.sqrt((tr["cov"][0, 0] + tr["cov"][1, 1]) / 2))),
                "mode": ["straight", "left", "right"][int(np.argmax(tr["mu"]))]})
    live = [(icao, c) for icao, c in last_claim.items() if t - c[0] <= 30]
    gaps = nearest_returns([c for _, c in live], conf)
    near_lla = frame.to_lla(np.array([g[1] for g in gaps])) if gaps else None
    for k, (icao, (ct, pos, hdg)) in enumerate(live):
        la, lo, al = frame.to_lla(pos)
        vd = verdicts.get(icao, {"trust": None, "alert": None, "alert_t": None})
        gap = gaps[k][0] if gaps and gaps[k][0] < NEAR_SHOWN else None
        msg["aircraft"].append({"icao": icao, "cs": src.callsigns.get(icao, ""), "lat": round(float(la), 5),
                                "lon": round(float(lo), 5), "alt": round(float(al)), "hdg": hdg,
                                # where radar sees the closest plane, at the moment of this broadcast
                                "gap": None if gap is None else round(float(gap)),
                                "near": None if gap is None else [round(float(near_lla[1][k]), 5), round(float(near_lla[0][k]), 5)],
                                "planted": planted.get(icao),  # answer key: which fakes we planted
                                "test": exam.status(icao) if exam else None,  # active | caught | missed
                                "trust": vd["trust"], "alert": vd["alert"], "bias_m": vd.get("bias_m"),
                                "alert_t": vd["alert_t"] if vd["alert"] else None})
    return json.dumps(msg)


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
    snap = json.loads(Path(path).read_text().splitlines()[0])
    pts = [(s[6], s[5]) for s in snap.get("states") or [] if s[5] is not None and s[6] is not None]
    return float(np.mean([p[0] for p in pts])), float(np.mean([p[1] for p in pts]))


async def run_region(a, rid, want, radars, clients):
    """Run the whole pipeline centred on one region until a viewer asks for another."""
    if a.source == "replay":
        lat, lon = replay_centre(a.file)
        region = {"id": None, "name": "Recording", "lat": lat, "lon": lon}
    else:
        name, lat, lon, _ = REGIONS[rid]
        region = {"id": rid, "name": name, "lat": lat, "lon": lon}
    frame = LocalFrame(lat, lon, 0.0)
    task = None
    seed = a.seed if a.seed is not None else secrets.randbelow(10**6)  # a fresh exam every run
    if a.source == "sim":
        src = SimSource(seed, a.speed)
    else:
        src = LiveSource(frame, lat, lon, a.interval, a.file if a.source == "replay" else None, a.attacks)
        task = asyncio.create_task(src.run())
    trust, rng, last_claim, planted = TrustEngine(radars), np.random.default_rng(seed), {}, {}
    exam = Exam(trust.covered, np.random.default_rng(seed + 1), src.callsigns) if a.source == "sim" or a.attacks else None
    card = None
    print(f"watching {region['name']}" + (f", exam seed {seed} (rerun it with --seed {seed})" if exam else ""))
    nxt = {r.id: r.phase for r in radars}
    try:
        with TrackerProcess(radars) as tp:
            while a.source == "replay" or want["region"] == rid:
                r = min(radars, key=lambda r: nxt[r.id])
                t = nxt[r.id]
                nxt[r.id] += r.period
                await asyncio.sleep(max(0.0, (t - src.now()) / getattr(src, "speed", 1.0)))
                dets, _ = r.scan(src.truth(t), rng)
                tracks, us = tp.scan(r.id, t, dets)
                claims = src.claims_until(t)
                if exam:
                    claims = exam.apply(claims, t)
                remember(claims, last_claim, planted)
                trust.process(claims, tracks)
                v = trust.verdicts()
                if exam:
                    card = dict(exam.score(t, v), seed=seed)
                if clients:
                    broadcast(clients, frame_msg(t, frame, radars, tracks, v, src, us, last_claim, planted, region, exam, card))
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
    ap.add_argument("--port", type=int, default=8000, help="page port; the live feed uses port + 1")
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 inside a container; keep the default otherwise")
    a = ap.parse_args()
    load_env()
    if a.source == "replay" and not a.file:
        ap.error("--source replay needs --file")

    radars, clients = default_radars(), set()
    # shortcut: one region for everyone connected (any viewer's pick moves all), fine for a single-user demo
    want, world = {"region": a.region}, {"msg": None}
    hello = json.dumps({"regions": [{"id": k, "name": n, "area": ar} for k, (n, _, _, ar) in REGIONS.items()]
                        if a.source != "replay" else []})

    async def handler(ws):
        clients.add(ws)
        try:
            await ws.send(hello)
            if world["msg"]:
                await ws.send(world["msg"])
            async for m in ws:
                try:
                    rid = json.loads(m).get("region")
                except (ValueError, AttributeError):
                    continue
                if rid in REGIONS:  # only known hubs: the browser never picks coordinates
                    want["region"] = rid
        finally:
            clients.discard(ws)

    serve_static(a.host, a.port)
    asyncio.create_task(prune_forever())
    if a.source == "live" and os.environ.get("OPENSKY_CLIENT_ID"):
        asyncio.create_task(world_forever(clients, world))
    elif a.source == "live":
        print("world dots off: add OPENSKY_CLIENT_ID/SECRET to .env")
    async with serve(handler, a.host, a.port + 1):
        print(f"open http://localhost:{a.port}   (source: {a.source})")
        while True:
            await run_region(a, want["region"], want, radars, clients)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
