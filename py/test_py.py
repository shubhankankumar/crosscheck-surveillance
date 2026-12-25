"""Self-checks for the Python side. Run: .venv\\Scripts\\python py\\test_py.py"""
import numpy as np

from geo import LocalFrame
from radar import Radar
from scenario import Claim
from trust import TrustEngine


def test_geo_roundtrip():
    f = LocalFrame(28.56, 77.10, 200)  # Delhi
    lat, lon, alt = f.to_lla(f.to_enu(29.1, 77.9, 10_000))
    assert abs(lat - 29.1) < 1e-7 and abs(lon - 77.9) < 1e-7 and abs(alt - 10_000) < 1e-3
    e = f.to_enu(28.56, 77.10 + 1.0, 200)  # 1 deg east at this latitude ~ 97.8 km, below the horizon plane
    assert 97e3 < e[0] < 98.5e3 and e[2] < -500


def track(tid, pos):
    return {"id": tid, "confirmed": True, "t": 0.0, "pos": np.array(pos, float), "vel": np.zeros(3),
            "cov": np.eye(3) * 150.0 ** 2}


def test_trust_genuine_vs_ghost_vs_offset():
    eng = TrustEngine([Radar(1, np.zeros(3))])
    real, offset_real = [50e3, 0, 9e3], [0, 60e3, 9e3]
    for k in range(20):
        t = 5.0 * k
        tracks = [track(1, real), track(2, offset_real)]
        claims = [Claim(t, "GOOD", np.array(real) + 20),                       # agrees with track 1
                  Claim(t, "GHOST", np.array([-80e3, -80e3, 9e3])),           # nothing there
                  Claim(t, "DRAG", np.array(offset_real) + [4e3, 0, 0])]      # real plane is 4 km away
        for c in claims:
            c.t = t
        for tr in tracks:
            tr["t"] = t
        eng.process(claims, tracks)
    v = eng.verdicts()
    assert v["GOOD"]["trust"] > 0.99 and v["GOOD"]["alert"] is None, v["GOOD"]
    assert v["GHOST"]["alert"] == "ghost", v["GHOST"]
    assert v["DRAG"]["alert"] == "offset", v["DRAG"]


def test_ghost_beside_honest_traffic_is_ghost():
    # Regression: a ghost 5 km from an honestly-claimed track was mislabelled "offset".
    eng = TrustEngine([Radar(1, np.zeros(3))])
    real = [40e3, 0, 9e3]
    for k in range(20):
        t = 5.0 * k
        tr = track(1, real)
        tr["t"] = t
        eng.process([Claim(t, "HONEST", np.array(real) + 10)], [tr])          # owner claims it first
        eng.process([Claim(t + 0.5, "GHOST", np.array(real) + [5e3, 0, 0])], [tr])
    v = eng.verdicts()
    assert v["HONEST"]["alert"] is None, v["HONEST"]
    assert v["GHOST"]["alert"] == "ghost", v["GHOST"]


def test_steady_small_offset_is_caught_noise_is_not():
    # A 150 m lean passes every single gate check, but never averages out; random 150 m noise does.
    eng, rng = TrustEngine([Radar(1, np.zeros(3))]), np.random.default_rng(0)
    a, b = [40e3, 0, 9e3], [0, 40e3, 9e3]
    for k in range(40):
        t = 5.0 * k
        trs = [track(1, a), track(2, b)]
        for tr in trs:
            tr["t"], tr["cov"] = t, np.eye(3) * 40.0 ** 2
        eng.process([Claim(t, "NOISY", np.array(a) + rng.normal(0, 60, 3)),
                     Claim(t, "LEAN", np.array(b) + [150, 0, 0] + rng.normal(0, 20, 3))], trs)
    v = eng.verdicts()
    assert v["NOISY"]["alert"] is None and v["NOISY"]["trust"] > 0.9, v["NOISY"]
    assert v["LEAN"]["alert"] == "offset" and 120 < v["LEAN"]["bias_m"] < 180, v["LEAN"]


def test_unverifiable_outside_coverage():
    eng = TrustEngine([Radar(1, np.zeros(3), max_range=100e3)])
    for k in range(20):
        eng.process([Claim(5.0 * k, "FAR", np.array([500e3, 0, 9e3]))], [])
    assert "FAR" not in eng.verdicts() or eng.verdicts()["FAR"] == {"trust": None, "alert": None, "bias_m": None, "alert_t": None}


def test_adsbfi_converts_to_opensky_units():
    import server
    resp = {"now": 1_000_000, "ac": [
        {"hex": "abc123", "flight": "TEST1 ", "lat": 38.9, "lon": -77.0, "alt_baro": 10000, "alt_geom": 10100,
         "gs": 400, "track": 90.0, "geom_rate": 1000, "seen_pos": 2.0},
        {"hex": "def456", "lat": 38.8, "lon": -77.1, "alt_baro": "ground", "gs": 10, "track": 0, "seen_pos": 1.0},
        {"hex": "nopos", "alt_baro": 30000},
        {"hex": "mlat01", "type": "mlat", "lat": 38.7, "lon": -77.2, "alt_baro": 3000, "gs": 90, "track": 10,
         "seen_pos": 1.0}]}  # position worked out by receivers, not broadcast: not a claim

    class R:
        def raise_for_status(self): pass
        def json(self): return resp
    src = server.LiveSource.__new__(server.LiveSource)
    src.lat, src.lon = 38.85, -77.04
    real, server.requests.get = server.requests.get, lambda *a, **k: R()
    try:
        snap = src._fetch_adsbfi()
    finally:
        server.requests.get = real
    air, gnd = snap["states"]
    assert len(snap["states"]) == 2 and snap["time"] == 1000
    assert abs(air[3] - 998.0) < 1e-9 and abs(air[13] - 10100 * 0.3048) < 1e-6
    assert abs(air[9] - 400 * 0.514444) < 1e-6 and abs(air[11] - 5.08) < 1e-6 and air[10] == 90.0
    assert gnd[8] is True and gnd[13] is None


def test_clean_state_rejects_bad_network_data():
    from server import clean_state
    good = ["abc123", "TEST1 ", None, 995.0, 1000, -77.0, 38.9, 3000.0, False, 200.0, 90.0, 1.5, None, 3050.0]
    assert clean_state(good, 1000.0) == ("abc123", "TEST1", 995.0, 38.9, -77.0, 3050.0, 200.0, 90.0, 1.5)
    bad = {5: float("nan"), 6: 91.0, 9: "fast", 10: None, 13: 1e9, 3: 2000.0, 8: True, 1: "X" * 99}
    for k, v in bad.items():
        s = list(good)
        s[k] = v
        r = clean_state(s, 1000.0)
        assert (r is None) != (k == 1) and (k != 1 or len(r[1]) == 16), (k, v)  # a long callsign is cut, not dropped
    assert clean_state(good[:5], 1000.0) is None and clean_state(None, 1000.0) is None
    assert clean_state(good + [None, False, 2], 1000.0) is None and clean_state(good + [None, False, 0], 1000.0)  # 2 = MLAT


def test_grace_restarts_after_long_silence():
    eng = TrustEngine([Radar(1, np.zeros(3))])
    for t in (0.0, 5.0, 40.0):  # in cover, never seen by radar: misses count once the 25 s grace is over
        eng.process([Claim(t, "A", np.array([1e3, 0, 9e3]))], [])
    before = eng.ids["A"].score
    eng.process([Claim(200.0, "A", np.array([1e3, 0, 9e3]))], [])  # back after 160 s of silence
    assert eng.ids["A"].first_covered == 200.0 and eng.ids["A"].score == before


def test_trust_forgets_planes_long_gone():
    eng = TrustEngine([Radar(1, np.zeros(3))])
    eng.process([Claim(0.0, "OLD", np.array([1e3, 0, 9e3])), Claim(500.0, "NEW", np.array([2e3, 0, 9e3]))], [])
    eng.forget(100.0)
    assert set(eng.ids) == {"NEW"}
    assert list(eng.covered(np.array([[0, 0, 9e3], [500e3, 0, 9e3]]))) == [True, False] and eng.covered(np.zeros(3))


def test_remember_heading_and_sticky_answer_key():
    from server import remember
    last, planted = {}, {}
    remember([Claim(0.0, "A", np.array([0.0, 0, 9e3]))], last, planted)
    remember([Claim(5.0, "A", np.array([1000.0, 0, 9e3]), label="offset")], last, planted)  # moved east
    remember([Claim(10.0, "A", np.array([1010.0, 0, 9e3]))], last, planted)                 # jitter only
    assert last["A"][2] == 90 and planted == {"A": "offset"}


def test_prune_deletes_only_old_live_recordings():
    import os, tempfile
    from pathlib import Path
    import server
    with tempfile.TemporaryDirectory() as d:
        rec = Path(d) / "recordings"
        rec.mkdir()
        old, new, sample = rec / "live_old.jsonl", rec / "live_new.jsonl", rec / "sample_x.jsonl"
        for f in (old, new, sample):
            f.write_text("{}")
        os.utime(old, (1000, 1000))
        os.utime(sample, (1000, 1000))
        real, server.ROOT = server.ROOT, Path(d)
        try:
            server.prune_recordings(now=1000 + 25 * 3600)
        finally:
            server.ROOT = real
        assert not old.exists() and new.exists() and sample.exists()


def test_live_recording_rotates_and_a_full_disk_keeps_the_picture():
    import asyncio, contextlib, tempfile
    from pathlib import Path
    import server
    snap = {"time": 1000, "states": [["abc123", "T1", None, 995.0, 1000, -77.0, 38.9, 3000.0, False, 200.0, 90.0, 1.5, None, 3050.0]]}

    async def poll_once(src):
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(src.run(), 0.5)
    with tempfile.TemporaryDirectory() as d:
        real, server.ROOT = server.ROOT, Path(d)
        try:
            src = server.LiveSource(LocalFrame(38.85, -77.04, 0.0), 38.85, -77.04, 60)
            src._fetch = lambda: snap
            first = src.rec
            src._record(snap)
            assert src.rec is first
            src.rec_start -= server.REC_EVERY + 1
            src._record(snap)
            assert first.closed and src.rec is not first and not src.rec.closed
            src.rec.close()  # every write now fails, as on a full disk
            asyncio.run(poll_once(src))
            assert "abc123" in src.state and len(src.pending) == 1
        finally:
            server.ROOT = real


def test_csp_allows_only_the_map_library_the_page_loads():
    import re, server
    page = (server.ROOT / "web" / "index.html").read_text(encoding="utf-8")
    urls = re.findall(r'https://cdn\.jsdelivr\.net/[^"]+', page)
    assert len(urls) == 2 and all(u.startswith(server.MAPLIBRE) for u in urls), urls
    assert server.CSP.count("cdn.jsdelivr.net") == server.CSP.count(server.MAPLIBRE) == 2


def test_world_dots_keep_only_airborne_positions():
    from server import world_dots
    st = [["a", "", None, 0, 0, 1.234, 5.678, 9e3, False],   # flying: kept, rounded
          ["b", "", None, 0, 0, 2.0, 3.0, None, True],        # on the ground: dropped
          ["c", "", None, 0, 0, None, None, 9e3, False],      # no position: dropped
          ["d", "", None, 0, 0, float("nan"), float("inf"), 9e3, False]]  # not a number: dropped (would break JSON)
    assert world_dots(st) == [[1.23, 5.68]] and world_dots(None) == []


def test_client_ip_trusts_only_cloudflare_header_behind_render():
    import os
    from server import client_ip
    h, peer = {"X-Forwarded-For": "6.6.6.6, 9.9.9.9", "CF-Connecting-IP": "9.9.9.9"}, ("10.0.0.1", 5555)
    old = os.environ.pop("RENDER_EXTERNAL_HOSTNAME", None)
    try:
        assert client_ip(h, peer) == "10.0.0.1"  # local run: every header is the visitor's own words
        os.environ["RENDER_EXTERNAL_HOSTNAME"] = "x.onrender.com"
        assert client_ip(h, peer) == "9.9.9.9"  # a faked X-Forwarded-For first entry is ignored
        assert client_ip({"X-Forwarded-For": "6.6.6.6"}, peer) == "?"  # no Cloudflare header: one shared bucket
    finally:
        os.environ.pop("RENDER_EXTERNAL_HOSTNAME", None)
        if old:
            os.environ["RENDER_EXTERNAL_HOSTNAME"] = old


def test_exam_plants_random_fakes_and_marks_honestly():
    from exam import Exam, PER_ROUND, SIZE
    from scenario import Claim
    names = {}
    ex = Exam(lambda p: True, np.random.default_rng(3), names)
    real = {f"R{i}": np.array([i * 1e3, 0.0, 9e3]) for i in range(30)}
    out_all = []
    for k in range(120):  # 10 minutes of 5 s broadcasts
        t = 5.0 * k
        out = ex.apply([Claim(t, ic, p.copy()) for ic, p in real.items()], t)
        assert sum(c.label in ("genuine", "offset") for c in out) == 30  # real planes never dropped
        out_all += out
    assert PER_ROUND[0] <= len(ex.attacks) + len(ex.queue) <= PER_ROUND[1]
    for a in ex.attacks:
        assert SIZE[a["kind"]][0] <= a["size"] <= SIZE[a["kind"]][1]
        if a["kind"] == "offset":
            moved = [np.linalg.norm(c.pos - real[c.icao]) for c in out_all if c.icao == a["host"] and c.label == "offset"]
            assert moved and max(moved) <= a["size"] + 1e-6
        if a["kind"] == "ghost":
            assert names[a["icao"]].startswith("GHOST") and any(c.icao == a["icao"] for c in out_all)
    # Marking: an alert after onset = caught; silence past the end = missed; an alert on a real plane = false alarm.
    a0, a1 = ex.attacks[0], ex.attacks[1]
    v = {a0["icao"]: {"trust": 0.1, "alert": "ghost", "alert_t": a0["onset"] + 12},
         "R29": {"trust": 0.1, "alert": "offset", "alert_t": 5.0}, "R28": {"trust": 0.95, "alert": None, "alert_t": None}}
    v = {k: x for k, x in v.items() if k not in {a["icao"] for a in ex.attacks[1:]}}
    card = ex.score(a1["end"] + 31, v)
    assert ex.status(a0["icao"]) == "caught" and a0["after"] == 12 and ex.status(a1["icao"]) == "missed"
    assert card["caught"] >= 1 and card["missed"] >= 1 and card["planted"] == len(ex.attacks)
    assert ("R29" in ex.false) == ("R29" not in {a["icao"] for a in ex.attacks})
    for ic in real:  # same answer as searching the whole list, newest first
        assert ex.status(ic) == next((a["status"] for a in reversed(ex.attacks) if a["icao"] == ic), None)
    ex.apply([Claim(5000.0, "NEW", np.zeros(3))], 5000.0)  # a new round forgets planes silent for 10 min
    assert set(ex.seen) == {"NEW"}


def test_frame_msg_builds_with_tracks_and_verdicts():
    import json, types
    from evaluate import default_radars
    from geo import LocalFrame
    from server import frame_msg
    tr = {"id": 1, "confirmed": True, "t": 10.0, "pos": np.array([1.2e3, 2e3, 9e3]), "vel": np.array([200.0, 0, 0]),
          "cov": np.eye(3) * 100, "mu": np.array([1.0, 0, 0])}
    src = types.SimpleNamespace(name="Simulation", callsigns={"A": "TEST1"})
    msg = json.loads(frame_msg(10.0, LocalFrame(38.85, -77.04, 0.0), default_radars(), [tr],
                               {"A": {"trust": 0.95, "alert": None, "alert_t": None}}, src, 500,
                               {"A": (9.0, np.array([1e3, 2e3, 9e3]), 90)}, {}, None, None, None))
    a = msg["aircraft"][0]
    assert len(msg["tracks"]) == 1 and a["cs"] == "TEST1" and a["trust"] == 0.95
    assert a["gap"] == 0 and a["near"] is not None  # track moved back 1 s at 200 m/s lands on the claim


def test_drift_plant_moves_only_victim_after_onset():
    from drift_test import plant
    from scenario import make_scenario
    sc = make_scenario(n_aircraft=10, duration=600, n_ghost=0, n_offset=0, n_clone=0, seed=1)
    before = {id(c): c.pos.copy() for c in sc.claims}
    (icao, (rate, onset)), = plant(sc, np.random.default_rng(0), [10], "drift").items()
    for c in sc.claims:
        moved = np.linalg.norm(c.pos - before[id(c)])
        if c.icao == icao and c.t >= onset:
            assert abs(moved - rate * (c.t - onset)) < 1e-6 and c.label == "offset"
        else:
            assert moved == 0 and c.label == "genuine"


def test_assignment_finds_cheapest_pairing():
    from itertools import permutations
    from trust import linear_sum_assignment
    rng = np.random.default_rng(0)
    for n, m in [(1, 1), (3, 3), (2, 5), (5, 2), (4, 4)]:
        C = np.round(rng.random((n, m)) * 9)  # rounding forces ties
        rows, cols = linear_sum_assignment(C)
        best = min(sum(C[i, j] for i, j in zip(range(n), perm)) if n <= m else sum(C[i, j] for j, i in zip(range(m), perm))
                   for perm in permutations(range(max(n, m)), min(n, m)))
        assert len(rows) == min(n, m) and C[rows, cols].sum() == best


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    print("ALL PYTHON TESTS PASSED")
