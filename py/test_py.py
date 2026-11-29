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


def test_unverifiable_outside_coverage():
    eng = TrustEngine([Radar(1, np.zeros(3), max_range=100e3)])
    for k in range(20):
        eng.process([Claim(5.0 * k, "FAR", np.array([500e3, 0, 9e3]))], [])
    assert "FAR" not in eng.verdicts() or eng.verdicts()["FAR"] == {"trust": None, "alert": None, "alert_t": None}


def test_adsbfi_converts_to_opensky_units():
    import server
    resp = {"now": 1_000_000, "ac": [
        {"hex": "abc123", "flight": "TEST1 ", "lat": 38.9, "lon": -77.0, "alt_baro": 10000, "alt_geom": 10100,
         "gs": 400, "track": 90.0, "geom_rate": 1000, "seen_pos": 2.0},
        {"hex": "def456", "lat": 38.8, "lon": -77.1, "alt_baro": "ground", "gs": 10, "track": 0, "seen_pos": 1.0},
        {"hex": "nopos", "alt_baro": 30000}]}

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


def test_world_dots_keep_only_airborne_positions():
    from server import world_dots
    st = [["a", "", None, 0, 0, 1.234, 5.678, 9e3, False],   # flying: kept, rounded
          ["b", "", None, 0, 0, 2.0, 3.0, None, True],        # on the ground: dropped
          ["c", "", None, 0, 0, None, None, 9e3, False]]      # no position: dropped
    assert world_dots(st) == [[1.23, 5.68]] and world_dots(None) == []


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


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    print("ALL PYTHON TESTS PASSED")
