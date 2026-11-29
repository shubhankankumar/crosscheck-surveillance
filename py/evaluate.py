"""End-to-end Monte Carlo evaluation: traffic -> radars -> C++ tracker -> trust engine.

    .venv\\Scripts\\python py\\evaluate.py [--runs 5] [--aircraft 40]

Prints tracking + spoof-detection metrics and writes results/metrics.json.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from radar import Radar, TrackerProcess, scan_schedule
from scenario import make_scenario
from trust import TrustEngine

MATCH_DIST = 3e3  # a confirmed track within 3 km of truth counts as tracking it


def default_radars():
    # Three sites on a triangle; staggered rotation periods like a real netted air picture.
    sites = [(-70e3, -40e3), (70e3, -40e3), (0, 80e3)]
    return [Radar(i + 1, np.array([x, y, 30.0]), period=4.0 + i, phase=0.7 * i) for i, (x, y) in enumerate(sites)]


def run(seed, n_aircraft, duration):
    rng = np.random.default_rng(1000 + seed)
    sc = make_scenario(n_aircraft=n_aircraft, duration=duration, seed=seed)
    radars = default_radars()
    trust = TrustEngine(radars)
    pos_err, vel_err, raw_err, latency = [], [], [], []
    false_tracks = visible = matched_n = 0
    id_of, switches, first_seen, first_track = {}, 0, {}, {}
    ci = 0

    with TrackerProcess(radars) as tp:
        for t, r in scan_schedule(radars, duration):
            truth_idx = [i for i, ac in enumerate(sc.truth) if ac.at(t) is not None]
            truth_pos = np.array([sc.truth[i].at(t) for i in truth_idx]).reshape(-1, 3)
            dets, src = r.scan(truth_pos, rng)
            real = src >= 0
            raw_err += list(np.linalg.norm(r.to_enu(dets[real]) - truth_pos[src[real]], axis=1))
            tracks, us = tp.scan(r.id, t, dets)
            latency.append(us)

            # Score confirmed tracks against truth inside this radar's coverage.
            conf = [tr for tr in tracks if tr["confirmed"]]
            inside = [k for k in range(len(truth_idx)) if np.linalg.norm(truth_pos[k] - r.pos) < r.max_range]
            for k in inside:
                first_seen.setdefault(truth_idx[k], t)
            visible += len(inside)
            if inside and conf:
                D = np.array([[np.linalg.norm(tr["pos"] - truth_pos[k]) for tr in conf] for k in inside])
                rows, cols = linear_sum_assignment(D)
                used = set()
                for a, b in zip(rows, cols):
                    if D[a, b] > MATCH_DIST:
                        continue
                    k, tr = inside[a], conf[b]
                    used.add(b)
                    matched_n += 1
                    ac = sc.truth[truth_idx[k]]
                    pos_err.append(D[a, b])
                    vel_err.append(np.linalg.norm(tr["vel"] - ac.vel[min(int(t - ac.t[0]), len(ac.t) - 1)]))
                    first_track.setdefault(truth_idx[k], t)
                    if id_of.get(truth_idx[k], tr["id"]) != tr["id"]:
                        switches += 1
                    id_of[truth_idx[k]] = tr["id"]
                # Unmatched confirmed tracks near this radar's coverage are false (or lost) tracks.
                false_tracks += sum(1 for b, tr in enumerate(conf) if b not in used
                                    and np.linalg.norm(tr["pos"] - r.pos) < r.max_range * 0.9)

            batch = []
            while ci < len(sc.claims) and sc.claims[ci].t <= t:
                batch.append(sc.claims[ci])
                ci += 1
            trust.process(batch, tracks)

    # Spoof detection scoring, per broadcast identity.
    v = trust.verdicts()
    det = {"ghost": [], "offset": [], "clone": []}
    ttd = {"ghost": [], "offset": [], "clone": []}
    typed_ok = []
    genuine_alerts = genuine_n = 0
    for icao, verdict in v.items():
        if icao in sc.attacks:
            kind, onset = sc.attacks[icao]
            hit = verdict["alert_t"] is not None and verdict["alert_t"] >= onset - 1
            det[kind].append(hit)
            if hit:
                ttd[kind].append(verdict["alert_t"] - onset)
                typed_ok.append(verdict["alert"] == kind)
        else:
            genuine_n += 1
            genuine_alerts += verdict["alert_t"] is not None

    return {
        "raw_rmse": float(np.sqrt(np.mean(np.square(raw_err)))),
        "pos_rmse": float(np.sqrt(np.mean(np.square(pos_err)))),
        "vel_rmse": float(np.sqrt(np.mean(np.square(vel_err)))),
        "coverage": matched_n / max(visible, 1),
        "false_tracks_per_scan": false_tracks / len(latency),
        "id_switches_per_aircraft": switches / max(len(id_of), 1),
        "time_to_confirm_s": float(np.mean([first_track[i] - first_seen[i] for i in first_track])),
        "latency_mean_us": float(np.mean(latency)), "latency_p99_us": float(np.percentile(latency, 99)),
        "detect": {k: (sum(x), len(x)) for k, x in det.items()},
        "ttd": {k: x for k, x in ttd.items()},
        "type_correct": (sum(typed_ok), len(typed_ok)),
        "false_alarms": (genuine_alerts, genuine_n),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--aircraft", type=int, default=40)
    ap.add_argument("--duration", type=float, default=900.0)
    a = ap.parse_args()
    results = [run(s, a.aircraft, a.duration) for s in range(a.runs)]

    mean = lambda k: float(np.mean([r[k] for r in results]))
    tot = lambda f: tuple(int(x) for x in np.sum([f(r) for r in results], axis=0))
    summary = {k: mean(k) for k in ["raw_rmse", "pos_rmse", "vel_rmse", "coverage", "false_tracks_per_scan",
                                    "id_switches_per_aircraft", "time_to_confirm_s",
                                    "latency_mean_us", "latency_p99_us"]}
    summary["detect"] = {k: tot(lambda r: r["detect"][k]) for k in ["ghost", "offset", "clone"]}
    summary["ttd_median_s"] = {k: float(np.median(sum((r["ttd"][k] for r in results), [])) )
                               if any(r["ttd"][k] for r in results) else None for k in ["ghost", "offset", "clone"]}
    summary["type_correct"] = tot(lambda r: r["type_correct"])
    summary["false_alarms"] = tot(lambda r: r["false_alarms"])

    s = summary
    print(f"\n=== {a.runs} runs x {a.aircraft} aircraft x {a.duration:.0f} s, 3 radars ===")
    print("TRACKING")
    print(f"  position error (RMSE)   raw radar {s['raw_rmse']:.0f} m  ->  tracked {s['pos_rmse']:.0f} m "
          f"({s['raw_rmse'] / s['pos_rmse']:.1f}x better)")
    print(f"  velocity error (RMSE)   {s['vel_rmse']:.1f} m/s")
    print(f"  coverage                {100 * s['coverage']:.1f}% of visible aircraft held by a confirmed track")
    print(f"  false tracks            {s['false_tracks_per_scan']:.2f} per scan")
    print(f"  ID switches             {s['id_switches_per_aircraft']:.3f} per aircraft")
    print(f"  time to confirm         {s['time_to_confirm_s']:.1f} s")
    print(f"  tracker latency         mean {s['latency_mean_us']:.0f} us, p99 {s['latency_p99_us']:.0f} us per scan")
    print("SPOOF DETECTION")
    for k in ["ghost", "offset", "clone"]:
        h, n = s["detect"][k]
        t = s["ttd_median_s"][k]
        print(f"  {k:<7} detected {h}/{n}" + (f", median time-to-detect {t:.0f} s" if t is not None else ""))
    fa, gn = s["false_alarms"]
    print(f"  false alarms on genuine aircraft: {fa}/{gn} ({100 * fa / max(gn, 1):.1f}%)")
    tc, tn = s["type_correct"]
    print(f"  attack type classified correctly: {tc}/{tn}")

    out = Path(__file__).resolve().parent.parent / "results"
    out.mkdir(exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
