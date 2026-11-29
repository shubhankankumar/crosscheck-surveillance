"""Where does drag-off detection break? Two sweeps against the full pipeline (radars -> C++ tracker -> trust).

    .venv\\Scripts\\python py\\drift_test.py [--runs 5]

  drift:  a real aircraft's broadcast slides away from it at a constant speed (m/s), forever.
  offset: the broadcast sits a fixed distance (m) from the real aircraft.

For each setting: share of attacked aircraft caught, median time to catch, and (drift) how far the
lie had grown when caught. Writes results/drift.json.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from evaluate import default_radars
from radar import TrackerProcess, scan_schedule
from scenario import make_scenario
from trust import TrustEngine

DRIFT_RATES = [1, 2, 5, 10, 20, 50]               # m/s
OFFSETS = [50, 100, 150, 200, 300, 500, 1000]     # m
PER_SETTING = 2                                   # attacked aircraft per setting per run
ONSET_AFTER = 60.0                                # s after the aircraft appears


def plant(sc, rng, params, mode):
    """Attack one long-lived aircraft per entry of `params`. Returns {icao: (param, onset)}."""
    long_lived = [ac for ac in sc.truth if ac.t[-1] - ac.t[0] >= 400]
    victims = rng.choice(len(long_lived), len(params), replace=False)
    planted = {}
    for v, param in zip(victims, params):
        ac = long_lived[v]
        onset = ac.t[0] + ONSET_AFTER
        ang = rng.uniform(-np.pi, np.pi)
        u = np.array([np.cos(ang), np.sin(ang), 0.0])
        for c in sc.claims:
            if c.icao == ac.icao and c.t >= onset:
                off = param * (c.t - onset) if mode == "drift" else param
                c.pos = c.pos + off * u
                c.label, c.onset = "offset", onset
        planted[ac.icao] = (param, onset)
    return planted


def simulate(sc, seed, duration):
    rng = np.random.default_rng(1000 + seed)
    radars = default_radars()
    trust, ci = TrustEngine(radars), 0
    with TrackerProcess(radars) as tp:
        for t, r in scan_schedule(radars, duration):
            truth = np.array([p for ac in sc.truth if (p := ac.at(t)) is not None]).reshape(-1, 3)
            dets, _ = r.scan(truth, rng)
            tracks, _ = tp.scan(r.id, t, dets)
            batch = []
            while ci < len(sc.claims) and sc.claims[ci].t <= t:
                batch.append(sc.claims[ci])
                ci += 1
            trust.process(batch, tracks)
    return trust


def sweep(mode, values, runs, duration):
    out = {v: {"caught": 0, "n": 0, "ttd": []} for v in values}
    false_alarms = genuine = 0
    for seed in range(runs):
        sc = make_scenario(n_aircraft=40, duration=duration, n_ghost=0, n_offset=0, n_clone=0, seed=seed)
        rng = np.random.default_rng(5000 + seed)
        planted = plant(sc, rng, [v for v in values for _ in range(PER_SETTING)], mode)
        trust = simulate(sc, seed, duration)
        for icao, st in trust.ids.items():
            if icao in planted:
                param, onset = planted[icao]
                if not any(t >= onset for t, _ in st.history):
                    continue  # left radar cover before the attack began: nothing to judge
                out[param]["n"] += 1
                if not np.isnan(st.alert_t) and st.alert_t >= onset - 1:
                    out[param]["caught"] += 1
                    out[param]["ttd"].append(float(st.alert_t - onset))
            elif st.history:
                genuine += 1
                false_alarms += not np.isnan(st.alert_t)
    return out, (false_alarms, genuine)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--duration", type=float, default=900.0)
    a = ap.parse_args()

    report = {}
    for mode, values, unit in [("drift", DRIFT_RATES, "m/s"), ("offset", OFFSETS, "m")]:
        res, (fa, gn) = sweep(mode, values, a.runs, a.duration)
        print(f"\n=== {mode}: {a.runs} runs x {PER_SETTING} attacked aircraft per setting ===")
        print(f"  {'setting':>10}  {'caught':>8}  {'median time':>12}" + ("  lie size when caught" if mode == "drift" else ""))
        for v in values:
            r = res[v]
            med = float(np.median(r["ttd"])) if r["ttd"] else None
            line = f"  {v:>6} {unit:<3}  {r['caught']:>3}/{r['n']:<4}  " + (f"{med:>10.0f} s" if med is not None else f"{'-':>12}")
            if mode == "drift" and med is not None:
                line += f"  {v * med:>8.0f} m"
            print(line)
            report.setdefault(mode, {})[str(v)] = {"caught": r["caught"], "n": r["n"], "median_ttd_s": med}
        print(f"  false alarms on genuine aircraft: {fa}/{gn} ({100 * fa / max(gn, 1):.1f}%)")
        report[mode]["false_alarms"] = [fa, gn]

    out = Path(__file__).resolve().parent.parent / "results"
    out.mkdir(exist_ok=True)
    (out / "drift.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
