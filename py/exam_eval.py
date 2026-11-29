"""Sit many random exams fast: traffic -> radars -> C++ tracker -> trust engine, with exam.py planting fakes.

    .venv\\Scripts\\python py\\exam_eval.py [--runs 10] [--minutes 30] [--seed 0]

Each run is a fresh random exam (3-12 fakes per 10 minutes, random kind, victim, timing and sneakiness).
Prints catches by kind and by size of the lie, and writes results/exam.json.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from evaluate import default_radars
from exam import Exam
from radar import TrackerProcess, scan_schedule
from scenario import make_scenario
from trust import TrustEngine

BANDS = {"ghost": [500, 2e3, 5e3, 10e3], "offset": [50, 100, 150, 300, 1e3, 5e3], "clone": [5e3, 20e3, 60e3]}


def run(seed, minutes):
    duration = minutes * 60.0
    sc = make_scenario(n_aircraft=int(4 * minutes), duration=duration, n_ghost=0, n_offset=0, n_clone=0, seed=seed)
    radars, rng = default_radars(), np.random.default_rng(1000 + seed)
    trust, names, ci = TrustEngine(radars), {}, 0
    exam = Exam(trust.covered, np.random.default_rng(seed + 1), names)
    with TrackerProcess(radars) as tp:
        for t, r in scan_schedule(radars, duration + 60):
            truth = np.array([p for ac in sc.truth if (p := ac.at(t)) is not None]).reshape(-1, 3)
            dets, _ = r.scan(truth, rng)
            tracks, _ = tp.scan(r.id, t, dets)
            batch = []
            while ci < len(sc.claims) and sc.claims[ci].t <= t:
                batch.append(sc.claims[ci])
                ci += 1
            trust.process(exam.apply(batch, t), tracks)
            exam.score(t, trust.verdicts())
    return exam


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--seed", type=int, default=0, help="first seed; run k uses seed + k")
    a = ap.parse_args()
    attacks, false, checked = [], 0, 0
    for k in range(a.runs):
        ex = run(a.seed + k, a.minutes)
        attacks += [x for x in ex.attacks if x["status"] != "active"]
        false, checked = false + len(ex.false), checked + len(ex.checked)
        print(f"run {k + 1}/{a.runs}: {sum(x['status'] == 'caught' for x in ex.attacks)} caught of {len(ex.attacks)}")

    out = {"runs": a.runs, "minutes": a.minutes, "false_alarms": [false, checked], "kinds": {}}
    print(f"\n=== {a.runs} random exams x {a.minutes:.0f} min ===")
    for kind, edges in BANDS.items():
        xs = [x for x in attacks if x["kind"] == kind]
        caught = [x for x in xs if x["status"] == "caught"]
        med = float(np.median([x["after"] for x in caught])) if caught else None
        right = sum(x["called"] == kind for x in caught)
        print(f"{kind:<7} caught {len(caught)}/{len(xs)}" + (f", median {med:.0f} s, type named right {right}/{len(caught)}" if caught else ""))
        bands = []
        for lo, hi in zip(edges, edges[1:]):
            b = [x for x in xs if lo <= x["size"] < hi]
            c = sum(x["status"] == "caught" for x in b)
            bands.append({"from_m": lo, "to_m": hi, "caught": c, "of": len(b)})
            if b:
                print(f"    {lo / 1e3:>5.2f}-{hi / 1e3:<5.2f} km off: {c}/{len(b)}")
        out["kinds"][kind] = {"caught": len(caught), "of": len(xs), "median_s": med, "type_right": right, "bands": bands}
    print(f"false alarms: {false} of {checked} real planes checked ({100 * false / max(checked, 1):.1f}%)")
    path = Path(__file__).resolve().parent.parent / "results"
    path.mkdir(exist_ok=True)
    (path / "exam.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
