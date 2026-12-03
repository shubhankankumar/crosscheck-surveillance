# Multi-Sensor Air Surveillance with ADS-B Spoof Detection

Aircraft broadcast their own positions (ADS-B), unauthenticated. This system does not trust
those broadcasts: it builds independent tracks from (simulated) radar detections and flags
aircraft whose claims disagree — ghost aircraft, drag-off position spoofing, and cloned identities.

```
traffic + attacks ─► claims (ADS-B) ─────────────────────────────┐
        │                                                         ▼
        └─► 3 simulated radars ─► C++ tracker ─► tracks ─► trust engine ─► TRUST / ALERT(type)
            (noise, misses,       IMM-EKF + Hungarian            (sequential Bayesian test)
             clutter)             + M-of-N track management
```

## Measured results
5 Monte Carlo runs × 40 aircraft × 15 min, 3 radars, 3 clutter detections/scan/radar,
`py/evaluate.py --runs 5`:

| Tracking | |
|---|---|
| Position error, raw radar → tracked | 617 m → **139 m** (4.4× better) |
| Visible aircraft held by a confirmed track | **99.1%** |
| Tracker latency per radar scan | mean **0.36 ms**, p99 1.3 ms |
| Time to confirm a new aircraft | 4.1 s |

| Spoof detection | |
|---|---|
| Ghost aircraft detected | **15/15**, median 35 s |
| Drag-off (1–5 km) position spoofs | **15/15**, median 32 s after onset |
| Cloned identities | **10/10**, median 7 s |
| False alarms on genuine aircraft | **0/175** (was 6/175 before the gating fix below) |
| Attack type classified correctly | 39/40 |

**Where drag-off detection breaks** (`py/drift_test.py --runs 5`, 10 attacked aircraft per setting):

| Fixed lie (claimed vs real position) | Caught | | Steady slide | Caught | Lie size when caught (median) |
|---|---|---|---|---|---|
| 50 m | 0/10 | | 1 m/s | 10/10 | 203 m after 203 s |
| 100 m | 3/10, median 301 s | | 2 m/s | 10/10 | 202 m after 101 s |
| 150 m | **10/10**, median 84 s | | 5 m/s | 10/10 | 276 m after 55 s |
| 200 m | 10/10, median 32 s | | 10 m/s | 10/10 | 414 m after 41 s |
| 500 m | 10/10, median 23 s | | 50 m/s | 10/10 | 1297 m after 26 s |

A single report 100 m off is inside the tracker's own position error (139 m), so the bias test averages
the last 12. It once caught 100% of 100 m lies, but only because the simulated tracker's error averages
away perfectly; on live traffic it does not (see *Live London* below), and the honest test now catches
150 m and up. 0/270 false alarms in these sweeps.

**Random exam** (`py/exam_eval.py --runs 10 --minutes 30`): every 10 minutes 3–12 fakes with random
kind, victim, start time and size of lie, so the detector never sees the same test twice.

| 10 random exams × 30 min | First version | Gating + bias fixes | Now (calibrated on live) |
|---|---|---|---|
| False alarms on real planes | 74/1200 (6.2%) | 12/1200 (1.0%) | **1/1200 (0.1%)** |
| Ghosts (0.5–10 km beside a real plane) | 68/72 | 70/74 | **75/75**, median 35 s |
| Drags (50 m–5 km, ramped over 20–180 s) | 52/72, type named right 1/52 | 58/77, named right 58/58 | 57/78, named right 57/57 |
| — of which under 100 m / 100–150 m | 0/10 / 1/6 | 0/10 / 4/7 | 0/10 / 3/8 |
| Clones (5–60 km away) | 90/91 | 85/88 | 79/81, median 9 s |

Random drags last only 2.5–6 minutes and ramp up first, so the small ones end before the bias test
has a minute of steady lean to average: the fixed-lie sweep above is the best case, this is the hard one.

**Two fixes found by measuring failures, not by tuning:**
1. *Gate before assigning.* The one-to-one claim↔track assignment minimised total distance over
   all pairs, including hopeless ones; a plane without a confirmed track could "borrow" a neighbour's
   track 20 km away and push the honest owner (30 m off) out. Out-of-gate pairs now all cost the same.
   False alarms 6.2% → 0.8%.
2. *Average the lean.* Noise points a new way each report; a drag always points the same way. The
   mean of the last 12 matched residuals is tested with χ²₂. A broadcast that walks away from its
   *own* radar track is now named a drag, not a ghost.

**Live London: false alarms 19.8% → 1.35%.** The simulation looked fine, but 15 minutes of real London
traffic (no fakes planted, so every alarm is false), replayed with a tracer that explains each alarm,
showed one in five real planes flagged. Four causes, each measured on the same recording:

| Cause found in the data | Fix | False alarms |
|---|---|---|
| — | (published version) | 19.8% |
| Real planes speed up and slow down; simulated ones never do. Far from the radars the track lags them 100–500 m, and the bias test read that steady lag as a drag (it assumed the track's error averages out over a minute; it does not) | Only the GPS noise is divided by 12; half the track's own error is kept, calibrated on live traffic (at a quarter, 2% of honest planes cross) | 14.6% |
| A quarter of London planes (light aircraft, police helicopters) never broadcast a position: receivers compute it by multilateration (MLAT). Not a claim, so nothing to check | Only self-broadcast ADS-B positions are claims (adsb.fi `type`, OpenSky `position_source`) | 13.6% |
| The simulated radars drew each plane flying straight ahead from its last report: 1–2 km wrong after 15 s of a turn onto approach. And live mode judged planes before any radar track had formed (every start and region switch) | The radar picture runs 20 s behind the feed and curves through the reports on both sides (cubic, using each report's velocity); judging starts after a minute of radar | 2.9% |
| Even so, the tracker lags planes that change speed | A fourth IMM model: straight flight with high process noise (q = 20; 2.4% at q = 8) | **1.35%** |

Planes back after a minute of silence also get the entry grace again, as the radar must pick them up anew.

## How it works
- **`core/imm.hpp`** — IMM filter mixing constant-velocity, ±2.9°/s coordinated-turn and changing-speed models,
  EKF update on (range, azimuth, elevation), Joseph-form covariance update.
- **`core/assign.hpp`** — Hungarian algorithm; per-track dummy "miss" columns make it a gated GNN.
- **`core/tracker.hpp`** — chi-square gating, coverage-aware misses, M-of-N confirmation,
  duplicate-track merging across radars.
- **`py/trust.py`** — per-identity sequential likelihood-ratio test: H0 "a radar track is where
  you claim" (d² ~ χ²₃) vs H1 "any match is coincidence"; a bias test on the mean of the last
  12 residuals for small steady drags; plus a kinematic teleport check.
  Claims outside radar coverage are *unverifiable*, never penalised.
- **`py/scenario.py`, `py/radar.py`** — realistic traffic, attacks with ground-truth labels, radar noise model.
- **`py/exam.py`** — the random exam: plants fakes into any broadcast stream (sim or live) and marks
  each one caught or missed; the detector never sees it.

## Run
```powershell
python -m venv .venv; .venv\Scripts\python -m pip install -r requirements.txt   # once
.\build.ps1                                   # compile + C++ tests (needs MSYS2 g++ and Eigen)
.venv\Scripts\python py\test_py.py            # Python tests
.venv\Scripts\python py\evaluate.py --runs 5  # full evaluation -> results/metrics.json
.venv\Scripts\python py\drift_test.py --runs 5  # where drag-off detection breaks -> results/drift.json
.venv\Scripts\python py\exam_eval.py --runs 10  # random exams -> results/exam.json
```

Or with Podman / Docker (builds the tracker on Linux and runs its tests during the build):
```
podman build -t crosscheck .
podman run --rm -p 8000:8000 crosscheck
podman run --rm -p 8000:8000 --env-file .env crosscheck --source live --attacks
```

## Live display (Crosscheck)
```powershell
.venv\Scripts\python py\server.py                                  # simulated traffic + attacks
.venv\Scripts\python py\server.py --source live --attacks          # real aircraft (adsb.fi) + planted fakes
.venv\Scripts\python py\server.py --source replay --file recordings\sample_frankfurt.jsonl --attacks
```
Open http://localhost:8000. A light map (MapLibre, CARTO Positron basemap) shows radar cover,
what radar sees and every aircraft's broadcast position, coloured by verdict: **Verified** (radar
agrees), **Unconfirmed** (out of radar range or not yet matched), **Planted** (fakes we added on
purpose; the detector never sees this answer key) and **False alarm** (a real plane wrongly flagged).
Pick a hub in the top bar (USA: Washington, New York, Atlanta, Chicago, Dallas, Los Angeles; Europe: London, Paris, Amsterdam, Frankfurt);
each viewer gets their own hub (the server runs one pipeline per hub being watched, and stops it 30 s after its last viewer leaves). `?region=`, `?view=alerts` and `?sel=<icao>` are kept in the URL.

- **Live mode** polls [adsb.fi](https://adsb.fi) open data every 5 s (their limit is 1 request per
  second; personal, non-commercial use, credit shown on the page) and falls back to OpenSky if it
  fails (put `OPENSKY_CLIENT_ID` / `OPENSKY_CLIENT_SECRET` in `.env`, see `.env.example`, for 4,000 credits a day). Only the hub being
  watched is fetched; several hubs open at once share adsb.fi's one request per second, so each updates less often. Every snapshot is recorded to `recordings/`;
  `live_*` recordings older than 24 h are deleted automatically (rename one to keep it).
  Only aircraft that broadcast their own position are shown and checked (MLAT positions are not claims).
  The radar picture runs 20 s behind the feed (labelled on the page), and planes are judged after the
  first minute, once radar tracks have formed.
- **`--attacks`** runs the random exam on live data (simulation always runs it): a scorecard
  and a log of every planted fake. The simulated radars still see only the real traffic. Each run
  prints its exam number; `--seed <n>` repeats that exam exactly.
- **Why was this flagged?** Click a plane: the reason in plain words, how far the nearest radar plane
  is (time-aligned), its trust over time, and a dashed line on the map from claim to radar.
- **Rewind** the last 10 minutes: pause, scrub, play; red/yellow marks on the time bar are catches
  and false alarms, and clicking one replays it from 20 s before.
- **World dots** (live mode, OpenSky login): every airborne plane on Earth as a faint dot, refreshed
  every 90 s (4 credits each, fits the 4,000/day budget). Display only, never tracked.

## Hardening and speed
- **Only this page can use the live feed.** The WebSocket checks the browser's `Origin`, so another
  website open in the same browser cannot read the air picture; messages over 4 KB are refused. A script
  can fake an `Origin`, so at most 32 viewers connect, at most 4 from one address, and a viewer's hub
  choice moves only their own picture. The page is served with a Content-Security-Policy, and
  the map library loads only if its hash matches the pinned release (Subresource Integrity).
  Viewing from another machine needs `--host <that address>`, which is then allowed too.
- **Network data is untrusted.** Every aircraft from adsb.fi, OpenSky or a recording is checked
  (numbers, ranges, timestamps) before it reaches the tracker; a malformed one is dropped, not the
  snapshot, and if a scan ever fails the pipeline restarts itself in 2 s instead of the server dying.
- **Upstream politeness is enforced in code:** adsb.fi at most 1 request per 1.1 s and the OpenSky
  fallback at most one per 10 s, however fast regions are switched.
- **Long runs stay flat:** planes silent for 10 minutes are forgotten, in the server and the page.
- **Speed** at 300 aircraft per scan: 569 ms → 47 ms for the whole pipeline (tracker 30 → 6 ms by
  computing each track's gate once per scan, not once per detection; trust engine 505 → 17 ms by
  scoring all claim-track pairs as one array). Results are unchanged: the tracker's output is
  byte-identical and `evaluate.py` reports the same catches, errors and false alarms.

## Limitations (honest)
- Radars are simulated; flat-scan timing, no terrain masking or radar horizon.
- Detects spoofing only against independent sensors. Simulated radar derived from real ADS-B
  cannot catch *real* spoofing — on live data only the kinematic checks apply.
- Aircraft in the simulator appear and vanish mid-air, which inflates the false-track count.
- Drags under ~150 m are rarely caught: they hide inside the radar track's own error, which on live
  traffic does not average out (planes change speed and the track lags them).
- An identity silent for over a minute gets the entry grace again, so a ghost that broadcasts only in
  bursts under 25 s with long gaps would stay "Unconfirmed" rather than flagged.
- Live London still flags about 1.35% of real planes, mostly far out near the edge of radar cover while
  changing speed, plus genuine data glitches (a position that jumps further than any plane can fly).
