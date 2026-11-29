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
| Position error, raw radar → tracked | 617 m → **137 m** (4.5× better) |
| Visible aircraft held by a confirmed track | **99.1%** |
| Tracker latency per radar scan | mean **0.8 ms**, p99 2.0 ms |
| Time to confirm a new aircraft | 4.1 s |

| Spoof detection | |
|---|---|
| Ghost aircraft detected | **15/15**, median 35 s |
| Drag-off (1–5 km) position spoofs | **15/15**, median 32 s after onset |
| Cloned identities | **10/10**, median 7 s |
| False alarms on genuine aircraft | 6/175 (3.4%) |
| Attack type classified correctly | 39/40 |

**Where drag-off detection breaks** (`py/drift_test.py --runs 5`, 10 attacked aircraft per setting):

| Fixed lie (claimed vs real position) | Caught | | Steady slide | Caught | Lie size when caught (median) |
|---|---|---|---|---|---|
| 50 m | 0/10 | | 1 m/s | 10/10 | 206 m after 206 s |
| 100 m | 0/10 | | 2 m/s | 10/10 | 199 m after 99 s |
| 150 m | 10/10, median 97 s | | 5 m/s | 10/10 | 273 m after 55 s |
| 200 m | 10/10, median 27 s | | 10 m/s | 10/10 | 397 m after 40 s |
| 500 m | 10/10, median 23 s | | 50 m/s | 10/10 | 1297 m after 26 s |

A lie under ~100–150 m hides inside the tracker's own position error (137 m), so it is never
caught; any slide, however slow, is caught once it grows past ~200 m. These sweeps plant only
drag-offs (no ghosts or clones) and saw 0/270 false alarms; the mixed-attack run above is the
honest false-alarm figure.

## How it works
- **`core/imm.hpp`** — IMM filter mixing constant-velocity and ±2.9°/s coordinated-turn models,
  EKF update on (range, azimuth, elevation), Joseph-form covariance update.
- **`core/assign.hpp`** — Hungarian algorithm; per-track dummy "miss" columns make it a gated GNN.
- **`core/tracker.hpp`** — chi-square gating, coverage-aware misses, M-of-N confirmation,
  duplicate-track merging across radars.
- **`py/trust.py`** — per-identity sequential likelihood-ratio test: H0 "a radar track is where
  you claim" (d² ~ χ²₃) vs H1 "any match is coincidence"; plus a kinematic teleport check.
  Claims outside radar coverage are *unverifiable*, never penalised.
- **`py/scenario.py`, `py/radar.py`** — realistic traffic, attacks with ground-truth labels, radar noise model.

## Run
```powershell
python -m venv .venv; .venv\Scripts\python -m pip install -r requirements.txt   # once
.\build.ps1                                   # compile + C++ tests (needs MSYS2 g++ and Eigen)
.venv\Scripts\python py\test_py.py            # Python tests
.venv\Scripts\python py\evaluate.py --runs 5  # full evaluation -> results/metrics.json
.venv\Scripts\python py\drift_test.py --runs 5  # where drag-off detection breaks -> results/drift.json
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
the server re-centres the whole pipeline. `?region=`, `?view=alerts` and `?sel=<icao>` are kept in the URL.

- **Live mode** polls [adsb.fi](https://adsb.fi) open data every 5 s (their limit is 1 request per
  second; personal, non-commercial use, credit shown on the page) and falls back to OpenSky if it
  fails (put `OPENSKY_CLIENT_ID` / `OPENSKY_CLIENT_SECRET` in `.env`, see `.env.example`, for 4,000 credits a day). Only the hub being
  watched is fetched, so more hubs cost no extra requests. Every snapshot is recorded to `recordings/`;
  `live_*` recordings older than 24 h are deleted automatically (rename one to keep it).
- **`--attacks`** plants a ghost aircraft (after 60 s) and a drag-off spoof on a real aircraft
  (after 90 s) into the broadcast stream; the simulated radars still see only the real traffic.

## Limitations (honest)
- Radars are simulated; flat-scan timing, no terrain masking or radar horizon.
- Detects spoofing only against independent sensors. Simulated radar derived from real ADS-B
  cannot catch *real* spoofing — on live data only the kinematic checks apply.
- Aircraft in the simulator appear and vanish mid-air, which inflates the false-track count.
