"""Simulated surveillance radars and the bridge to the C++ tracker process."""
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

TRACKER_EXE = Path(__file__).resolve().parent.parent / "bin" / ("tracker.exe" if os.name == "nt" else "tracker")


@dataclass
class Radar:
    id: int
    pos: np.ndarray              # ENU metres
    period: float = 5.0          # rotation period (s)
    phase: float = 0.0
    sr: float = 50.0             # range noise (m)
    saz: float = np.radians(0.12)
    sel: float = np.radians(0.25)
    max_range: float = 200e3
    pd: float = 0.9              # probability of detecting an aircraft in coverage
    clutter: float = 3.0         # mean false detections per scan

    def sensor_line(self):
        x, y, z = self.pos
        return f"S {self.id} {x} {y} {z} {self.sr} {self.saz} {self.sel} {self.max_range}\n"

    def polar(self, p):
        d = np.atleast_2d(p) - self.pos
        rho = np.hypot(d[:, 0], d[:, 1])
        return np.stack([np.linalg.norm(d, axis=1), np.arctan2(d[:, 1], d[:, 0]), np.arctan2(d[:, 2], rho)], axis=1)

    def to_enu(self, z):
        r, az, el = z[:, 0], z[:, 1], z[:, 2]
        return self.pos + np.stack([r * np.cos(el) * np.cos(az), r * np.cos(el) * np.sin(az), r * np.sin(el)], axis=1)

    def scan(self, truth_pos, rng):
        """Detections (N,3) [range, az, el] and, per detection, the truth index (-1 = clutter)."""
        dets, src = [], []
        if len(truth_pos):
            z = self.polar(truth_pos)
            seen = (z[:, 0] < self.max_range) & (rng.random(len(z)) < self.pd)
            noise = rng.normal(0, 1, (len(z), 3)) * [self.sr, self.saz, self.sel]
            dets.append((z + noise)[seen])
            src.append(np.flatnonzero(seen))
        k = rng.poisson(self.clutter)
        dets.append(np.stack([rng.uniform(5e3, self.max_range, k), rng.uniform(-np.pi, np.pi, k),
                              rng.uniform(0.0, 0.15, k)], axis=1))
        src.append(np.full(k, -1))
        return np.concatenate(dets), np.concatenate(src)


def scan_schedule(radars, duration):
    """All (time, radar) scan events in time order."""
    ev = [(r.phase + k * r.period, r) for r in radars for k in range(int((duration - r.phase) / r.period) + 1)]
    return sorted(ev, key=lambda e: (e[0], e[1].id))


class TrackerProcess:
    """Runs bin/tracker.exe and exchanges one scan at a time over stdin/stdout."""

    def __init__(self, radars, exe=TRACKER_EXE):
        if not Path(exe).exists():
            raise FileNotFoundError(f"{exe} not found - run .\\build.ps1 first")
        self.p = subprocess.Popen([str(exe)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        self.p.stdin.write("".join(r.sensor_line() for r in radars))

    def scan(self, radar_id, t, dets):
        self.p.stdin.write("".join(f"D {r:.3f} {a:.7f} {e:.7f}\n" for r, a, e in dets) + f"E {radar_id} {t:.3f}\n")
        self.p.stdin.flush()
        rows = []
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("tracker process exited unexpectedly")
            if line[0] == "F":
                break
            rows.append(line[2:])
        # One numeric parse for the whole sweep: T t id status x y z vx vy vz pxx pxy pxz pyy pyz pzz mu*4
        v = np.array(" ".join(rows).split(), float).reshape(-1, 19)
        cov = v[:, [9, 10, 11, 10, 12, 13, 11, 13, 14]].reshape(-1, 3, 3)
        return [{"id": int(r[1]), "confirmed": r[2] == 1, "t": float(r[0]), "pos": r[3:6], "vel": r[6:9],
                 "cov": c, "mu": r[15:19]} for r, c in zip(v, cov)], int(line.split()[3])

    def close(self):
        if self.p.poll() is None:
            self.p.stdin.write("Q\n")
            self.p.stdin.close()
            self.p.wait(timeout=5)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
