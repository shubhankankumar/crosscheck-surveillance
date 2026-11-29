"""Synthetic air traffic plus ADS-B spoofing attacks with ground-truth labels.

Truth (what radars see) and claims (what ADS-B broadcasts) are kept separate:
attacks only ever change the claims.
"""
from dataclasses import dataclass, field

import numpy as np

GPS_SIGMA = np.array([15.0, 15.0, 30.0])  # genuine ADS-B position noise (m), barometric alt is worse
CLAIM_PERIOD = 5.0                          # OpenSky-like update interval (s)


@dataclass
class Aircraft:
    icao: str
    t: np.ndarray    # (N,) seconds, 1 s steps
    pos: np.ndarray  # (N, 3) ENU metres
    vel: np.ndarray  # (N, 3) m/s

    def at(self, t):
        """Position at time t, or None if the aircraft does not exist then."""
        if t < self.t[0] or t > self.t[-1]:
            return None
        return np.array([np.interp(t, self.t, self.pos[:, k]) for k in range(3)])


@dataclass
class Claim:
    t: float
    icao: str
    pos: np.ndarray
    label: str = "genuine"   # genuine | ghost | offset | clone
    onset: float = np.inf    # when the attack on this stream starts (for scoring)


@dataclass
class Scenario:
    truth: list
    claims: list
    attacks: dict = field(default_factory=dict)  # icao -> (kind, onset time)


def fly(icao, rng, t0, duration, area):
    """One aircraft: random entry, then a chain of straight / turning / climbing legs."""
    ang = rng.uniform(-np.pi, np.pi)
    start = np.array([np.cos(ang), np.sin(ang)]) * area * rng.uniform(0.6, 1.0)
    hdg = np.arctan2(-start[1], -start[0]) + rng.uniform(-0.6, 0.6)  # roughly inbound
    spd, alt, vz = rng.uniform(110, 250), rng.uniform(2e3, 12e3), 0.0
    n = int(duration)
    pos, vel = [], []
    px, py, pz = start[0], start[1], alt  # plain numbers, not tiny arrays: same arithmetic, several times faster
    while len(pos) < n:
        leg = int(rng.uniform(30, 120))
        kind = rng.choice(["straight", "turn", "climb"], p=[0.55, 0.33, 0.12])
        omega = rng.choice([-1, 1]) * np.radians(rng.uniform(1.5, 3.0)) if kind == "turn" else 0.0
        vz = rng.choice([-1, 1]) * rng.uniform(5, 15) if kind == "climb" else 0.0
        for _ in range(min(leg, n - len(pos))):
            hdg += omega
            if not 1e3 < pz + vz < 13e3:
                vz = 0.0
            vx, vy = spd * np.cos(hdg), spd * np.sin(hdg)
            px, py, pz = px + vx, py + vy, pz + vz
            pos.append((px, py, pz))
            vel.append((vx, vy, vz))
    return Aircraft(icao, t0 + np.arange(n, dtype=float), np.array(pos, float).reshape(-1, 3),
                    np.array(vel, float).reshape(-1, 3))


def broadcasts(ac, rng, label="genuine", onset=np.inf, icao=None):
    """ADS-B claims for a trajectory, with GPS noise and jittered timing."""
    ts, noise, t = [], [], ac.t[0] + rng.uniform(0, CLAIM_PERIOD)
    while t <= ac.t[-1]:  # random draws stay in the original order; positions are then interpolated in one go
        ts.append(t)
        noise.append(rng.normal(0, GPS_SIGMA))
        t += CLAIM_PERIOD + rng.uniform(-0.5, 0.5)
    if not ts:
        return []
    pos = np.stack([np.interp(ts, ac.t, ac.pos[:, k]) for k in range(3)], axis=-1) + noise
    return [Claim(t, icao or ac.icao, p, label, onset) for t, p in zip(ts, pos)]


def make_scenario(n_aircraft=40, duration=900.0, n_ghost=3, n_offset=3, n_clone=2, area=150e3, seed=0):
    rng = np.random.default_rng(seed)
    truth = []
    for i in range(n_aircraft):
        t0 = rng.uniform(0, duration * 0.4)
        truth.append(fly(f"{0xA00000 + i:06X}", rng, t0, rng.uniform(300, duration - t0 + 1), area))

    claims, attacks = [], {}
    victims = rng.choice(len(truth), n_offset + n_clone, replace=False)
    offset_v, clone_v = set(victims[:n_offset]), set(victims[n_offset:])

    for i, ac in enumerate(truth):
        cs = broadcasts(ac, rng)
        if i in offset_v:
            # "Drag-off" spoof: claimed position slides away from the real one over 2 minutes.
            onset = ac.t[0] + rng.uniform(60, max(61, (ac.t[-1] - ac.t[0]) * 0.5))
            dist, ang = rng.uniform(1e3, 5e3), rng.uniform(-np.pi, np.pi)
            for c in cs:
                if c.t >= onset:
                    frac = min(1.0, (c.t - onset) / 120.0)
                    c.pos = c.pos + frac * dist * np.array([np.cos(ang), np.sin(ang), 0])
                    c.label, c.onset = "offset", onset
                else:
                    c.onset = onset  # stream will be attacked; not a false alarm target before onset
            attacks[ac.icao] = ("offset", onset)
        claims += cs
        if i in clone_v:
            # A spoofer re-broadcasts this aircraft's identity along a fake path.
            fake = fly("clone", rng, ac.t[0] + 30, max(120, (ac.t[-1] - ac.t[0]) - 30), area)
            claims += broadcasts(fake, rng, "clone", fake.t[0], icao=ac.icao)
            attacks[ac.icao] = ("clone", fake.t[0])

    for g in range(n_ghost):
        t0 = rng.uniform(0, duration * 0.5)
        ghost = fly(f"{0xB00000 + g:06X}", rng, t0, rng.uniform(300, duration - t0 + 1), area)
        claims += broadcasts(ghost, rng, "ghost", ghost.t[0])
        attacks[ghost.icao] = ("ghost", ghost.t[0])

    claims.sort(key=lambda c: c.t)
    return Scenario(truth, claims, attacks)
