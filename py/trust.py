"""ADS-B trust engine: does each aircraft's broadcast agree with independent radar tracks?

Per aircraft identity (ICAO) we run a sequential Bayesian test (Wald SPRT style):
  H0 genuine : a radar track sits where the aircraft claims to be,
               normalised distance d^2 ~ chi-square(3)
  H1 spoofed : any match is coincidental, d^2 ~ uniform inside the gate
Each verifiable claim adds its log-likelihood ratio to a running score; the
score maps to a trust probability. Claims outside radar coverage are
"unverifiable" and leave the score untouched.
"""
import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

ADSB_COV = np.diag([30.0, 30.0, 60.0]) ** 2   # claim noise assumed by the test (m^2)
GATE = 16.266236196238129                     # chi-square(3) 99.9% point
P_MATCH_GENUINE, P_MATCH_SPOOF = 0.90, 0.30  # chance a claim finds a track under H0 / H1
LLR_MISS = np.log((1 - P_MATCH_GENUINE) / (1 - P_MATCH_SPOOF))
LLR_TELEPORT = -4.0                           # claim stream jumps faster than any airliner
MAX_SPEED = 450.0                             # m/s, well above civil ground speeds
PRIOR = np.log(0.9 / 0.1)                     # most traffic is honest
SCORE_LIM = 8.0                               # bounded score so an aircraft can recover
ALERT_BELOW = 0.2                             # trust probability that raises an alert
GRACE = 25.0                                  # s after entering coverage before misses count
# Silent this long, the radar has lost the plane too (and our simulated radars only see what the feed reports):
# when it speaks again it gets the same grace as a plane entering cover, while the radar picks it up again.
HISTORY_N = 2000                              # trust points kept per identity (~1-3 h of reports)
REACQUIRE = 60.0
NEAR_TRACK = 15e3                             # unclaimed track this close => "offset", else "ghost"
# Bias test: GPS noise points a new way every report, a drag always points the same way. Averaging the last
# BIAS_N matched residuals shrinks the GPS noise and leaves a steady offset standing out. The radar track's own
# error does NOT shrink: it is smoothed over the same minute (and a track lags a plane that speeds up or slows
# down, by 100-500 m far from the radars on live traffic). So the GPS noise is divided by N, the track's is not:
# only BIAS_TRACK of it is assumed to survive the minute's averaging. Calibrated on live traffic, not the sim
# (simulated planes never change speed): at 0.5 no honest plane crossed the gate, at 0.25 2% did.
BIAS_N = 12
BIAS_TRACK = 0.5
BIAS_GATE = 13.8                              # chi-square(2) 99.9% point
LLR_BIAS = -2.5                               # a matched report that sits consistently off counts against


def chi2_3_pdf(x):
    return math.sqrt(x / (2 * math.pi)) * math.exp(-x / 2)


def chi2_3_cdf(x):
    return math.erf(math.sqrt(x / 2)) - math.sqrt(2 * x / math.pi) * math.exp(-x / 2)


def linear_sum_assignment(cost):
    """Min-cost one-to-one pairing (Hungarian, shortest augmenting path); same output as scipy's."""
    cost = np.asarray(cost, float)
    if cost.shape[0] > cost.shape[1]:
        c, r = linear_sum_assignment(cost.T)
        order = np.argsort(r)
        return r[order], c[order]
    n, m = cost.shape
    u, v = np.zeros(n + 1), np.zeros(m + 1)
    p, way = np.zeros(m + 1, int), np.zeros(m + 1, int)  # p[j]: row (1-based) holding column j
    for i in range(1, n + 1):
        p[0], j0 = i, 0
        minv, used = np.full(m + 1, np.inf), np.zeros(m + 1, bool)
        while p[j0]:
            used[j0] = True
            i0 = p[j0]
            cur = cost[i0 - 1] - u[i0] - v[1:]
            free = ~used[1:]
            better = free & (cur < minv[1:])
            minv[1:][better], way[1:][better] = cur[better], j0
            j1 = int(np.argmin(np.where(free, minv[1:], np.inf))) + 1
            delta = minv[j1]
            u[p[used]] += delta
            v[used] -= delta
            minv[1:][free] -= delta
            j0 = j1
        while j0:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
    cols = np.nonzero(p[1:])[0]
    rows = p[1:][cols] - 1
    order = np.argsort(rows)
    return rows[order], cols[order]


def llr_match(d2):
    h0 = P_MATCH_GENUINE * chi2_3_pdf(d2) / chi2_3_cdf(GATE)
    h1 = P_MATCH_SPOOF / GATE
    return float(np.log(max(h0, 1e-300)) - np.log(h1))


@dataclass
class Identity:
    score: float = PRIOR
    first_covered: float = np.nan
    last_pos: np.ndarray = None
    last_t: float = np.nan
    teleports: int = 0
    kind: str = ""          # current alert classification
    res: list = field(default_factory=list)   # last BIAS_N matched (dx, dy, horizontal track+coast cov 2x2)
    bias_d2: float = 0.0                      # chi-square of the mean residual (0 until BIAS_N reports)
    bias_m: float = 0.0                       # size of the mean horizontal residual (m)
    alert_t: float = np.nan  # first time an alert was raised
    history: deque = field(default_factory=lambda: deque(maxlen=HISTORY_N))  # (t, trust); bounded for long flights

    @property
    def trust(self):
        return 1 / (1 + math.exp(-self.score))


class TrustEngine:
    def __init__(self, radars):
        self.radars = radars
        self.ids = {}
        self.owned = {}  # track id -> (last time a trusted identity matched it, that identity)
        self._rpos = np.array([r.pos for r in radars]).reshape(-1, 3)
        self._rlim = np.array([r.max_range * 0.95 for r in radars])

    def covered(self, p):
        """True per point (N,3) inside any radar's cover; a single point (3,) gives one bool."""
        p = np.asarray(p, float)
        inside = (np.linalg.norm(np.atleast_2d(p)[:, None, :] - self._rpos, axis=2) < self._rlim).any(axis=1)
        return bool(inside[0]) if p.ndim == 1 else inside

    def forget(self, before):
        """Drop identities and track ownerships not heard from since `before`, so a long live run stays small."""
        self.ids = {k: s for k, s in self.ids.items() if not s.last_t < before}
        self.owned = {k: o for k, o in self.owned.items() if o[0] >= before}

    def process(self, claims, tracks):
        """claims: list of scenario.Claim (any icao, recent); tracks: latest tracker output."""
        conf = [tr for tr in tracks if tr["confirmed"]]
        cov_ok = [c for c, ok in zip(claims, self.covered([c.pos for c in claims]) if claims else []) if ok]
        for c in claims:
            self._kinematics(c)

        # One-to-one claim<->track assignment, so a ghost cannot borrow a real aircraft's track.
        # Every claim-track pair at once: the normalised distance d2 = diff' S^-1 diff, batched.
        matched = {}
        if cov_ok and conf:
            dt = np.array([c.t for c in cov_ok])[:, None] - np.array([tr["t"] for tr in conf])  # (n, m)
            pred = np.array([tr["pos"] for tr in conf]) + np.array([tr["vel"] for tr in conf]) * dt[..., None]
            diff = np.array([c.pos for c in cov_ok])[:, None, :] - pred                              # (n, m, 3)
            S = (np.array([tr["cov"] for tr in conf]) + ADSB_COV
                 + np.eye(3) * ((15.0 * dt) ** 2)[..., None, None])                                 # coasting uncertainty
            d2 = np.einsum("nmk,nmk->nm", diff, np.linalg.solve(S, diff[..., None])[..., 0])
            # Out-of-gate pairs all cost the same, so a far-off pairing can never push out a real in-gate match.
            # Claims and tracks with no in-gate partner cannot change the in-gate matching: leave them out.
            gate = d2 < GATE
            rows, cols = np.flatnonzero(gate.any(axis=1)), np.flatnonzero(gate.any(axis=0))
            for i, j in zip(*linear_sum_assignment(np.where(gate, d2, 1e6)[np.ix_(rows, cols)])):
                i, j = int(rows[i]), int(cols[j])
                if gate[i, j]:
                    matched[i] = (d2[i, j], j, (*diff[i, j, :2], S[i, j, 0, 0] - ADSB_COV[0, 0], S[i, j, 0, 1], S[i, j, 1, 1] - ADSB_COV[1, 1]))

        for i, c in enumerate(cov_ok):
            st = self.ids.setdefault(c.icao, Identity())
            if math.isnan(st.first_covered):
                st.first_covered = c.t
            if i in matched:
                d2m, j, res = matched[i]
                st.res = (st.res + [res])[-BIAS_N:]
                self._bias(st)
                st.score += LLR_BIAS if st.bias_d2 > BIAS_GATE else llr_match(d2m)
                if st.trust > 0.5:
                    self.owned[conf[j]["id"]] = (c.t, c.icao)
            elif c.t - st.first_covered > GRACE:
                st.score += LLR_MISS
            st.score = float(np.clip(st.score, -SCORE_LIM, SCORE_LIM))
            if st.trust < ALERT_BELOW:
                if math.isnan(st.alert_t):
                    st.alert_t = c.t
                if st.teleports >= 2:
                    st.kind = "clone"
                else:
                    # A track no other trusted broadcast has claimed for 30 s is an aircraft without a voice; if it
                    # was this identity's own track, the broadcast has walked away from its plane: a drag.
                    near = [np.linalg.norm(c.pos[:2] - tr["pos"][:2]) for tr in conf
                            if self.owned.get(tr["id"], (-np.inf, c.icao))[1] == c.icao
                            or c.t - self.owned[tr["id"]][0] > 30.0]
                    st.kind = "offset" if near and min(near) < NEAR_TRACK else "ghost"
            elif st.trust > 0.5:
                st.kind = ""
            st.history.append((c.t, st.trust))

    @staticmethod
    def _bias(st):
        if len(st.res) < BIAS_N:
            return
        # Mean residual m; its covariance C = BIAS_TRACK * mean track cov + GPS cov / N.
        # m' C^-1 m written out for 2x2 (runs per report).
        mx, my, a, b, c = (sum(col) / BIAS_N for col in zip(*st.res))
        a, b, c = a * BIAS_TRACK + ADSB_COV[0, 0] / BIAS_N, b * BIAS_TRACK, c * BIAS_TRACK + ADSB_COV[1, 1] / BIAS_N
        st.bias_d2, st.bias_m = float((c * mx * mx - 2 * b * mx * my + a * my * my) / (a * c - b * b)), math.hypot(mx, my)

    def _kinematics(self, c):
        st = self.ids.setdefault(c.icao, Identity())
        if c.t - st.last_t > REACQUIRE:
            st.first_covered = np.nan  # grace restarts at its next report inside cover
        if st.last_pos is not None and c.t - st.last_t > 0.2:
            if np.linalg.norm(c.pos - st.last_pos) / (c.t - st.last_t) > MAX_SPEED:
                st.teleports += 1
                st.score = float(np.clip(st.score + LLR_TELEPORT, -SCORE_LIM, SCORE_LIM))
        st.last_pos, st.last_t = c.pos, c.t

    def verdicts(self):
        # Never inside radar cover = never checked: no score, not the honest-traffic prior.
        return {icao: {"trust": None if math.isnan(s.first_covered) else round(s.trust, 3), "alert": s.kind or None,
                       "bias_m": round(s.bias_m) if len(s.res) >= BIAS_N else None,
                       "alert_t": None if math.isnan(s.alert_t) else s.alert_t}
                for icao, s in self.ids.items()}
