"""ADS-B trust engine: does each aircraft's broadcast agree with independent radar tracks?

Per aircraft identity (ICAO) we run a sequential Bayesian test (Wald SPRT style):
  H0 genuine : a radar track sits where the aircraft claims to be,
               normalised distance d^2 ~ chi-square(3)
  H1 spoofed : any match is coincidental, d^2 ~ uniform inside the gate
Each verifiable claim adds its log-likelihood ratio to a running score; the
score maps to a trust probability. Claims outside radar coverage are
"unverifiable" and leave the score untouched.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import chi2

ADSB_COV = np.diag([30.0, 30.0, 60.0]) ** 2   # claim noise assumed by the test (m^2)
GATE = chi2.ppf(0.999, 3)                     # 16.27
P_MATCH_GENUINE, P_MATCH_SPOOF = 0.90, 0.30  # chance a claim finds a track under H0 / H1
LLR_MISS = np.log((1 - P_MATCH_GENUINE) / (1 - P_MATCH_SPOOF))
LLR_TELEPORT = -4.0                           # claim stream jumps faster than any airliner
MAX_SPEED = 450.0                             # m/s, well above civil ground speeds
PRIOR = np.log(0.9 / 0.1)                     # most traffic is honest
SCORE_LIM = 8.0                               # bounded score so an aircraft can recover
ALERT_BELOW = 0.2                             # trust probability that raises an alert
GRACE = 25.0                                  # s after entering coverage before misses count
NEAR_TRACK = 15e3                             # unclaimed track this close => "offset", else "ghost"


def llr_match(d2):
    h0 = P_MATCH_GENUINE * chi2.pdf(d2, 3) / chi2.cdf(GATE, 3)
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
    alert_t: float = np.nan  # first time an alert was raised
    history: list = field(default_factory=list)

    @property
    def trust(self):
        return 1 / (1 + np.exp(-self.score))


class TrustEngine:
    def __init__(self, radars):
        self.radars = radars
        self.ids = {}
        self.owned = {}  # track id -> last time a trusted identity matched it

    def covered(self, p):
        return any(np.linalg.norm(p - r.pos) < r.max_range * 0.95 for r in self.radars)

    def process(self, claims, tracks):
        """claims: list of scenario.Claim (any icao, recent); tracks: latest tracker output."""
        conf = [tr for tr in tracks if tr["confirmed"]]
        cov_ok = [c for c in claims if self.covered(c.pos)]
        for c in claims:
            self._kinematics(c)

        # One-to-one claim<->track assignment, so a ghost cannot borrow a real aircraft's track.
        d2 = np.full((len(cov_ok), len(conf)), 1e6)
        for i, c in enumerate(cov_ok):
            for j, tr in enumerate(conf):
                dt = c.t - tr["t"]
                pred = tr["pos"] + tr["vel"] * dt
                S = tr["cov"] + ADSB_COV + np.eye(3) * (15.0 * dt) ** 2  # coasting uncertainty
                diff = c.pos - pred
                d2[i, j] = diff @ np.linalg.solve(S, diff)
        matched = {}
        if d2.size:
            for i, j in zip(*linear_sum_assignment(np.minimum(d2, 1e6))):
                if d2[i, j] < GATE:
                    matched[i] = (d2[i, j], j)

        for i, c in enumerate(cov_ok):
            st = self.ids.setdefault(c.icao, Identity())
            if np.isnan(st.first_covered):
                st.first_covered = c.t
            if i in matched:
                st.score += llr_match(matched[i][0])
                if st.trust > 0.5:
                    self.owned[conf[matched[i][1]]["id"]] = c.t
            elif c.t - st.first_covered > GRACE:
                st.score += LLR_MISS
            st.score = float(np.clip(st.score, -SCORE_LIM, SCORE_LIM))
            if st.trust < ALERT_BELOW:
                if np.isnan(st.alert_t):
                    st.alert_t = c.t
                if st.teleports >= 2:
                    st.kind = "clone"
                else:
                    # A track no trusted broadcast has claimed for 30 s is an aircraft without a voice.
                    near = [np.linalg.norm(c.pos[:2] - tr["pos"][:2]) for tr in conf
                            if c.t - self.owned.get(tr["id"], -np.inf) > 30.0]
                    st.kind = "offset" if near and min(near) < NEAR_TRACK else "ghost"
            elif st.trust > 0.5:
                st.kind = ""
            st.history.append((c.t, st.trust))

    def _kinematics(self, c):
        st = self.ids.setdefault(c.icao, Identity())
        if st.last_pos is not None and c.t - st.last_t > 0.2:
            if np.linalg.norm(c.pos - st.last_pos) / (c.t - st.last_t) > MAX_SPEED:
                st.teleports += 1
                st.score = float(np.clip(st.score + LLR_TELEPORT, -SCORE_LIM, SCORE_LIM))
        st.last_pos, st.last_t = c.pos, c.t

    def verdicts(self):
        # Never inside radar cover = never checked: no score, not the honest-traffic prior.
        return {icao: {"trust": None if np.isnan(s.first_covered) else round(s.trust, 3), "alert": s.kind or None,
                       "alert_t": None if np.isnan(s.alert_t) else s.alert_t}
                for icao, s in self.ids.items()}
