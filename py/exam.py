"""The exam: random fakes planted into any broadcast stream, and an honest scorecard.

Every 10-minute round plans 3-12 attacks. Kind, start time, victim and how sneaky each one is are
all random, so the detector never sees the same test twice. Attacks only change broadcasts
(claims); the radars keep seeing the truth. The detector is never told what was planted.

  ghost  : a plane that does not exist, flying 0.5-10 km beside a real one
  offset : a real plane's broadcast dragged 50 m-5 km off its true position over 20-180 s
  clone  : a real plane's identity also broadcast 5-60 km away
"""
import numpy as np

from scenario import GPS_SIGMA, Claim

ROUND = 600.0          # s: a new random batch of attacks every round
PER_ROUND = (3, 12)    # attacks per round, inclusive
LIFE = (150.0, 360.0)  # s an attack lasts
LATE = 30.0            # s after an attack ends that a catch still counts
SIZE = {"ghost": (500.0, 10e3), "offset": (50.0, 5e3), "clone": (5e3, 60e3)}  # metres, log-uniform
SETTLE = 30.0          # s a real plane must have been broadcasting before it can be a victim
FORGET = 600.0         # s of silence before a real plane is dropped from the victim list


class Exam:
    def __init__(self, covered, rng, names):
        self.covered, self.rng, self.names = covered, rng, names  # names: icao -> callsign, shared with the source
        self.next_round, self.round = None, 0
        self.queue, self.attacks, self.extra = [], [], []
        self.latest = {}                     # attacked icao -> its newest attack (a live run lasts days: no list scans)
        self.seen = {}                       # real icao -> (first t, last t, last claimed pos)
        self.false, self.checked = set(), set()

    # ---------- planting ----------
    def apply(self, claims, t):
        """Real claims up to time t in; the same claims (some dragged) plus planted ones out."""
        if self.next_round is None:
            self.next_round = t + SETTLE
        if t >= self.next_round:
            self._plan(t)
        out = []
        for c in claims:
            first = self.seen.get(c.icao, (c.t,))[0]
            self.seen[c.icao] = (first, c.t, c.pos)
            for a in self.attacks:
                if a["host"] == c.icao and a["onset"] <= c.t <= a["end"]:
                    self._hit(a, c)
            out.append(c)
        while self.queue and self.queue[0]["start"] <= t:
            a = self.queue.pop(0)
            if t - a["start"] < 120 and not self._start(a, t):
                self.queue.insert(0, a)  # no suitable victim right now: try again on the next sweep
                break
        due = [c for c in self.extra if c.t <= t]
        self.extra = [c for c in self.extra if c.t > t]
        return out + due

    def _plan(self, t):
        self.round += 1
        self.seen = {k: s for k, s in self.seen.items() if t - s[1] < FORGET}
        n = int(self.rng.integers(PER_ROUND[0], PER_ROUND[1] + 1))
        for _ in range(n):
            self.queue.append({"kind": str(self.rng.choice(list(SIZE))), "start": t + self.rng.uniform(10, ROUND - 240)})
        self.queue.sort(key=lambda a: a["start"])
        self.next_round = t + ROUND

    def _start(self, a, t):
        used = {x["host"] for x in self.attacks} | {x["icao"] for x in self.attacks}
        pool = [k for k, (first, last, pos) in self.seen.items()
                if t - last < 15 and t - first > SETTLE and k not in used and k not in self.false and self.covered(pos)]
        if not pool:
            return False
        lo, hi = SIZE[a["kind"]]
        ang = self.rng.uniform(-np.pi, np.pi)
        a.update(host=str(self.rng.choice(pool)), onset=t, end=t + self.rng.uniform(*LIFE),
                 size=float(np.exp(self.rng.uniform(np.log(lo), np.log(hi)))),
                 ramp=self.rng.uniform(20, 180), u=np.array([np.cos(ang), np.sin(ang), 0.0]),
                 status="active", after=None, called=None, id=len(self.attacks) + 1)
        a["icao"] = a["host"]
        if a["kind"] == "ghost":
            a["icao"] = f"F{a['id']:05X}"
            self.names[a["icao"]] = f"GHOST{a['id']:02d}"
        self.attacks.append(a)
        self.latest[a["icao"]] = a
        return True

    def _hit(self, a, c):
        if a["kind"] == "offset":
            c.pos = c.pos + min(1.0, (c.t - a["onset"]) / a["ramp"]) * a["size"] * a["u"]
            c.label, c.onset = "offset", a["onset"]
        else:
            # Ghost: its own stream beside the host. Clone: the host's identity, elsewhere, between its real reports.
            dt = 0.0 if a["kind"] == "ghost" else self.rng.uniform(1.0, 2.5)
            pos = c.pos + a["size"] * a["u"] + self.rng.normal(0, GPS_SIGMA)
            self.extra.append(Claim(c.t + dt, a["icao"], pos, a["kind"], a["onset"]))

    # ---------- marking ----------
    def score(self, t, verdicts):
        """Mark each attack caught or missed, and count false alarms on real planes. Returns the scorecard."""
        for a in self.attacks:
            if a["status"] != "active":
                continue
            v = verdicts.get(a["icao"])
            if v and v["alert"] and v["alert_t"] is not None and v["alert_t"] >= a["onset"]:
                a.update(status="caught", after=v["alert_t"] - a["onset"], called=v["alert"])
            elif t > a["end"] + LATE:
                a["status"] = "missed"
        for icao, v in verdicts.items():
            if icao in self.latest or v["trust"] is None:
                continue
            self.checked.add(icao)
            if v["alert"]:
                self.false.add(icao)
        done = [a for a in self.attacks if a["status"] != "active"]
        caught = [a for a in done if a["status"] == "caught"]
        return {
            "round": self.round, "planted": len(self.attacks), "caught": len(caught),
            "missed": len(done) - len(caught), "active": len(self.attacks) - len(done),
            "median_s": round(float(np.median([a["after"] for a in caught]))) if caught else None,
            "false": len(self.false), "checked": len(self.checked),
            "log": [{"icao": a["icao"], "cs": self.names.get(a["icao"], ""), "kind": a["kind"], "size": round(a["size"]),
                     "status": a["status"], "after": None if a["after"] is None else round(a["after"]),
                     "called": a["called"]} for a in reversed(self.attacks[-12:])],
        }

    def status(self, icao):
        """'active' | 'caught' | 'missed' for an attacked identity, else None."""
        a = self.latest.get(icao)
        return a and a["status"]
