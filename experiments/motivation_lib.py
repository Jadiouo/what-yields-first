"""Motivation experiment, shared code: platforms, age levels, one run.

No rclpy, no change to src/mrdc: every channel here is a composition of src/mrdc/comm.py parts, plus one
experiment-local channel (RoamingLoss, per-robot burst outages) defined below.

Geometry: d_safe = 2 r_body + margin. A run "intrudes" when pen_max = d_safe - min distance > 0 and
"collides" (physical contact, not recoverable) when the centre distance fell below 2 r_body, i.e.
pen_max > margin. Both are read from the same trajectory, so the margin can be re-chosen after the fact.
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mrdc.comm import DelayChannel, GilbertElliott, LinkChannel, LogNormal, LossChannel, compose  # noqa: E402
from mrdc.controllers.base import Controller  # noqa: E402
from mrdc.graph import disk_graph  # noqa: E402
from mrdc.metrics import safety_report  # noqa: E402
from mrdc.scenarios import make_scenario  # noqa: E402
from mrdc.sim import Simulation  # noqa: E402

N = 10
DT_SIM = 0.001
SCENS = ("crossing", "swap", "corridors", "rendezvous", "single_through")


# --------------------------------------------------------------------------------- platforms
# Sources and the assumption flags for these platform parameters are listed in the paper (Section 2 and Table 1).
PLATFORMS = {
    # r_body: circumscribed radius of a 0.9 x 0.6 m footprint (MiR100 datasheet) = 0.54 m.
    # margin 0.22 m: ASSUMPTION (a planner clearance), chosen so that d_safe is a round 1.3 m.
    "amr": dict(r_body=0.54, margin=0.22, v_max=1.5, t_c_ms=50),
    # r_body 0.07 m: ASSUMPTION (Crazyflie 2.1 is 92 mm motor-to-motor, plus propeller guard margin).
    # margin 0.16 m: ASSUMPTION (airflow / tracking-error clearance), d_safe = 0.30 m.
    "drone": dict(r_body=0.07, margin=0.16, v_max=3.0, t_c_ms=20),
}
for _p in PLATFORMS.values():
    _p["d_safe"] = round(2 * _p["r_body"] + _p["margin"], 6)
    # gamma matched dimensionlessly to E2 (gamma=5 at d_safe 0.5 m, v_max 1 m/s  ->  gamma*d/v = 2.5)
    _p["gamma"] = 2.5 * _p["v_max"] / _p["d_safe"]


# ----------------------------------------------------------------------------------- channels
class RoamingLoss(LinkChannel):
    """Per-ROBOT burst outage (Wi-Fi roaming / interference): while robot r is in an outage it neither
    sends nor receives. Two-state chain per robot, advanced once per message that robot publishes
    (src/mrdc GilbertElliott.from_mean gives the chain). Unlike LossChannel(burst=...), whose chain is per
    directed link, one outage here silences every link of that robot at once, which is what a handover does."""

    SALT = 7

    def __init__(self, outage_frac: float, mean_outage_s: float, period_s: float, **kw):
        super().__init__(**kw)
        self.ge = GilbertElliott.from_mean(outage_frac, max(1.0, mean_outage_s / period_s))

    def _init_part(self, n, rng):
        self._bad = rng.random(n) < self.ge.stationary_bad

    def hook_lost(self, k, t, senders=None):
        S = np.arange(self._n) if senders is None else np.asarray(senders)
        u = self.rng.random(len(S))
        self._bad[S] = np.where(self._bad[S], u >= self.ge.p_bg, u < self.ge.p_gb)
        return self._bad[:, None] | self._bad[S][None, :]


# E3 single-host transport (N=10, RELIABLE): p99 transport 2.6-3.2 ms -> median 1 ms, sigma 0.5 (p99 3.2 ms).
ROS2_LOCAL = lambda: LogNormal(median=0.001, sigma=0.5)
# Wi-Fi one-way delay on top: median 3.5 ms is an ASSUMPTION; sigma 0.9 puts p99.9 at ~56 ms, anchored on the
# 63 ms p99.9 of the Aalborg thesis (baseline Wi-Fi 6 under background traffic).
WIFI_DELAY = lambda: LogNormal(median=0.0035, sigma=0.9)
WIFI_LOSS = 0.01  # ASSUMPTION: 1 % Bernoulli
ROAM_FRAC, ROAM_MEAN_S = 0.02, 0.3  # ASSUMPTION frac; 300 ms mean outage inside the 200-500 ms of the task brief

LEVELS = ("ideal", "ros2", "wifi", "roam")


def make_channel(level: str, t_c: float):
    """-> (channel, Simulation phase argument)."""
    if level == "ideal":
        return DelayChannel(0.0, prime_initial=True), None  # synchronous, zero delay -> age 0
    if level == "ros2":
        return DelayChannel(ROS2_LOCAL(), prime_initial=True), "random"
    parts = [DelayChannel(_Sum(ROS2_LOCAL(), WIFI_DELAY()), prime_initial=True), LossChannel(p=WIFI_LOSS)]
    if level == "wifi":
        return compose(*parts), "random"
    if level == "roam":
        return compose(*parts, RoamingLoss(ROAM_FRAC, ROAM_MEAN_S, t_c)), "random"
    if level.startswith("tau"):  # constant extra delay for the threshold sweep, e.g. "tau100" (ms)
        return DelayChannel(float(level[3:]) / 1000, prime_initial=True), "random"
    raise ValueError(level)


class _Sum:
    def __init__(self, *d):
        self.d = d

    def sample(self, rng, shape, cols=None):
        return sum(x.sample(rng, shape, cols) for x in self.d)


class AgeMeter(Controller):
    """Transparent wrapper recording t - stamp of every neighbour message used (after 0.5 s)."""

    def __init__(self, inner, store):
        self.inner, self.store = inner, store

    def compute(self, self_id, self_state, neighbor_msgs, t):
        if neighbor_msgs and t >= 0.5:
            self.store.extend(t - m.stamp for m in neighbor_msgs)
        return self.inner.compute(self_id, self_state, neighbor_msgs, t)

    def reset(self):
        self.inner.reset()


def build(platform, scen, level, seed, gamma_mult=1.0, v_mult=1.0, n=N):
    p = PLATFORMS[platform]
    v = p["v_max"] * v_mult
    sc = make_scenario(scen, n, seed, d_safe=p["d_safe"], v_max=v)
    t_c = p["t_c_ms"] / 1000
    ages = []
    ch, phase = make_channel(level, t_c)
    gamma = p["gamma"] * gamma_mult
    sim = Simulation(sc.x0, lambda i: AgeMeter(sc.controller(i, gamma), ages),
                     lambda q: disk_graph(q, sc.comm_radius), channel=ch, dt_sim=DT_SIM,
                     control_period=t_c, phase=phase, v_max=sc.v_max, seed=seed)
    return sim, sc, ages, t_c


def run_one(task):
    """task = (platform, scen, level, seed, gamma_mult, v_mult)"""
    platform, scen, level, seed, gm, vm = task
    sim, sc, ages, t_c = build(platform, scen, level, seed, gm, vm)
    p = PLATFORMS[platform]
    traj = sim.run(int(round(sc.duration / t_c)))
    rep = safety_report(traj.states, p["d_safe"])
    pen, dmin = rep["penetration_max"], rep["min_distance"]
    a = np.asarray(ages) if ages else np.array([np.nan])
    return dict(platform=platform, scenario=scen, level=level, seed=seed, gamma_mult=gm, v_mult=vm,
                pen_max=pen, min_dist=dmin, collide=bool(dmin < 2 * p["r_body"] - 1e-9),
                age_mean=float(np.nanmean(a)), age_p99=float(np.nanpercentile(a, 99)), age_max=float(np.nanmax(a)))
