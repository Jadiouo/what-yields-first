"""E4 shared code: turn one L2 (ROS 2) run into a compact trace file, and rebuild it as L1 channels.

No rclpy. Used by e4_run.py (on the second machine, extracts the trace right after each run), e4_replay.py (on the main machine, L1
replays) and tests/test_e4_lib.py.

From one L2 run directory we keep (``trace_l2.npz``):
  delay_s   (T, N, N) transport delay [t, src, dst] in s, NaN = sent but never received.
            Index t = round((send time - t0) / T_c) of the sender's own message (docs/trace-format.md);
            an index at which a sender sent nothing (a skipped period) repeats the previous one.
  ages_s    every information age A = tick_start - stamp actually used by a controller (all links pooled)
  phases    the run's random control phases [s]
  cfg_json  the run's config.json (scenario, d_safe, v_max, T_c, gamma, seed, ...)

Replay levels (the experiment plan E4; every level re-runs the SAME controller in L1 with the same scenario seed):
  R0  synchronous clocks; at every use the age is drawn i.i.d. from the run's pooled measured age
      marginal (AgeChannel "iid" with an empirical instead of a uniform distribution).
  R1  R0 plus the structure: the run's own random phases (-> a_ij + a_ji ~ T_c by construction) and every
      directed link's own measured delay marginal and loss rate, drawn i.i.d. in time (marginal_channel).
  R2  same phases, but every link's measured delay / loss replayed in time order (ReplayChannel).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from a5f_robustness import AgeChannel  # noqa: E402
from mrdc.comm import ReplayChannel, marginal_channel  # noqa: E402
from mrdc.controllers.base import Controller  # noqa: E402
from mrdc.messages import NeighborMsg  # noqa: E402
from mrdc.trace import Trace  # noqa: E402

NS = 1e9
LEVELS = ("R0", "R1", "R2")
QS = (5, 25, 50, 75, 95, 99)
AGE_FROM_S = 0.5  # ages before this (start-up hello messages, first ticks) are not part of the marginal


# ------------------------------------------------------------------------- L2 run -> trace
def extract(run: dict, e0) -> dict:
    """``run`` = e0_analyze.load_run(...); ``e0`` = the e0_analyze module (for age_table)."""
    cfg, robots = run["cfg"], run["robots"]
    n, tc, t0 = cfg["n"], cfg["t_c"], cfg["t0_ns"]
    tc_ns = tc * NS
    T = int(np.ceil(cfg["duration"] / tc)) + 2
    delay = np.full((T, n, n), np.nan)
    sent = np.zeros((T, n), bool)
    lut = {}  # sender -> seq -> trace index
    for j, r in robots.items():
        pub = r["pub"][r["pub"][:, 0] >= 0]  # drop the two start-up hellos
        idx = np.rint((pub[:, 2] - t0) / tc_ns).astype(int)
        seq = pub[:, 0].astype(int)
        table = np.full(seq.max() + 1, -1)
        table[seq] = idx
        lut[j] = table
        ok = (idx >= 0) & (idx < T)
        sent[idx[ok], j] = True
    for i, r in robots.items():  # receiver i
        rc = r["recv"]  # j, seq, stamp, send, recv
        rc = rc[rc[:, 1] >= 0]
        for j in robots:
            if j == i:
                continue
            m = rc[rc[:, 0] == j]
            m = m[m[:, 1] < len(lut[j])]
            seq = m[:, 1].astype(int)
            idx = lut[j][seq]
            ok = (idx >= 0) & (idx < T)
            delay[idx[ok], j, i] = np.maximum((m[ok, 4] - m[ok, 3]) / NS, 0.0)
    for j in range(n):  # a skipped period is not a loss: repeat the neighbouring index
        if not sent[:, j].any():
            continue
        f = int(np.argmax(sent[:, j]))
        delay[:f, j, :] = delay[f, j, :]
        for t in range(f + 1, T):
            if not sent[t, j]:
                delay[t, j, :] = delay[t - 1, j, :]
    for i in range(n):
        delay[:, i, i] = np.nan
    pub_of = {i: r["pub"] for i, r in robots.items()}
    lo = t0 + AGE_FROM_S * NS
    ages = []
    for i, r in robots.items():
        u = r["use"]
        u = u[u[:, 6] >= lo]
        ages.append(e0.age_table(u, pub_of, i)["A"])
    ages = np.concatenate(ages)
    return dict(delay_s=delay.astype(np.float32), ages_s=ages.astype(np.float32),
                phases=np.asarray(cfg["phases"], float), cfg_json=json.dumps(cfg))


def save_trace(path, tr: dict) -> None:
    np.savez_compressed(path, **tr)


def load_trace(path) -> dict:
    z = np.load(path)
    out = {k: z[k] for k in z.files if k != "cfg_json"}
    out["cfg"] = json.loads(str(z["cfg_json"]))
    return out


# ------------------------------------------------------------------------------ channels
class EmpiricalAgeChannel(AgeChannel):
    """R0: like AgeChannel("iid") but every use draws its age from a measured sample."""

    def __init__(self, pool, period):
        super().__init__("iid", period)
        self.pool = np.asarray(pool, float)

    def receive(self, t, receivers, adjacency, states, u_prev):
        self._record(t, states)
        out = []
        for i in receivers:
            ages = self.rng.choice(self.pool, self.n)
            box = []
            for j in np.flatnonzero(adjacency[i]):
                if j == i:
                    continue
                a = min(float(ages[j]), t)
                box.append(NeighborMsg(id=int(j), state=self._pos(t - a)[j].copy(), u_prev=np.zeros(2), stamp=t - a))
            out.append(box)
        return out


def level_channel(level: str, tr: dict):
    """-> (channel, phase argument of Simulation) for R0 / R1 / R2 built from ``extract``'s output."""
    cfg = tr["cfg"]
    if level == "R0":
        return EmpiricalAgeChannel(tr["ages_s"], cfg["t_c"]), None
    trace = Trace(tr["delay_s"].astype(float), cfg["t_c"])
    if level == "R1":
        return marginal_channel(trace, cfg["n"], prime_initial=True), tr["phases"]
    if level == "R2":
        return ReplayChannel(trace, end="hold", prime_initial=True), tr["phases"]
    raise ValueError(level)


class AgeRec(Controller):
    """Transparent wrapper recording every neighbour age t - stamp after AGE_FROM_S."""

    def __init__(self, inner: Controller, store: list):
        self.inner, self.store = inner, store

    def compute(self, self_id, self_state, neighbor_msgs, t):
        if neighbor_msgs and t >= AGE_FROM_S:
            self.store.extend(t - m.stamp for m in neighbor_msgs)
        return self.inner.compute(self_id, self_state, neighbor_msgs, t)

    def reset(self):
        self.inner.reset()


def age_quantiles(ages) -> dict:
    a = np.asarray(ages, float)
    a = a[np.isfinite(a)]
    d = {f"age_q{q}": float(np.percentile(a, q)) if len(a) else float("nan") for q in QS}
    d["age_mean"] = float(a.mean()) if len(a) else float("nan")
    return d
