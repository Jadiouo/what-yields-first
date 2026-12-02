"""A5 experiments: distributed CBF safety filter -> results/a5/.

(a) rendezvous with and without the filter (GIFs)
(b) swap places on a circle with the filter (GIF; nominal = go to the antipodal slot,
    velocity rotated 0.9 rad to avoid the symmetric-deadlock jam)
(c) N in {5,10,20,50} x seeds: min distance, violations, infeasible rate, QP time
(d) L1 preview: CONTINUOUS message delay tau in {0, 5, ..., 400} ms (comm.DelayChannel), M0 vs
    M1, with synchronous and with unsynchronised (random) control phases

All initial conditions come from an explicit seed (seeds 0..4 for (c), 0..19 for (d)); the
seed is in every filename and table. (d) uses a pool of 4 processes.

Setup common to all runs: d_safe = 0.5 m, v_max = 1 m/s, physics step dt_sim = 1 ms, control
period T_c = 0.05 s, gamma = 1 (gamma*T_c = 0.05 <= 1, the between-control-instants
condition, see controllers/cbf.py), disk graph of radius 4 m rebuilt at every event. Starts
are rejection-sampled so every pair begins >= 1.5 d_safe apart: the filter preserves
safety, it cannot repair an already-colliding start.

Safety is reported as PENETRATION DEPTH max(0, d_safe - segment minimum distance) on the
dt_sim trajectory and the run-level flag "substantive violation" = penetration > 1 cm
(2% of d_safe); the strict >1e-9 m flag is not used (it saturates, see the project plan).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from mrdc.comm import DelayChannel, IdealChannel
from mrdc.controllers.base import Controller
from mrdc.controllers.cbf import M0, M1, SafetyFilter
from mrdc.controllers.consensus import ConsensusController
from mrdc.graph import disk_graph
from mrdc.metrics import safety_report, wilson
from mrdc.sim import Simulation, channel_probe
from mrdc.viz import save_gif

OUT = Path(__file__).resolve().parents[1] / "results" / "a5"
D_SAFE, V_MAX, T_C, GAMMA, RADIUS = 0.5, 1.0, 0.05, 1.0, 4.0
DT_SIM = 0.001
RV_GAIN = 0.5  # consensus gain; eps = gain*T_c*N stays < 2 even for a complete graph of 50


# ----------------------------------------------------------------------------- setup
def separated_start(n: int, size: float, seed: int, min_sep: float) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pts: list[np.ndarray] = []
    while len(pts) < n:
        c = rng.uniform(0.0, size, 2)
        if all(np.linalg.norm(c - q) >= min_sep for q in pts):
            pts.append(c)
    return np.array(pts)


class GoTo(Controller):
    """Nominal go-to-goal u = k R(swirl) (goal_i - x_i); goals are static mission config.

    ``swirl`` rotates the commanded velocity by a fixed angle (all robots the same way,
    "pass on the right"). Without it a symmetric swap is a textbook CBF deadlock: every
    robot is pulled straight at the centre, the QP holds them at d_safe on a ring, and
    nothing is violated but nobody arrives. Safe, but a useless demo.
    """

    def __init__(self, goals, k=1.5, swirl=0.0):
        self.goals, self.k = np.asarray(goals, float), k
        c, s = np.cos(swirl), np.sin(swirl)
        self.rot = np.array([[c, -s], [s, c]])

    def compute(self, self_id, self_state, neighbor_msgs, t):
        return self.k * self.rot @ (self.goals[self_id] - self_state)


def make_sim(x0, nominal_factory, cbf=True, channel=None, mitigation=None, fallback="slack",
             phase=None, seed=0):
    def ctrl(i):
        nom = nominal_factory(i)
        if not cbf:
            return nom
        return SafetyFilter(nom, D_SAFE, V_MAX, gamma=GAMMA,
                            mitigation=mitigation or M0(), fallback=fallback)

    return Simulation(x0, ctrl, lambda p: disk_graph(p, RADIUS), channel=channel or IdealChannel(),
                      dt_sim=DT_SIM, control_period=T_C, phase=phase, v_max=V_MAX, seed=seed)


def filter_stats(sim):
    f = [c for c in sim.controllers if isinstance(c, SafetyFilter)]
    solves = sum(c.stats.n_solves for c in f)
    infeas = sum(c.stats.n_infeasible for c in f)
    times = np.concatenate([c.stats.solve_times for c in f]) if f else np.zeros(0)
    return solves, infeas, times


def rendezvous(n, seed, cbf=True, steps=600, **kw):
    x0 = separated_start(n, 1.5 * np.sqrt(n) + 1.0, seed, 1.5 * D_SAFE)
    sim = make_sim(x0, lambda i: ConsensusController(RV_GAIN), cbf=cbf, seed=seed, **kw)
    return sim, sim.run(steps)


def swap_circle(n, radius=3.0, jitter=0.0, seed=0):
    """Start on a circle (optionally jittered by +-jitter m, seeded), goal = antipodal slot."""
    a = 2 * np.pi * np.arange(n) / n
    x0 = radius * np.stack([np.cos(a), np.sin(a)], 1)
    x0 = x0 + np.random.default_rng(seed).uniform(-jitter, jitter, x0.shape)
    b = a + np.pi
    return x0, radius * np.stack([np.cos(b), np.sin(b)], 1)


# ----------------------------------------------------------------------- (a) and (b)
def part_ab():
    n, seed = 12, 0
    for cbf in (False, True):
        sim, traj = rendezvous(n, seed, cbf=cbf, steps=500)
        rep = safety_report(traj.states, D_SAFE)
        tag = "cbf" if cbf else "nocbf"
        print(f"(a) rendezvous N={n} seed={seed} {tag}: min dist {rep['min_distance']:.3f} m, "
              f"violations {rep['n_violations']}")
        save_gif(traj, OUT / f"a5a_rendezvous_{tag}_N{n}_seed{seed}.gif", stride=4 * traj.control_stride,
                 title=f"rendezvous {'+CBF' if cbf else 'no CBF'} (seed {seed})")
    n = 8
    x0, goals = swap_circle(n)
    sim = make_sim(x0, lambda i: GoTo(goals, swirl=0.9), cbf=True)
    traj = sim.run(500)
    rep = safety_report(traj.states, D_SAFE)
    err = np.linalg.norm(traj.states[-1] - goals, axis=1)
    print(f"(b) circle swap N={n} (deterministic, no seed): min dist {rep['min_distance']:.3f} m, "
          f"violations {rep['n_violations']}, final goal error max {err.max():.3f} m "
          f"(reached: {(err < 0.1).sum()}/{n})")
    save_gif(traj, OUT / f"a5b_swap_circle_cbf_N{n}.gif", stride=4 * traj.control_stride, title="circle swap + CBF")
    sim0 = make_sim(x0, lambda i: GoTo(goals, swirl=0.9), cbf=False)
    rep0 = safety_report(sim0.run(500).states, D_SAFE)
    print(f"(b) same swap WITHOUT CBF: min dist {rep0['min_distance']:.3f} m, "
          f"violations {rep0['n_violations']}")


# ------------------------------------------------------------------------------- (c)
def part_c(seeds=range(5)):
    rows = []
    for n in (5, 10, 20, 50):
        mins, viol, runs_viol, base_viol, base_min = [], 0, 0, 0, []
        solves = infeas = 0
        times = []
        for seed in seeds:
            sim, traj = rendezvous(n, seed, cbf=True)
            rep = safety_report(traj.states, D_SAFE)
            mins.append(rep["min_distance"])
            viol += rep["n_violations"]
            runs_viol += rep["violated"]
            s, f, tt = filter_stats(sim)
            solves += s
            infeas += f
            times.append(tt)
            _, tr0 = rendezvous(n, seed, cbf=False)
            r0 = safety_report(tr0.states, D_SAFE)
            base_viol += r0["violated"]
            base_min.append(r0["min_distance"])
        t = np.concatenate(times) * 1e3
        rows.append((n, len(list(seeds)), min(mins), np.median(mins), viol, runs_viol,
                     infeas / solves, t.mean(), np.percentile(t, 95), min(base_min), base_viol))
    head = ("| N | seeds | min dist (min) [m] | min dist (median) [m] | violations | runs w/ violation "
            "| infeasible rate | QP mean [ms] | QP p95 [ms] | no-CBF min dist [m] | no-CBF runs w/ violation |")
    lines = [head, "|" + "---|" * 11]
    for r in rows:
        lines.append(f"| {r[0]} | {r[1]} | {r[2]:.4f} | {r[3]:.4f} | {r[4]} | {r[5]}/{r[1]} | "
                     f"{r[6]:.2e} | {r[7]:.3f} | {r[8]:.3f} | {r[9]:.3f} | {r[10]}/{r[1]} |")
    table = "\n".join(lines)
    print("\n(c) rendezvous + CBF (M0, ideal channel), d_safe=0.5, seeds " +
          f"{list(seeds)}, 600 steps\n" + table)
    (OUT / "a5c_table.md").write_text(table + "\n")


# ------------------------------------------------------------------------------- (d)
TAUS_MS = (0, 5, 10, 20, 35, 50, 100, 200, 400)  # message delay tau [ms], continuous
D_SEEDS = 20
D_STEPS = 400  # control periods = 20 s
_AGE: dict = {}


def age_quantile(make_channel, phased: bool, q=0.99, n=12, duration=20.0, warmup=1.0, seed=12345):
    """tau_hat for M1: q-quantile of the information age (t - stamp) a receiver actually holds.

    What a designer would read off a measurement of the channel, INCLUDING the wait for the
    receiver's own next control instant (which is why it is not just tau: with synchronous
    clocks every tau in (0, T_c] gives age T_c; with random phases the age is tau + U(0, T_c)).
    Measured on ``n`` robots with a complete graph (phases 0, or fixed-seed uniform random),
    ``duration`` s, after ``warmup`` s (the start-up handshake message of age ~t is not
    steady state); cached per configuration.
    """
    ph = np.random.default_rng(seed).uniform(0.0, T_C, n) if phased else np.zeros(n)
    probe = channel_probe(make_channel(), n, duration, T_C, phase=ph, seed=seed)
    ages = [t - m.stamp for t, _, box in probe if t > warmup for m in box]
    return float(np.quantile(ages, q)) if ages else 0.0


def d_scenario(scen, seed, ch, mit, phase):
    if scen.startswith("rendezvous"):
        return rendezvous(10, seed, channel=ch, mitigation=mit, steps=D_STEPS, phase=phase)
    x0, goals = swap_circle(8, jitter=0.3, seed=seed)
    sim = make_sim(x0, lambda i: GoTo(goals, swirl=0.6), channel=ch, mitigation=mit, phase=phase, seed=seed)
    return sim, sim.run(D_STEPS)


def d_one(task):
    scen, phased, tau_ms, name, seed = task
    tau = tau_ms / 1000.0
    # prime_initial: all robots know each other's t=0 state (start-up handshake); without it
    # nobody is a neighbour until the first message arrives (hazard measured in a6 `handshake`)
    mk = lambda: DelayChannel(tau, prime_initial=True)
    key = (phased, tau_ms)
    if name == "M1" and key not in _AGE:
        _AGE[key] = age_quantile(mk, phased)
    tau_hat = _AGE.get(key, 0.0) if name == "M1" else 0.0
    mit = M0() if name == "M0" else M1(V_MAX, tau_hat)
    sim, traj = d_scenario(scen, seed, mk(), mit, "random" if phased else None)
    rep = safety_report(traj.states, D_SAFE)
    s, f, _ = filter_stats(sim)
    return dict(scenario=scen, phases="random" if phased else "sync", tau_ms=tau_ms, method=name, seed=seed,
                tau_hat=tau_hat, substantive=rep["substantive_violation"], pen_max=rep["penetration_max"],
                n_subst_pairs=rep["n_substantive_pairs"], n_pen_pairs=len(rep["penetration_pairs"]),
                strict=rep["violated"], min_dist=rep["min_distance"], infeasible=f / s)


def part_d(seeds=range(D_SEEDS), procs=4):
    from multiprocessing import Pool

    import pandas as pd

    seeds = list(seeds)
    tasks = [(scen, phased, tau, name, sd)
             for scen in ("rendezvous N=10", "circle swap N=8") for phased in (False, True)
             for tau in TAUS_MS for name in ("M0", "M1") if not (name == "M1" and tau == 0)
             for sd in seeds]
    with Pool(procs) as p:
        df = pd.DataFrame(p.map(d_one, tasks, chunksize=8))
    df.to_csv(OUT / "a5d_runs.csv", index=False)
    lines = ["| scenario | clocks | tau [ms] | method | tau_hat (p99 age) [ms] | runs w/ substantive viol. "
             "(pen > 1 cm), Wilson 95% | penetration max: median / p90 / max [mm] | "
             "pairs > 1 cm per run (mean) | infeasible rate |",
             "|" + "---|" * 9]
    for (scen, ph, tau, name), g in df.groupby(["scenario", "phases", "tau_ms", "method"], sort=False):
        k, n = int(g.substantive.sum()), len(g)
        p_, lo, hi = wilson(k, n)
        pm = g.pen_max.values * 1e3
        lines.append(f"| {scen} | {ph} | {tau} | {name} | {g.tau_hat.iloc[0] * 1e3:.0f} | "
                     f"{k}/{n} = {p_:.2f} [{lo:.2f}, {hi:.2f}] | "
                     f"{np.median(pm):.2f} / {np.percentile(pm, 90):.2f} / {pm.max():.1f} | "
                     f"{g.n_subst_pairs.mean():.2f} | {g.infeasible.mean():.2e} |")
    table = "\n".join(lines)
    print(f"\n(d) continuous message delay, {len(seeds)} seeds (0..{max(seeds)}), {D_STEPS} control periods "
          f"(20 s), T_c = 50 ms, dt_sim = 1 ms. Swap: swirl 0.6 rad, seed sets the +-0.3 m start jitter. "
          "tau_hat for M1 = measured p99 information age of the same channel + clocks.\n" + table)
    (OUT / "a5d_table.md").write_text(table + "\n")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    which = sys.argv[1:] or ["ab", "c", "d"]
    if "ab" in which:
        part_ab()
    if "c" in which:
        part_c()
    if "d" in which:
        part_d()
