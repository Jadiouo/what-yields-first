"""Reference cases for the "M0 is bit-for-bit unchanged" test (E5 implementation, docs/e5-additions-draft.md s6).

``run_case(name, make_filter)`` runs a short CBF simulation and returns (states, stats). The reference
(``m0_reference.npz``) was recorded with the code as it was BEFORE any E5 change (commit 583611d) by
``make_m0_reference.py``; tests/test_e5_m0_invariance.py re-runs the same cases and demands ``np.array_equal``
on every trajectory and on the FilterStats counters (n_solves, n_infeasible, n_modified).

Only the pre-E5 API is used here on purpose: this file must run on the old code.
"""
from __future__ import annotations

import numpy as np

from mrdc.comm import AsyncChannel, DelayChannel, IdealChannel, LogNormal, LossChannel, compose
from mrdc.controllers.cbf import SafetyFilter
from mrdc.graph import disk_graph
from mrdc.scenarios import make_scenario
from mrdc.sim import Simulation

# name -> (scenario, n, d_safe, v_max, gamma, t_c, duration, seed, channel kind, filter kwargs)
CASES = {
    "swap_ideal": ("swap", 6, 0.5, 1.0, 5.0, 0.02, 3.0, 1, "ideal", {}),
    "crossing_delay_rand": ("crossing", 8, 0.5, 1.0, 3.0, 0.05, 3.0, 3, "delay", {}),
    "rendezvous_delay_loss": ("rendezvous", 6, 0.5, 1.0, 5.0, 0.02, 3.0, 11, "delay_loss", {}),
    "corridors_async_burst": ("corridors", 9, 0.3, 1.0, 4.0, 0.05, 3.0, 5, "async_burst", {}),
    "swap_sync_zero": ("swap", 6, 0.5, 1.0, 5.0, 0.02, 3.0, 2, "sync0", {}),
    "swap_stop_cubic": ("swap", 6, 0.5, 1.0, 5.0, 0.02, 3.0, 4, "delay", dict(fallback="stop", alpha="cubic")),
    "rendezvous_stale": ("rendezvous", 8, 0.5, 1.0, 5.0, 0.02, 4.0, 13, "stale", {}),
    "single_obstacle": ("single_through", 5, 0.5, 1.0, 5.0, 0.05, 3.0, 6, "delay_loss",
                        dict(obstacles=np.array([[0.0, 2.0, 0.3]]))),
}
AGE0_CASES = ("swap_ideal", "swap_sync_zero")  # channels whose messages are always fresh (age exactly 0)


def _channel(kind: str):
    if kind == "ideal":
        return IdealChannel(), None
    if kind == "sync0":
        return DelayChannel(0.0, prime_initial=True), None
    if kind == "delay":
        return DelayChannel(0.013, prime_initial=True), "random"
    if kind == "stale":  # 0.2 s constant delay: h from old data goes negative -> the slack fallback is exercised
        return DelayChannel(0.2, prime_initial=True), "random"
    if kind == "delay_loss":
        return compose(DelayChannel(LogNormal(0.004, 0.6), prime_initial=True), LossChannel(p=0.1)), "random"
    if kind == "async_burst":
        return compose(AsyncChannel(0.04, spread=0.1, prime_initial=True), LossChannel.bursty(0.1, 4.0)), "random"
    raise ValueError(kind)


def default_filter(sc, i, gamma, v_max, **kw):
    return SafetyFilter(sc.nominal(i), sc.d_safe, v_max, gamma=gamma, **kw)


def run_case(name: str, make_filter=default_filter):
    scen, n, d_safe, v_max, gamma, t_c, dur, seed, kind, kw = CASES[name]
    sc = make_scenario(scen, n, seed, d_safe=d_safe, v_max=v_max)
    ch, phase = _channel(kind)
    filters = []

    def factory(i):
        f = make_filter(sc, i, gamma, v_max, **kw)
        filters.append(f)
        return f

    sim = Simulation(sc.x0, factory, lambda p: disk_graph(p, sc.comm_radius), channel=ch, dt_sim=0.001,
                     control_period=t_c, phase=phase, v_max=v_max, seed=seed)
    traj = sim.run(int(round(dur / t_c)))
    stats = np.array([[f.stats.n_solves, f.stats.n_infeasible, f.stats.n_modified] for f in filters])
    return traj.states, stats
