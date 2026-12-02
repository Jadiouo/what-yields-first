"""Generate tests/data/legacy_golden.npz: trajectories of the PRE-multirate simulator.

Run ONCE at commit e450c43 (single-dt simulator, quantised delays). The file is checked in;
tests/test_multirate.py replays the same scenarios with the new simulator at
``dt == control_period`` and asserts bit-for-bit equal states and actions.  This script is
kept for provenance only: it cannot reproduce the numbers on the new code base (it can, by
construction, if the test passes; that is the point).

Scenarios use only grid-aligned parameters (delays/phases/periods that are multiples of dt):
for those the old and the new time model coincide. (Random draws are bit-identical only
when all robots publish together: the old model drew a full (N, N) block every step, the new
one draws one (N, m) block per publication event, which differs as soon as an AsyncChannel
makes the senders publish at different times, so no random channel is composed with Async.)  Off-grid values are exactly what
changed (the old model rounded them up to the grid).
"""
import sys
from pathlib import Path

import numpy as np

from mrdc.comm import (AsyncChannel, DelayChannel, IdealChannel, LogNormal, LossChannel,
                       ReplayChannel, compose, marginal_channel)
from mrdc.controllers.cbf import M0, M1, SafetyFilter
from mrdc.controllers.consensus import ConsensusController
from mrdc.graph import disk_graph
from mrdc.sim import Simulation, random_positions
from mrdc.trace import Trace

DT = 0.05
N = 8
STEPS = 120


def make_trace(T=130, n=N, seed=0):
    rng = np.random.default_rng(seed)
    m = rng.integers(0, 3, size=(T, n, n)).astype(float) * DT
    m = m + rng.random((T, n, n)) * DT * (rng.random((T, n, n)) < 0.3)  # some off-grid delays
    m[rng.random((T, n, n)) < 0.1] = np.nan
    return Trace(m, period_s=DT)


def scenarios():
    tr = make_trace()
    ph = np.arange(N) % 4 * DT
    return {
        "ideal": lambda: IdealChannel(),
        "delay_2": lambda: DelayChannel(2 * DT, prime_initial=True),
        "delay_sub": lambda: DelayChannel(0.4 * DT),
        "delay_lognormal": lambda: DelayChannel(LogNormal(0.04, 0.9)),
        "loss": lambda: LossChannel(0.25, prime_initial=True),
        "burst": lambda: LossChannel.bursty(0.3, 6.0),
        "async_grid": lambda: AsyncChannel(3 * DT, phase=ph, prime_initial=True),
        "compose": lambda: compose(DelayChannel(LogNormal(0.05, 0.8)), LossChannel(0.2)),
        "compose_async": lambda: compose(DelayChannel(2 * DT), AsyncChannel(2 * DT, phase=ph)),
        "replay": lambda: ReplayChannel(tr, end="error", prime_initial=True),
        "marginal": lambda: marginal_channel(tr, N, prime_initial=True),
        "arrival_policy": lambda: DelayChannel(LogNormal(0.06, 1.0), reorder="arrival"),
    }


def run(name, channel, cbf, seed=3):
    x0 = random_positions(N, 3.0, seed=11)
    if cbf:
        mit = (lambda: M1(1.0, 2 * DT)) if cbf == "M1" else (lambda: M0())
        mk = lambda i: SafetyFilter(ConsensusController(0.5), 0.5, 1.0, gamma=1.0, mitigation=mit())
    else:
        mk = lambda i: ConsensusController(0.5)
    sim = Simulation(x0, mk, lambda p: disk_graph(p, 2.5), channel=channel(), dt=DT, v_max=1.0, seed=seed)
    return sim.run(STEPS)


if __name__ == "__main__":
    out = {}
    for name, ch in scenarios().items():
        for cbf in (False, "M0"):
            tr = run(name, ch, cbf)
            out[f"{name}|{cbf}|states"] = tr.states
            out[f"{name}|{cbf}|actions"] = tr.actions
    np.savez_compressed(Path(__file__).parent / "legacy_golden.npz", **out)
    print(len(out) // 2, "scenarios written")
