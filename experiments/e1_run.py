"""E1 production sweep (the experiment plan E1; frozen design in docs/e1-frozen.md) -> results/e1/runs.csv.

Design (decided by the author before the runs):
  * 83 usable cells (gamma grid in results/e1_calib/calib_summary.csv): 5 gammas each;
    94 low-violation cells: one anchor gamma = 100; 3 all-violating cells: one anchor gamma = 0.5.
  * 6 age sources = {synchronous clocks, random phases} x tau in {0, 10, 30} ms (constant delay,
    DelayChannel(tau, prime_initial=True) exactly as in e1_calibrate.py).
  * seeds 0..29 (calibration used 10000+; no overlap). M0 controller, linear alpha, N = 10.
  * violation = pen_max > 0.02 * d_safe.
Recorded per run: scenario, d_safe, v_max, T_c, gamma, phase mode, tau, seed, v_rel, pen_max, min_dist,
  MEASURED mean age of the neighbour messages actually used (t - stamp at every compute call,
  averaged over all messages used), QP infeasible count, task completion time
  (+ end-of-run task progress, because completion is mostly censored).
Completion time (not defined elsewhere; defined here and reported as such): first 10 ms sample at
  which every robot is within 0.25*d_safe of its goal (goal scenarios), or, for rendezvous (no goals),
  max pairwise distance <= 4*d_safe. NaN = never reached within the run (right-censored).

Resumable: the unit (cell, gamma, phase, tau, seed) is skipped if already in runs.csv; results are appended
in batches. Task order is shuffled (fixed seed) so a partial file is a fair sample of the design.
Usage (heavy; cap the memory):
  systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice -n 10 .venv/bin/python experiments/e1_run.py
  e1_run.py --plan     # only print the grid size
"""

from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from mrdc.comm import DelayChannel
from mrdc.controllers.base import Controller
from mrdc.graph import disk_graph
from mrdc.metrics import safety_report
from mrdc.scenarios import make_scenario
from mrdc.sim import Simulation

ROOT = Path(__file__).resolve().parents[1]
CALIB = ROOT / "results" / "e1_calib" / "calib_summary.csv"
OUT = ROOT / "results" / "e1"
N = 10
DT_SIM = 0.001
THRESH = 0.02
SEEDS = range(30)  # 0..29, disjoint from calibration seeds 10000+
SOURCES = [(ph, tau) for ph in ("sync", "random") for tau in (0, 10, 30)]
ANCHOR_LOW, ANCHOR_FULL = 100.0, 0.5
COMPLETE_TOL = 0.25  # x d_safe, goal scenarios
RENDEZVOUS_SPREAD = 4.0  # x d_safe, max pairwise distance
KEY = ["scenario", "d_safe", "v_max", "t_c_ms", "gamma", "phase", "tau_ms", "seed"]


class AgeMeter(Controller):
    """Transparent wrapper: records t - stamp of every neighbour message the controller is handed."""

    def __init__(self, inner: Controller):
        self.inner, self.sum_age, self.n_age, self.max_age = inner, 0.0, 0, 0.0

    def compute(self, self_id, self_state, neighbor_msgs, t):
        if neighbor_msgs:
            ages = [t - m.stamp for m in neighbor_msgs]
            self.sum_age += float(sum(ages))
            self.n_age += len(ages)
            self.max_age = max(self.max_age, max(ages))
        return self.inner.compute(self_id, self_state, neighbor_msgs, t)

    def reset(self):
        self.inner.reset()


def completion_time(sc, states, dt):
    """First time (s) the task is done, NaN if never. See module docstring for the definition."""
    pos = states[::10]  # 10 ms samples
    if sc.name == "rendezvous":
        diff = pos[:, :, None, :] - pos[:, None, :, :]
        spread = np.linalg.norm(diff, axis=-1).max(axis=(1, 2))
        ok = spread <= RENDEZVOUS_SPREAD * sc.d_safe
    else:
        goals = sc.nominal(0).goals
        ok = (np.linalg.norm(pos - goals[None], axis=-1) <= COMPLETE_TOL * sc.d_safe).all(axis=1)
    idx = np.flatnonzero(ok)
    return float(idx[0] * 10 * dt) if len(idx) else float("nan")


def progress(sc, states):
    """Fraction of the initial task error removed by the end of the run (1 = done, <0 = worse).
    Goal scenarios: mean goal distance; rendezvous: max pairwise distance. Added because the scenario
    durations cover the encounter only, so most runs end before the completion criterion is met."""
    if sc.name == "rendezvous":
        f = lambda p: np.linalg.norm(p[:, None] - p[None], axis=-1).max()
    else:
        goals = sc.nominal(0).goals
        f = lambda p: np.linalg.norm(p - goals, axis=1).mean()
    return float(1.0 - f(states[-1]) / f(states[0]))


def run_one(task):
    scen, d_safe, v_max, t_c_ms, gamma, phase, tau_ms, seed, role = task
    sc = make_scenario(scen, N, seed, d_safe=d_safe, v_max=v_max)
    t_c = t_c_ms / 1000
    meters = []

    def factory(i):
        m = AgeMeter(sc.controller(i, gamma))
        meters.append(m)
        return m

    sim = Simulation(sc.x0, factory, lambda p: disk_graph(p, sc.comm_radius),
                     channel=DelayChannel(tau_ms / 1000, prime_initial=True), dt_sim=DT_SIM,
                     control_period=t_c, phase="random" if phase == "random" else None,
                     v_max=sc.v_max, seed=seed)
    traj = sim.run(int(round(sc.duration / t_c)))
    rep = safety_report(traj.states, d_safe)
    pen = rep["penetration_max"]
    n_age = sum(m.n_age for m in meters)
    return dict(scenario=scen, d_safe=d_safe, v_max=v_max, t_c_ms=t_c_ms, gamma=gamma, phase=phase,
                tau_ms=tau_ms, seed=seed, role=role, v_rel=sc.v_rel, pen_max=pen, min_dist=rep["min_distance"],
                viol=bool(pen > THRESH * d_safe),
                age_mean=(sum(m.sum_age for m in meters) / n_age) if n_age else float("nan"),
                age_max=max(m.max_age for m in meters), n_age=n_age,
                n_infeasible=sum(m.inner.stats.n_infeasible for m in meters),
                n_solves=sum(m.inner.stats.n_solves for m in meters),
                t_complete=completion_time(sc, traj.states, DT_SIM),
                progress=progress(sc, traj.states))


def build_tasks():
    cs = pd.read_csv(CALIB)
    tasks, counts = [], dict(grid=0, anchor_low=0, anchor_full=0)
    for r in cs.itertuples():
        if r.status in ("ok", "ok_never_reaches_80pct"):
            gammas, role = [float(x) for x in r.grid.split()], "grid"
        elif r.status.startswith("no_violation"):
            gammas, role = [ANCHOR_LOW], "anchor_low"
        elif r.status == "all_violate_at_gamma_min":
            gammas, role = [ANCHOR_FULL], "anchor_full"
        else:
            raise ValueError(r.status)
        counts[role] += 1
        for g in gammas:
            for ph, tau in SOURCES:
                for s in SEEDS:
                    tasks.append((r.scenario, float(r.d_safe), float(r.v_max), int(r.t_c_ms), g, ph, tau, s, role))
    return tasks, counts


def key_of(t):
    return (t[0], round(t[1], 6), round(t[2], 6), int(t[3]), round(t[4], 6), t[5], int(t[6]), int(t[7]))


def main():
    tasks, counts = build_tasks()
    print("cells:", counts, "| planned runs:", len(tasks), flush=True)
    if "--plan" in sys.argv:
        return
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "runs.csv"
    done = set()
    if f.exists():
        old = pd.read_csv(f)
        done = {key_of(tuple(r) + (0,)) for r in old[KEY].itertuples(index=False, name=None)}
    todo = [t for t in tasks if key_of(t) not in done]
    np.random.default_rng(12345).shuffle(todo)
    print(f"{len(done)} already done, {len(todo)} to do", flush=True)
    chunk, t0 = 400, time.time()
    with Pool(4) as pool:
        for i in range(0, len(todo), chunk):
            res = []
            for r in pool.imap_unordered(run_one, todo[i:i + chunk], chunksize=4):
                res.append(r)
            pd.DataFrame(res).to_csv(f, mode="a", header=not f.exists(), index=False)
            el = time.time() - t0
            n = i + len(res)
            print(f"{n}/{len(todo)} elapsed {el / 3600:.2f} h, eta {el / n * (len(todo) - n) / 3600:.2f} h "
                  f"{time.strftime('%H:%M:%S')}", flush=True)


if __name__ == "__main__":
    main()
