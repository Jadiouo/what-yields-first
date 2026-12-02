"""E5 execution framework: S1 (13 cells), S2 (8 cells), sensitivity, pilot  ->  results/e5/<set>_runs.csv.

Spec: docs/e5-additions-draft.md (v4) and the experiment plan E5 ("E5 增補"). This file only RUNS arms; the
statistics are in e5_analyze.py, the D / D_M5 / p99 calibrations in e5_calibrate.py.

Sets (seeds are the registered ranges of e5_seed_check.py; the check runs at start-up and every set refuses
seeds outside its range):
  pilot    13 S1 cells x 20 seeds (60000-60019) x arms M0, M1p99, M5          (only estimates variance)
  s1       13 S1 cells x 200 seeds (70000-70199) x M0, M2, P, M1p99, D, M5   (decision data)
  s2       8 cells (2 platforms x 4 scenarios) x 1500 seeds (80000-81499) x M0, M1p99, M5, M6, M5M6, M1p99E3, DM5
  s2sens   outage length 100/300/1000 ms + position-dependent outage, 8 cells x 200 seeds (82000-82199) x M0, M5, M5M6

What one task does (cell, seed, variant): the arms are run on the SAME seed (spec v4.1).
  1. Fixed horizon H = the cell's scenario duration (S1: E2 second batch; S2: motivation experiment), all arms alike.
  2. Progress P = e1_run.progress() at the end of the run (mean task progress); for a physical collision (S2: centre
     distance < 2 r_body; S1: pen_max >= 0.5 d_safe) P is frozen at the collision instant.
  3. P_ref = P of M0 / original d_safe / L0 (synchronous, zero age), same seed; conservativeness E = P_ref - P_arm.
     Every run has a value; no seed is excluded.
  4. reach / clean (completion criterion of e1_run within H, no collision) are recorded for description only.
Depth (pen_max) is always against the ORIGINAL d_safe (D / D_M5 enlarge only the filter's d_safe).

Frozen numbers (p99 per channel, D / D_M5 deltas, factor f, ...) come from results/e5/frozen.json, written by
e5_calibrate.py; an arm that needs a missing number raises, so nothing runs on made-up values.

Resumable: a (cell, seed, variant, arm) row already in the csv is not run again.
Usage (heavy; check free memory first):
  systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice -n 10 \
      .venv/bin/python experiments/e5_run.py s1 [--cells 0,3] [--workers 2] [--plan]
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import subprocess
import sys
import time
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e5_seed_check  # noqa: E402
from e1_run import progress  # noqa: E402
from motivation_lib import PLATFORMS  # noqa: E402
from mrdc.comm import DelayChannel  # noqa: E402
from mrdc.controllers.base import Controller  # noqa: E402
from mrdc.controllers.cbf import D, M0, M1P99, M2, M5, M6, SafetyFilter  # noqa: E402
from mrdc.e5_channels import aligned_channel, make_s2_channel  # noqa: E402
from mrdc.graph import disk_graph  # noqa: E402
from mrdc.metrics import safety_report  # noqa: E402
from mrdc.scenarios import make_scenario  # noqa: E402
from mrdc.sim import Simulation  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "e5"
S1_CELLS_CSV = ROOT / "docs" / "e2-rerun-cells.csv"
N = 10
DT_SIM = 0.001
COMPLETE_TOL = 0.25  # x d_safe, goal scenarios (same as e1_run.py)
RENDEZVOUS_SPREAD = 4.0  # x d_safe (same as e1_run.py)
DELTA_P = 0.010  # s, P (phase alignment) delay, frozen by spec v4.1 for all S1 cells
WARMUP_S = 0.5  # ages before this are start-up effects (as in the motivation experiment)
SCEN_S2 = ("crossing", "swap", "corridors", "rendezvous")
# E3 single-host p99 information age (ros2 baseline; motivation_analyze.E3_P99_MS) for M1-p99(E3)
E3_P99_S = {"amr": 0.0509, "drone": 0.0215}


def a_max_of(t_c: float) -> float:
    """A_max = 2 T_c (40 / 100 / 200 ms for T_c = 20 / 50 / 100 ms): a convention, not data (spec s2)."""
    return 2.0 * t_c


def a_cap_of(t_c: float) -> float:
    return 5.0 * a_max_of(t_c)


# ----------------------------------------------------------------------------------------- cells
@dataclass(frozen=True)
class Cell:
    key: str
    kind: str  # "s1" | "s2"
    scenario: str
    d_safe: float
    v_max: float
    t_c: float
    gamma: float
    r_body: float = 0.0  # S2 only
    margin: float = 0.0  # S2 only
    platform: str = ""  # S2 only

    @property
    def a_max(self):
        return a_max_of(self.t_c)

    @property
    def a_cap(self):
        return a_cap_of(self.t_c)


def s1_cells() -> list[Cell]:
    df = pd.read_csv(S1_CELLS_CSV)
    return [Cell(str(int(r.cell)), "s1", r.scenario, float(r.d_safe), float(r.v_max), r.t_c_ms / 1000.0, float(r.gamma))
            for r in df.itertuples()]


def s2_cells() -> list[Cell]:
    out = []
    for plat, p in PLATFORMS.items():
        for scen in SCEN_S2:
            out.append(Cell(f"{plat}-{scen}", "s2", scen, p["d_safe"], p["v_max"], p["t_c_ms"] / 1000.0, p["gamma"],
                            p["r_body"], p["margin"], plat))
    return out


# ----------------------------------------------------------------------------------- frozen numbers
class Frozen:
    """results/e5/frozen.json (or a dict). Missing numbers raise KeyError on use."""

    def __init__(self, d: dict | None = None):
        self.d = d or {}

    @classmethod
    def load(cls, path: Path | None = None):
        path = path or OUT / "frozen.json"
        return cls(json.loads(path.read_text()) if path.exists() else {})

    def get(self, *keys):
        x = self.d
        for k in keys:
            if k not in x:
                raise KeyError(f"frozen number {'/'.join(map(str, keys))} missing (run e5_calibrate.py first)")
            x = x[k]
        return x


# ----------------------------------------------------------------------------------------- arms
S1_ARMS = ("M0", "M2", "P", "M1p99", "D", "M5")
S2_ARMS = ("M0", "M1p99", "M5", "M6", "M5M6", "M1p99E3", "DM5")
PILOT_ARMS = ("M0", "M1p99", "M5")
SENS_ARMS = ("M0", "M5", "M5M6")


def make_mitigation(arm: str, cell: Cell, fr: Frozen, delta: float | None = None):
    """A fresh Mitigation per robot. ``delta`` overrides the frozen D / D_M5 offset (calibration)."""
    v = cell.v_max
    if arm in ("M0", "P"):  # P changes the CHANNEL, not the controller
        return M0()
    if arm == "M2":
        return M2()
    if arm == "M1p99":
        return M1P99(v, fr.get("p99", cell.kind, cell.platform if cell.kind == "s2" else cell.key))
    if arm == "M1p99E3":
        return M1P99(v, fr.d.get("p99_e3", E3_P99_S)[cell.platform])
    if arm == "M5":
        return M5(v, cell.a_max, cell.a_cap)
    if arm == "M6":
        return M6(v, cell.a_max, cell.a_cap)
    if arm == "M5M6":
        return M5(v, cell.a_max, cell.a_cap, m6=True)
    if arm == "D":
        return D(fr.get("delta_D", cell.key) if delta is None else delta)
    if arm == "DM5":
        return D(fr.get("delta_DM5", cell.key) if delta is None else delta)
    raise ValueError(arm)


class Meter(Controller):
    """Transparent wrapper: age of every neighbour message used (after the warm-up) and how many exceed A_max.
    Forwards the M5 report API, so the simulator still sees a reporting controller."""

    def __init__(self, inner: SafetyFilter, a_max: float):
        self.inner, self.a_max = inner, a_max
        self.n = self.n_over = 0
        self.sum = self.max = 0.0

    def compute(self, self_id, self_state, neighbor_msgs, t):
        if t >= WARMUP_S and neighbor_msgs:
            a = np.array([t - m.stamp for m in neighbor_msgs])
            self.n += len(a)
            self.sum += float(a.sum())
            self.max = max(self.max, float(a.max()))
            self.n_over += int((a > self.a_max).sum())
        return self.inner.compute(self_id, self_state, neighbor_msgs, t)

    def reset(self):
        self.inner.reset()

    @property
    def reports_ages(self):
        return self.inner.reports_ages

    def report(self):
        return self.inner.report()


def build_sim(cell: Cell, arm: str, seed: int, fr: Frozen, *, ideal: bool = False, delta: float | None = None,
              variant: str = "main", horizon: float = 600.0):
    """-> (sim, scenario, meters, s2setup | None). ``ideal`` = L0 (synchronous, zero age) with M0."""
    sc = make_scenario(cell.scenario, N, seed, d_safe=cell.d_safe, v_max=cell.v_max)
    s2 = None
    if ideal:
        ch, phase, arm = DelayChannel(0.0, prime_initial=True), None, "M0"
    elif cell.kind == "s1":
        if arm == "P":
            ch, phase = aligned_channel([DelayChannel(0.0, prime_initial=True)], cell.t_c, DELTA_P)
        else:  # nominal age: random phases, no transport delay (E2 group A)
            ch, phase = DelayChannel(0.0, prime_initial=True), "random"
    else:
        kw = {}
        if variant.startswith("dur"):
            kw["outage_mean_s"] = int(variant[3:]) / 1000.0
        elif variant == "pos":
            kw["positional"] = dict(centre=np.zeros(2), radius=2.0 * cell.d_safe, mult=10.0)
        s2 = make_s2_channel(seed, N, cell.t_c, horizon=horizon, **kw)
        ch, phase = s2.channel, s2.phase
    meters = []

    def factory(i):
        m = Meter(sc.controller(i, cell.gamma, make_mitigation(arm, cell, fr, delta)), cell.a_max)
        meters.append(m)
        return m

    sim = Simulation(sc.x0, factory, lambda p: disk_graph(p, sc.comm_radius), channel=ch, dt_sim=DT_SIM,
                     control_period=cell.t_c, phase=phase, v_max=sc.v_max, seed=seed)
    return sim, sc, meters, s2


# --------------------------------------------------------------------------- progress / run
def _done_mask(sc, pos):
    """pos (S, N, 2) samples -> bool (S,): the task is complete (same criterion as e1_run.completion_time)."""
    if sc.name == "rendezvous":
        diff = pos[:, :, None, :] - pos[:, None, :, :]
        return np.linalg.norm(diff, axis=-1).max(axis=(1, 2)) <= RENDEZVOUS_SPREAD * sc.d_safe
    goals = sc.nominal(0).goals
    return (np.linalg.norm(pos - goals[None], axis=-1) <= COMPLETE_TOL * sc.d_safe).all(axis=1)


def first_collision_step(states, r_body: float):
    """Index of the first dt_sim sample with centre distance < 2 r_body, or None."""
    d = np.linalg.norm(states[:, :, None, :] - states[:, None, :, :], axis=-1)
    iu = np.triu_indices(states.shape[1], 1)
    hit = np.flatnonzero((d[:, iu[0], iu[1]] < 2 * r_body - 1e-9).any(axis=1))
    return int(hit[0]) if len(hit) else None


def run_fixed(sim, duration: float):
    return sim.run(duration=duration).states


def run_arm(cell: Cell, arm: str, seed: int, fr: Frozen, p_ref: float, *, delta: float | None = None,
            variant: str = "main") -> dict:
    t0 = time.time()
    sim, sc, meters, s2 = build_sim(cell, arm, seed, fr, delta=delta, variant=variant, horizon=sc_duration(cell, seed) + 10.0)
    H = sc.duration
    states = run_fixed(sim, H)
    rep = safety_report(states, cell.d_safe)
    pen, dmin = rep["penetration_max"], rep["min_distance"]
    if cell.kind == "s1":
        collided = bool(pen >= 0.5 * cell.d_safe)
        k_col = None  # S1 has no body radius: progress is not frozen (spec v4.1 freezes S2 only)
    else:
        collided = bool(dmin < 2 * cell.r_body - 1e-9)
        k_col = first_collision_step(states, cell.r_body) if collided else None
    prog = progress(sc, states if k_col is None else states[: k_col + 1])
    done = _done_mask(sc, states[::10])
    first = np.flatnonzero(done)
    reach = bool(len(first)) and (k_col is None or 10 * int(first[0]) < k_col)
    st = [m.inner.stats for m in meters]
    n_age = sum(m.n for m in meters)
    t_end = (len(states) - 1) * DT_SIM
    return dict(dataset=cell.kind, cell=cell.key, variant=variant, arm=arm, seed=seed, H=H,
                delta=np.nan if delta is None else delta, P=prog, P_ref=p_ref, E=p_ref - prog, reach=reach,
                collided=collided, clean=bool(reach and not collided), pen_max=pen, x=pen / cell.d_safe,
                min_dist=dmin, n_solves=sum(s.n_solves for s in st), n_infeasible=sum(s.n_infeasible for s in st),
                n_modified=sum(s.n_modified for s in st), n_rows=sum(s.n_rows for s in st),
                n_ghost=sum(s.n_ghost for s in st), n_rep_missing=sum(s.n_rep_missing for s in st),
                n_never_heard=sum(s.n_never_heard for s in st),
                age_mean=(sum(m.sum for m in meters) / n_age) if n_age else np.nan, age_n=n_age,
                n_over_amax=sum(m.n_over for m in meters), age_max=max(m.max for m in meters),
                sim_end=t_end, outage_frac=(s2.outage.outage_fraction(t_end) if s2 is not None and t_end > 0 else np.nan),
                wall_s=time.time() - t0)


def sc_duration(cell: Cell, seed: int) -> float:
    return make_scenario(cell.scenario, N, seed, d_safe=cell.d_safe, v_max=cell.v_max).duration


def ref_progress(cell: Cell, seed: int, fr: Frozen) -> float:
    """P_ref: M0, original d_safe, L0 (synchronous, zero age), same seed, same fixed horizon."""
    sim, sc, _, _ = build_sim(cell, "M0", seed, fr, ideal=True)
    return progress(sc, run_fixed(sim, sc.duration))


def run_task(task) -> list[dict]:
    """task = (cell, seed, variant, arms, frozen_dict) -> one row per arm."""
    cell, seed, variant, arms, fd = task
    fr = Frozen(fd)
    p_ref = ref_progress(cell, seed, fr)
    return [run_arm(cell, a, seed, fr, p_ref, variant=variant) for a in arms]


# ----------------------------------------------------------------------------------------- sets
SETS = {
    # name: (cells fn, seed range name, seed lo, n, arms, variants)
    "pilot": (s1_cells, "S1 pilot", 60000, 20, PILOT_ARMS, ("main",)),
    "s1": (s1_cells, "S1 decision", 70000, 200, S1_ARMS, ("main",)),
    "s2": (s2_cells, "S2 decision", 80000, 1500, S2_ARMS, ("main",)),
    "s2sens": (s2_cells, "S2 sensitivity", 82000, 200, SENS_ARMS, ("dur100", "dur300", "dur1000", "pos")),
}


def plan(name: str, cells: list[str] | None = None, frozen: dict | None = None):
    """List of tasks of a set; refuses seeds outside the registered range."""
    e5_seed_check.check()
    cf, rng_name, lo, n, arms, variants = SETS[name]
    seeds = range(lo, lo + n)
    if not e5_seed_check.in_range(rng_name, seeds):
        raise RuntimeError(f"{name}: seeds {seeds} not inside the registered range {rng_name}")
    cs = [c for c in cf() if cells is None or c.key in cells]
    return [(c, s, v, arms, frozen or {}) for c in cs for v in variants for s in seeds]


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    name = args[0]
    cells = sys.argv[sys.argv.index("--cells") + 1].split(",") if "--cells" in sys.argv else None
    workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 2
    fr = Frozen.load()
    tasks = plan(name, cells, fr.d)
    f = OUT / f"{name}_runs.csv"
    done = set()
    if f.exists():
        old = pd.read_csv(f)
        done = set(zip(old.cell.astype(str), old.seed, old.variant, old.arm))
    todo = [t for t in tasks if not all((t[0].key, t[1], t[2], a) in done for a in t[3])]
    n_runs = sum(len(t[3]) for t in todo)
    print(f"{name}: {len(tasks)} tasks, {len(tasks) - len(todo)} done, {len(todo)} to do ({n_runs} arm runs)", flush=True)
    if "--plan" in sys.argv or not todo:
        return
    OUT.mkdir(parents=True, exist_ok=True)
    git = subprocess.run(["git", "describe", "--always", "--dirty"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    np.random.default_rng(5).shuffle(todo)
    t0, chunk = time.time(), 100
    with Pool(workers) as pool:
        for i in range(0, len(todo), chunk):
            rows = [r for res in pool.imap_unordered(run_task, todo[i:i + chunk]) for r in res]
            df = pd.DataFrame(rows)
            df["git"] = git
            df.to_csv(f, mode="a", header=not f.exists(), index=False)
            el, k = time.time() - t0, i + min(chunk, len(todo) - i)
            print(f"{k}/{len(todo)} tasks, {el / 60:.1f} min, eta {el / k * (len(todo) - k) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
