"""E6 execution framework: 7 arms x 8 S2 cells -> results/e6/<set>_runs.csv.  Spec: docs/e6-registration.md.

E6 tests a repair of the E5 failure (M5 / M6 collide MORE than M0 in the rendezvous cells because the age-inflated
margin makes the CBF-QP infeasible and the all-rows slack fallback then pushes the robot at a real neighbour).
The scenarios, parameters, channel (outage model) and the run bookkeeping are those of e5_run.py's S2, unchanged:
this file imports e5_run and only changes WHICH FILTER the robots run.

Arms (fallback = what the filter does when the hard QP is infeasible):
  M0     M0 margin, original all-rows slack     (E5 path, untouched SafetyFilter)
  M0C    M0 margin, fallback "stop" (u = 0)
  M5     M5 margin, original all-rows slack     (E5 path, untouched SafetyFilter)
  M5A    M5 margin, "layered": rows at the ORIGINAL d_safe stay hard, only the age-made extra margin is relaxed
  M5C    M5 margin, "stop"
  M6A    M6 margin, "layered"
  M5M6A  M5+M6 margin, "layered"
M0 and M5 deliberately run the unmodified E5 code path; the invariance check (``invariance`` below) proves their
rows equal the E5 S2 rows column for column.

Counting: n_infeasible = number of compute() calls whose HARD QP had no solution, for every arm (the fallback
never changes what is counted). n_layer_slack = of those, calls where the layered fallback itself failed and
the all-rows slack was used (0 for non-layered arms).

Sets (seed ranges registered in e6_seed_check.py; every set refuses seeds outside its range):
  pilot  8 cells x 10 seeds (90150-90159)                       NOT used for any decision
  main   8 cells x 1000 seeds (93000-93999), variant main
  sens   8 cells x 200 seeds (94000-94199), variants dur1000, pos   (descriptive only)
Resumable: a (cell, seed, variant, arm) row already in the csv is not run again. Writes in chunks.
Usage (heavy; cap the memory):
  systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice -n 10 \
      .venv/bin/python experiments/e6_run.py main [--cells a,b] [--workers 2] [--plan] [--out results/e6]
  .venv/bin/python experiments/e6_run.py invariance [--workers 2]     (must pass before ``main``)
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e5_run as r  # noqa: E402
import e6_seed_check  # noqa: E402
from e1_run import progress  # noqa: E402
from mrdc.controllers.cbf_e6 import SafetyFilterE6  # noqa: E402
from mrdc.metrics import safety_report  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "e6"
STALL_THR = 0.05  # a robot-step is "stalled" when |v| < 5 % v_max (finite difference of position)

# arm -> (E5 arm name giving the margin rule, fallback). fallback None = untouched E5 SafetyFilter.
ARMS = {
    "M0": ("M0", None),
    "M0C": ("M0", "stop"),
    "M5": ("M5", None),
    "M5A": ("M5", "layered"),
    "M5C": ("M5", "stop"),
    "M6A": ("M6", "layered"),
    "M5M6A": ("M5M6", "layered"),
}
ARM_ORDER = tuple(ARMS)
# columns of e5_run.run_arm (kept in this order so M0 / M5 rows can be compared with s2_runs.csv)
E5_COLUMNS = ("dataset", "cell", "variant", "arm", "seed", "H", "delta", "P", "P_ref", "E", "reach", "collided", "clean",
              "pen_max", "x", "min_dist", "n_solves", "n_infeasible", "n_modified", "n_rows", "n_ghost", "n_rep_missing",
              "n_never_heard", "age_mean", "age_n", "n_over_amax", "age_max", "sim_end", "outage_frac")
# not compared in the invariance check: timing and provenance; E6-only columns are not in the E5 csv
NOT_COMPARED = ("wall_s", "git")

SETS = {
    # name: (seed range name, lo, n, variants)
    "pilot": ("E6 pilot", 90150, 10, ("main",)),
    "main": ("E6 decision", 93000, 1000, ("main",)),
    "sens": ("E6 sensitivity", 94000, 200, ("dur1000", "pos")),
}
# (E5 csv, variant, seeds): E5 rows are the reference (read-only use of E5 seeds); all 8 cells each
INVARIANCE_SETS = (
    ("s2_runs.csv", "main", (80000, 80500, 81499)),
    ("s2sens_runs.csv", "dur1000", (82000,)),
    ("s2sens_runs.csv", "pos", (82199,)),
)
INVARIANCE_SEEDS = INVARIANCE_SETS[0][2]


def stall_fraction(states, cell: r.Cell, k_col):
    """Share of robot-steps (up to the first collision, or the end) moving slower than 5 % v_max."""
    pos = states[:, :, :2]
    end = len(pos) - 1 if k_col is None else max(k_col, 1)
    spd = np.linalg.norm(np.diff(pos[: end + 1], axis=0), axis=2) / r.DT_SIM
    return float((spd < STALL_THR * cell.v_max).mean())


def build_arm(cell: r.Cell, arm: str, seed: int, variant: str, horizon: float):
    """-> (sim, scenario, meters, s2setup). E5 build_sim for the margin rule, then (non-E5-path arms only) the
    filters are swapped for SafetyFilterE6 with the arm's fallback (same nominal / mitigation / parameters)."""
    base, fb = ARMS[arm]
    sim, sc, meters, s2 = r.build_sim(cell, base, seed, r.Frozen(), variant=variant, horizon=horizon)
    if fb is not None:
        for m in meters:
            m.inner = SafetyFilterE6.from_filter(m.inner, fallback=fb)
    return sim, sc, meters, s2


def run_arm(cell: r.Cell, arm: str, seed: int, p_ref: float, *, variant: str = "main") -> dict:
    """Same bookkeeping as e5_run.run_arm (S2 branch), plus fallback / n_layer_slack / stall_frac."""
    t0 = time.time()
    sim, sc, meters, s2 = build_arm(cell, arm, seed, variant, r.sc_duration(cell, seed) + 10.0)
    H = sc.duration
    states = r.run_fixed(sim, H)
    rep = safety_report(states, cell.d_safe)
    pen, dmin = rep["penetration_max"], rep["min_distance"]
    collided = bool(dmin < 2 * cell.r_body - 1e-9)
    k_col = r.first_collision_step(states, cell.r_body) if collided else None
    prog = progress(sc, states if k_col is None else states[: k_col + 1])
    done = r._done_mask(sc, states[::10])
    first = np.flatnonzero(done)
    reach = bool(len(first)) and (k_col is None or 10 * int(first[0]) < k_col)
    st = [m.inner.stats for m in meters]
    n_age = sum(m.n for m in meters)
    t_end = (len(states) - 1) * r.DT_SIM
    return dict(dataset=cell.kind, cell=cell.key, variant=variant, arm=arm, seed=seed, H=H,
                delta=np.nan, P=prog, P_ref=p_ref, E=p_ref - prog, reach=reach,
                collided=collided, clean=bool(reach and not collided), pen_max=pen, x=pen / cell.d_safe,
                min_dist=dmin, n_solves=sum(s.n_solves for s in st), n_infeasible=sum(s.n_infeasible for s in st),
                n_modified=sum(s.n_modified for s in st), n_rows=sum(s.n_rows for s in st),
                n_ghost=sum(s.n_ghost for s in st), n_rep_missing=sum(s.n_rep_missing for s in st),
                n_never_heard=sum(s.n_never_heard for s in st),
                age_mean=(sum(m.sum for m in meters) / n_age) if n_age else np.nan, age_n=n_age,
                n_over_amax=sum(m.n_over for m in meters), age_max=max(m.max for m in meters),
                sim_end=t_end, outage_frac=(s2.outage.outage_fraction(t_end) if s2 is not None and t_end > 0 else np.nan),
                wall_s=time.time() - t0,
                fallback=ARMS[arm][1] or "slack", n_layer_slack=sum(getattr(m.inner, "n_layer_slack", 0) for m in meters),
                stall_frac=stall_fraction(states, cell, k_col))


def run_task(task) -> list[dict]:
    """task = (cell, seed, variant, arms) -> one row per arm (all arms share the seed, hence the channel realisation)."""
    cell, seed, variant, arms = task
    p_ref = r.ref_progress(cell, seed, r.Frozen())
    return [run_arm(cell, a, seed, p_ref, variant=variant) for a in arms]


def plan(name: str, cells: list[str] | None = None, n: int | None = None):
    """List of tasks of a set; refuses seeds outside the registered range. ``n`` only shortens a set (debug)."""
    e6_seed_check.check()
    rng_name, lo, n_full, variants = SETS[name]
    seeds = range(lo, lo + (n_full if n is None else n))
    if not e6_seed_check.in_range(rng_name, seeds):
        raise RuntimeError(f"{name}: seeds {seeds} not inside the registered range {rng_name}")
    cs = [c for c in r.s2_cells() if cells is None or c.key in cells]
    return [(c, s, v, ARM_ORDER) for c in cs for v in variants for s in seeds]


# ------------------------------------------------------------------------------------ invariance
def invariance_tasks(cells=None, sets=INVARIANCE_SETS):
    """E5 S2 / S2-sensitivity (cell, seed, variant) tasks whose M0 and M5 rows will be recomputed by the E6 code."""
    cs = [c for c in r.s2_cells() if cells is None or c.key in cells]
    return [(c, s, v, ("M0", "M5")) for _, v, seeds in sets for c in cs for s in seeds]


def compare_rows(new: pd.DataFrame, old: pd.DataFrame):
    """Column-by-column EXACT comparison of E6-recomputed rows with E5 rows (NaN == NaN). -> list of mismatches."""
    bad = []
    key = ["cell", "variant", "arm", "seed"]
    old = old.set_index(key)
    for row in new.itertuples(index=False):
        k = (str(row.cell), row.variant, row.arm, int(row.seed))
        if k not in old.index:
            bad.append((k, "missing in E5 csv", None, None))
            continue
        o = old.loc[k]
        for col in E5_COLUMNS:
            if col in key:
                continue
            a, b = getattr(row, col), o[col]
            same = (pd.isna(a) and pd.isna(b)) or (a == b)
            if not same:
                bad.append((k, col, a, b))
    return bad


def run_invariance(workers: int, e5_dir: Path, cells=None, sets=INVARIANCE_SETS) -> dict:
    old = pd.concat([pd.read_csv(e5_dir / f, float_precision="round_trip", dtype={"cell": str}) for f in sorted({x[0] for x in sets})])
    tasks = invariance_tasks(cells, sets)
    with Pool(workers) as pool:
        rows = [x for res in pool.imap_unordered(run_task, tasks) for x in res]
    new = pd.DataFrame(rows)
    bad = compare_rows(new, old)
    out = dict(n_rows=len(new), n_cells=len(set(new.cell)), sets=[[f, v, list(sd)] for f, v, sd in sets],
               n_mismatch=len(bad), mismatches=[list(map(str, b)) for b in bad[:20]], passed=not bad,
               git=subprocess.run(["git", "describe", "--always", "--dirty"], capture_output=True, text=True, cwd=ROOT).stdout.strip())
    return out


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--") and not a[:1].isdigit()]
    name = args[0]
    opt = lambda k, d=None: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d  # noqa: E731
    cells = opt("--cells").split(",") if opt("--cells") else None
    workers = int(opt("--workers", 2))
    out = Path(opt("--out", OUT))
    out = out if out.is_absolute() else ROOT / out
    if name == "invariance":
        res = run_invariance(workers, ROOT / "results" / "e5", cells)
        out.mkdir(parents=True, exist_ok=True)
        (out / "invariance.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))
        sys.exit(0 if res["passed"] else 1)
    tasks = plan(name, cells, int(opt("--n")) if opt("--n") else None)
    f = out / f"{name}_runs.csv"
    done = set()
    if f.exists():
        old = pd.read_csv(f)
        done = set(zip(old.cell.astype(str), old.seed, old.variant, old.arm))
    todo = [t for t in tasks if not all((t[0].key, t[1], t[2], a) in done for a in t[3])]
    print(f"{name}: {len(tasks)} tasks, {len(tasks) - len(todo)} done, {len(todo)} to do "
          f"({sum(len(t[3]) for t in todo)} arm runs)", flush=True)
    if "--plan" in sys.argv or not todo:
        return
    out.mkdir(parents=True, exist_ok=True)
    git = subprocess.run(["git", "describe", "--always", "--dirty"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    np.random.default_rng(6).shuffle(todo)
    t0, chunk = time.time(), 100
    with Pool(workers) as pool:
        for i in range(0, len(todo), chunk):
            rows = [x for res in pool.imap_unordered(run_task, todo[i:i + chunk]) for x in res]
            df = pd.DataFrame(rows)
            df["git"] = git
            df.to_csv(f, mode="a", header=not f.exists(), index=False)
            el, k = time.time() - t0, i + min(chunk, len(todo) - i)
            print(f"{k}/{len(todo)} tasks, {el / 60:.1f} min, eta {el / k * (len(todo) - k) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
