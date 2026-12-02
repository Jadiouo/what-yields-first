"""E11: does the relative weight of the age-made extra decide the M5 failure, in cells where it was never tested? (L0 only)

Why this exists: the paper's hypothesis says the failure needs (1) a very large violation demanded around a silent robot AND
(2) a relaxation that cannot tell the added distance from the original one. "Margin-first" (M5A) keeps the original safety
distance as a HARD row, so "no collision" is close to a design consequence. The informative variant is "weighted": no hard
pair row, one soft QP, the part of each circle that was added because of old data weighs a fraction w of the original
distance. Run once with w = 1/100 it is nearly M5A's twin (AI review), so E11 sweeps the weight: w = 1 (= M5, equal
weight), 0.3, 0.1, 0.03, 0.01 (the old "weighted"), plus M0 and M5A, in five cells where the sweep never ran. The prediction
(a non-increasing trend of the failure rate as w falls, and w = 0.01 at M5A's level) is written BEFORE any data in
docs/e11-plan.md.

Cells (all L0, S2 random outages as in E6 / E8 / E9 / E10; the same Cell objects and the same lattice spacing as E9):
  amr-rendezvous-N20  amr-lattice-N10  drone-rendezvous-N10  drone-rendezvous-N20  drone-lattice-N10
Arms (paired: one seed = one start position and one outage table for every arm):
  M0        the basic filter                                   (E6 build_arm)
  M5        age-aware margin, equal-weight relaxation = weight w = 1  (E6 build_arm)
  w030 w010 w003 weighted
            M5's margin rule; when the hard QP has no solution: ONE soft QP, original rows weight rho, the age-made extra
            weight rho * w, w = 0.3 / 0.1 / 0.03 / 0.01, no hard pair rows (SafetyFilterE6 fallback="weighted"; "weighted"
            is exactly e10_run.make_filter, w = 0.01)
  M5A       margin-first: only the age-made extra may give way (E6 build_arm, fallback "layered")
Seeds: 102000-102099 (E11_SEEDS), above every earlier range including E10's 101000-101099. No P_ref run, no per-tick trace.
Smoke runs (unit tests, `smoke`) may ONLY use the try-out seeds 97000-97029 / 98000-98011 and print no outcome column.

Usage (from the repo root; heavy: check ``free -h`` first, available >= 8 GB, the script refuses below that):
  systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 nice -n 10 \\
      .venv/bin/python experiments/e11_run.py sim --workers 2
  .venv/bin/python experiments/e11_run.py sim --list        # counts, done / to do, wall-time estimate; runs nothing
  .venv/bin/python experiments/e11_run.py smoke --seeds 97000 --out results/e11_smoke   # try-out seeds only; prints no result
After the batch, BEFORE the analysis:  .venv/bin/python experiments/e11_run.py manifest   (writes docs/e11-manifest.json; commit it)
Resumable: a (cell, arm, seed) already in <out>/runs.csv is skipped; a cut-off last line makes the next start refuse.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import hashlib
import io
import json
import platform as pyplatform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import e5_run as r5  # noqa: E402
import e6_run as r6  # noqa: E402
import e9_run as r9  # noqa: E402
import e10_run as r10  # noqa: E402
from mrdc.controllers.cbf_e6 import SafetyFilterE6  # noqa: E402

E6_BUILD_ARM = r6.build_arm  # l0_task swaps r6.build_arm for a moment (as e8 / e9 / e10 do); keep the real one

# ------------------------------------------------------------------------------------------------ registered
SEED0, N_SEEDS = 102000, 100
E11_SEEDS = ("E11", SEED0, SEED0 + N_SEEDS - 1)
TRIAL_USED = r9.TRIAL_USED  # 97000-97029, 98000-98011: try-out seeds, only smoke runs may use them
BELOW_FRAC = r9.BELOW_FRAC  # 0.83: the "too close" line used for the drones (E9's line, same value on both platforms)
# dose arms in order of DECREASING weight of the age-made extra (position 1 = equal weight = M5); "weighted" is E10's w = 0.01
WEIGHTS = {"M5": 1.0, "w030": 0.3, "w010": 0.1, "w003": 0.03, "weighted": 0.01}
DOSE_ARMS = tuple(WEIGHTS)
ARMS = ("M0",) + DOSE_ARMS + ("M5A",)
E6_BASE = {a: ("M5" if a in WEIGHTS or a == "weighted" else a) for a in ARMS}  # E6 arm that builds the base filter of each arm
CELL_IDS = ("amr-rendezvous-N20", "amr-lattice-N10", "drone-rendezvous-N10", "drone-rendezvous-N20", "drone-lattice-N10")
CELLS11 = {k: r9.CELLS9[k] for k in CELL_IDS}  # the very Cell objects E9 used
KEY_COLS = ("cell", "arm", "seed")
FROZEN_KAPPA_FILE = r9.FROZEN  # docs/e9-frozen.json: the lattice spacing E9's step 0 chose; E11 uses the same one


def lattice_kappa() -> float:
    """The lattice spacing (in d_safe) of E9, read from docs/e9-frozen.json (and re-derived by E9's own rule)."""
    k = r9.load_frozen()["kappa"]
    if k is None:
        raise SystemExit("docs/e9-frozen.json has kappa = null: E9 ran no lattice cell, so E11 cannot define one")
    return float(k)


# ------------------------------------------------------------------------------------------------ seeds
def e11_ranges() -> list[tuple[str, int, int]]:
    """Every registered / used seed range as (name, lo, hi): everything E10 knew, plus E10 itself."""
    return r10.e10_ranges() + [("E10", r10.SEED0, r10.SEED0 + r10.N_SEEDS - 1)]


def overlaps_e11() -> list[str]:
    _, lo, hi = E11_SEEDS
    return [n for n, a, b in e11_ranges() if a <= hi and lo <= b]


def check_seeds(seeds, smoke: bool = False) -> None:
    """Real run: exactly the consecutive range E11_SEEDS, overlapping no earlier range and ABOVE every earlier range (so
    even a range missing from the list cannot overlap). Smoke: only seeds inside the try-out ranges."""
    seeds = list(seeds)
    if not seeds:
        raise RuntimeError("no seeds")
    _, lo, hi = E11_SEEDS
    prior = e11_ranges()
    bad = [(n, a, b) for n, a, b in prior if a <= hi and lo <= b]
    if bad:
        raise RuntimeError(f"E11 seed range {lo}..{hi} overlaps earlier ranges {bad}")
    if max(b for _, _, b in prior) >= lo:
        raise RuntimeError(f"an earlier range reaches {max(b for _, _, b in prior)} >= E11's first seed {lo}")
    if smoke:
        out = [s for s in seeds if not any(a <= s <= b for a, b in TRIAL_USED)]
        if out:
            raise RuntimeError(f"smoke seeds must lie in {TRIAL_USED}, got {out}")
        return
    if sorted(set(seeds)) != list(range(min(seeds), max(seeds) + 1)) or len(seeds) != len(set(seeds)):
        raise RuntimeError("seeds are not a consecutive range without repeats")
    if min(seeds) < lo or max(seeds) > hi:
        raise RuntimeError(f"seeds {min(seeds)}..{max(seeds)} outside the E11 range {lo}..{hi}")


def real_seeds() -> list[int]:
    seeds = list(range(SEED0, SEED0 + N_SEEDS))
    check_seeds(seeds)
    return seeds


# ------------------------------------------------------------------------------------------------- plan
def plan(seeds, cells=None, arms=None) -> list[tuple]:
    """Seed-major list of (cell id, arm, seed): after k seeds every cell and arm has the same k seeds."""
    out = []
    for s in seeds:
        for cid in CELL_IDS:
            if cells is not None and cid not in cells:
                continue
            out += [(cid, a, int(s)) for a in ARMS if arms is None or a in arms]
    return out


def done_set(f: Path) -> set:
    if not f.exists():
        return set()
    d = r9.read_rows(f)
    return {(str(c), str(a), int(s)) for c, a, s in zip(d.cell, d.arm, d.seed)}


# ------------------------------------------------------------------------------------------------ one run
def build_arm_l0(cid: str, arm: str, seed: int, horizon: float):
    """-> (sim, scenario, meters, s2setup). E6's build for the base arm; "weighted" then swaps every robot's filter for
    e10_run.make_filter(.., "weighted", ..) (the SAME code E10 used). r5.N and the lattice spacing are set by l0_task."""
    cell = CELLS11[cid]["cell"]
    sim, sc, meters, s2 = E6_BUILD_ARM(cell, E6_BASE[arm], seed, "main", horizon)
    if arm == "weighted":  # w = 0.01: exactly the code E10 used
        for m in meters:
            m.inner = r10.make_filter(m.inner, "weighted", cell)
    elif arm in WEIGHTS and arm != "M5":  # same soft QP, other weight of the age-made extra
        for m in meters:
            m.inner = SafetyFilterE6.from_filter(m.inner, fallback="weighted", infl_weight=WEIGHTS[arm])
    return sim, sc, meters, s2


def l0_task(task) -> dict:
    """One run -> one CSV row: r6.run_arm's E5/E6 columns on the E11 build, with r5.N set to the cell's N and the lattice
    spacing set to E9's kappa for the duration of the call (e5_run reads its module-level N when it builds the scenario and
    the channel), then put back. Same bookkeeping as e9_run.l0_task."""
    cid, arm, seed, kappa = task
    c = CELLS11[cid]
    orig_build, orig_n, orig_ms, orig_rf = r6.build_arm, r5.N, r5.make_scenario, r5.run_fixed
    captured = {}
    r5.N = c["n"]
    r5.make_scenario = lambda name, n, seed=0, d_safe=None, v_max=None: orig_ms(
        name, n, seed, d_safe=d_safe, v_max=v_max, **({"lattice_kappa": kappa} if name == "lattice" else {}))

    def _run_fixed(sim, duration):
        return captured.setdefault("states", orig_rf(sim, duration))

    r5.run_fixed = _run_fixed
    r6.build_arm = lambda cell, a, s, v, h: build_arm_l0(cid, arm, s, h)
    try:
        row = r6.run_arm(c["cell"], E6_BASE[arm], seed, float("nan"))  # no P_ref: nothing in E11 uses E = P_ref - P
    finally:
        r6.build_arm, r5.N, r5.make_scenario, r5.run_fixed = orig_build, orig_n, orig_ms, orig_rf
    cell = c["cell"]
    row.update(cell=cid, arm=arm, platform=c["platform"], scenario=c["scenario"], n=c["n"],
               kappa=kappa if c["scenario"] == "lattice" else np.nan, d_safe=cell.d_safe,
               infl_weight=WEIGHTS.get(arm, np.nan),
               min_dist_over_dsafe=row["min_dist"] / cell.d_safe,
               below_083=bool(row["min_dist"] < BELOW_FRAC * cell.d_safe), body_contact=bool(row["collided"]),
               **r9.end_state_metrics(captured["states"], cell.d_safe))
    row.pop("fallback", None)
    return row


# --------------------------------------------------------------------------------------- plan / provenance
FREEZE_TAG = "e11-frozen"
DIRTY_PATHS = ("src", "experiments", "pyproject.toml", "docs/e11-plan.md", "docs/e9-frozen.json", "tests/test_e11.py")
MANIFEST = ROOT / "docs" / "e11-manifest.json"
CODE_FILES = ("e1_run", "e5_run", "e5_seed_check", "e6_run", "e6_seed_check", "e7_ros_run", "e8_run", "e9_run", "e10_run",
              "e11_run", "motivation_lib")


def code_sha() -> str:
    files = sorted((ROOT / "src" / "mrdc").rglob("*.py")) + [ROOT / "experiments" / f"{m}.py" for m in CODE_FILES]
    h = hashlib.sha256()
    for f in files:
        h.update(str(f.relative_to(ROOT)).encode() + b"\0" + hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()


def _file_sha(rel: str) -> str:
    f = ROOT / rel
    return hashlib.sha256(f.read_bytes()).hexdigest() if f.exists() else "missing"


def analysis_sha() -> str:
    """e11_analyze.py plus the two analysis modules it imports helpers from (McNemar / Holm / Wilson / paired interval)."""
    h = hashlib.sha256()
    for m in ("e11_analyze", "e9_analyze", "e8_analyze"):
        h.update(m.encode() + b"\0" + hashlib.sha256((ROOT / "experiments" / f"{m}.py").read_bytes()).digest())
    return h.hexdigest()


def provenance() -> dict:
    dirty = r9._git("status", "--porcelain", "--", *DIRTY_PATHS)
    return dict(git=r9._git("describe", "--always", "--dirty") or "nogit", git_head=r9._git("rev-parse", "HEAD") or "nogit",
                code_dirty=bool(dirty), code_sha=code_sha(), plan_sha=_file_sha("docs/e11-plan.md"),
                frozen_sha=r9.frozen_sha(), analysis_sha=analysis_sha(), python=pyplatform.python_version(),
                numpy=np.__version__, scipy=r9._pkg_version("scipy"), quadprog=r9._pkg_version("quadprog"),
                qpsolvers=r9._pkg_version("qpsolvers"), solver=r9._solver_name())


def tag_problem() -> str | None:
    if not r9._git("rev-parse", "-q", "--verify", f"refs/tags/{FREEZE_TAG}"):
        return f"git tag {FREEZE_TAG} not found: tag the final commit before any real run (docs/e11-plan.md section 10)"
    changed = r9._git("diff", "--name-only", FREEZE_TAG, "HEAD", "--", *DIRTY_PATHS)
    return f"files changed between tag {FREEZE_TAG} and HEAD: {changed.split()}" if changed else None


# Seconds per run for ONE worker. Anchor: the median wall_s of E9's own L0 rows (results/e9/l0_runs.csv, timing column only,
# machine idle-ish; E9 also ran 2 workers): amr N20 M0 2.94 / M5 3.59 / M5A 3.40 s, amr lattice 0.88 / 0.98 / 0.97,
# drone N10 2.24 / 2.48 / 2.56, drone N20 5.89 / 6.39 / 6.45, drone lattice 2.20 / 2.44 / 2.48. The dose arms have no E9 row;
# they are priced like M5 (E10's amr weighted was faster than M5 there, 1.13 vs 1.52 s, so this is conservative).
EST_S = {"amr-rendezvous-N20": {"M0": 2.94, "M5": 3.59, "M5A": 3.40},
         "amr-lattice-N10": {"M0": 0.88, "M5": 0.98, "M5A": 0.97},
         "drone-rendezvous-N10": {"M0": 2.24, "M5": 2.48, "M5A": 2.56},
         "drone-rendezvous-N20": {"M0": 5.89, "M5": 6.39, "M5A": 6.45},
         "drone-lattice-N10": {"M0": 2.20, "M5": 2.44, "M5A": 2.48}}
EST_LOADED = 3.6  # E6 / E8 wall_s ratio on a loaded machine (docs/e9-plan.md section 8); E9's real run beat even its idle estimate
MAX_HOURS_DEFAULT = 8.0


def est_seconds(t) -> float:
    cid, arm, _ = t
    e = EST_S[cid]
    return e["M5"] if arm in WEIGHTS else e[arm]


def _setup_out(a) -> Path:
    out = Path(a.out) if a.out else ROOT / "results" / "e11"
    return out if out.is_absolute() else ROOT / out


def _run_tasks(tasks, out: Path, workers: int, prov: dict, max_hours: float, check_after: int) -> None:
    """tasks = [(cell, arm, seed, kappa)]. One CSV line per finished run; the console never prints an outcome column."""
    import multiprocessing

    f = out / "runs.csv"
    out.mkdir(parents=True, exist_ok=True)
    cols = list(pd.read_csv(f, nrows=0).columns) if f.exists() else None
    t0 = time.time()
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        for k, row in enumerate(r9.drain(pool.imap_unordered(l0_task, tasks)), 1):
            row.update(prov)
            df = pd.DataFrame([row])
            if cols is None:
                cols = list(df.columns)
            elif set(df.columns) != set(cols):
                raise RuntimeError(f"row columns differ from {f}: {set(df.columns) ^ set(cols)}")
            buf = io.StringIO()
            df[cols].to_csv(buf, header=not f.exists(), index=False)
            with open(f, "a") as fh:  # one write per row, so a kill leaves at most one cut-off line
                fh.write(buf.getvalue())
            proj_h = (time.time() - t0) / k * len(tasks) / 3600
            print(f"[{k}/{len(tasks)}] {row['cell']} {row['arm']} s{row['seed']} wall={row['wall_s']:.1f}s "
                  f"elapsed={(time.time() - t0) / 60:.1f}min projected_total={proj_h:.2f}h", flush=True)
            if k >= check_after and proj_h > max_hours:
                raise SystemExit(f"projected wall time {proj_h:.1f} h > {max_hours:g} h: stopped; rows are kept. Check the "
                                 "plan before resuming.")


def cmd_sim(a) -> None:
    seeds = real_seeds()
    out = _setup_out(a)
    arms = a.arms.split(",") if a.arms else None
    cells = a.cells.split(",") if a.cells else None
    for x in (cells or []):
        if x not in CELLS11:
            raise ValueError(f"unknown cell {x}; known {list(CELLS11)}")
    tasks = plan(seeds, cells, arms)
    done = done_set(out / "runs.csv")
    todo = [t for t in tasks if t not in done]
    w = max(1, min(a.workers, 2))
    est = sum(est_seconds(t) for t in todo)
    print(f"e11: {len(tasks)} runs, {len(tasks) - len(todo)} done, {len(todo)} to do; estimate {est / 3600:.2f} worker-h; wall "
          f"time with {w} workers: {est / w / 3600:.2f} h (E9 timing anchor) / {est / w / 3600 * EST_LOADED:.2f} h (loaded anchor); "
          f"stop line {a.max_hours:g} h", flush=True)
    if a.list or not todo:
        return
    kappa = lattice_kappa()
    avail = r9.mem_available_gib()
    if not avail >= r9.MIN_AVAILABLE_GIB and not a.skip_mem_check:
        raise SystemExit(f"MemAvailable {avail:.1f} GiB < {r9.MIN_AVAILABLE_GIB} GiB: not starting")
    prov = provenance()
    if prov["code_dirty"] and not a.allow_dirty:
        raise SystemExit("files under " + ", ".join(DIRTY_PATHS) + " differ from HEAD: commit first (--allow-dirty overrides)")
    tp = tag_problem()
    if tp and not a.allow_dirty:
        raise SystemExit(tp)
    todo = todo[: a.limit] if a.limit else todo
    per_seed = len(plan([SEED0]))
    _run_tasks([(c, ar, s, kappa) for c, ar, s in todo], out, w, prov, a.max_hours, 5 * per_seed)


def cmd_smoke(a) -> None:
    """Try-out seeds only; writes under a directory whose name contains 'smoke'. Prints no outcome column: it only shows
    that every cell and arm RUNS."""
    seeds = [int(s) for s in a.seeds.split(",")]
    check_seeds(seeds, smoke=True)
    out = _setup_out(a)
    if "smoke" not in out.name:
        raise SystemExit("smoke output directory must contain 'smoke' in its name")
    arms = a.arms.split(",") if a.arms else None
    cells = a.cells.split(",") if a.cells else None
    kappa = lattice_kappa()
    tasks = [(c, ar, s, kappa) for c, ar, s in plan(seeds, cells, arms)]
    _run_tasks(tasks, out, max(1, min(a.workers, 2)), provenance(), 1e9, 10**9)


def cmd_manifest(a) -> None:
    """After the batch, before the analysis: sha256 and row count of the results CSV. Never overwrites; commit the file."""
    f = _setup_out(a) / "runs.csv"
    if MANIFEST.exists():
        raise SystemExit(f"{MANIFEST} already exists: the manifest is written once, after the batch")
    if not f.exists():
        raise SystemExit(f"{f} not found")
    d = r9.read_rows(f)
    MANIFEST.write_text(json.dumps(dict(csv=str(f.relative_to(ROOT)) if f.is_relative_to(ROOT) else str(f),
                                        sha256=hashlib.sha256(f.read_bytes()).hexdigest(), rows=int(len(d)),
                                        git_head=r9._git("rev-parse", "HEAD") or "nogit"), indent=1, sort_keys=True) + "\n")
    print(f"wrote {MANIFEST}: {len(d)} rows; commit it before e11_analyze.py", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("sim")
    p.add_argument("--out", default=None, help="default results/e11")
    p.add_argument("--workers", type=int, default=2, help="at most 2")
    p.add_argument("--arms", default=None)
    p.add_argument("--cells", default=None)
    p.add_argument("--list", action="store_true")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--allow-dirty", action="store_true")
    p.add_argument("--skip-mem-check", action="store_true")
    p.add_argument("--max-hours", type=float, default=MAX_HOURS_DEFAULT)
    q = sub.add_parser("smoke")
    q.add_argument("--seeds", required=True, help="comma list inside 97000-97029 / 98000-98011")
    q.add_argument("--out", default="results/e11_smoke")
    q.add_argument("--workers", type=int, default=1)
    q.add_argument("--arms", default=None)
    q.add_argument("--cells", default=None)
    m = sub.add_parser("manifest")
    m.add_argument("--out", default=None, help="default results/e11")
    a = ap.parse_args(argv)
    {"sim": cmd_sim, "smoke": cmd_smoke, "manifest": cmd_manifest}[a.cmd](a)


if __name__ == "__main__":
    main()
