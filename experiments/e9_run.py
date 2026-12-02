"""E9: does the M5 failure ("old data inflates the margin, the soft fallback then sacrifices the FRESH neighbours")
survive other robot counts, a second crowding scenario, and a FIXED inflation of the same size? Simulation only (L0).
Plan with every criterion: docs/e9-plan.md (the criteria are written before any E9 data exists).

  Part N  rendezvous, N = 5 | 10 | 20, platforms amr | drone, arms M0 | M5 | M5A | M5C
  Part G  "lattice" (src/mrdc/scenarios.py; same start as rendezvous, but every robot has its own goal on a lattice
          tighter than d_safe), N = 10, platforms amr | drone, arms M0 | M5 | M5A | M5C
  Part F  rendezvous, N = 10 (the SAME cell and seeds as Part N's N = 10, so M0 and M5 are shared), extra arms, all sizes
          in multiples of d_safe (the same multiple on both platforms):
          U25 U50 U100   F-U: M0 rule + a FIXED extra distance on EVERY neighbour (0.25, 0.5, 1.0 d_safe), fallback = the
                         all-rows equal-weight slack of M0 / M5. A redo of E5's fixed-distance control; not used for
                         "size vs suddenness".
          S70 S100 S150 S250   F-S: M0 rule, but every row that involves ONE robot j* (= seed % N) is fat by X = 0.7, 1.0,
                         1.5, 2.5 d_safe for the whole run (asymmetric, constant; src/mrdc/controllers/cbf_e9.py)
          L70 L100 L150 L250   F-L: M0 rule (fresh data, no age rule); the rows that involve j* (= seed % N) are fat by
                         X = 0.7, 1.0, 1.5, 2.5 d_safe ONLY for 8.0 <= t < 8.8 s (after the group has crowded; E8 Part D's
                         outage start and longest length), d_safe before and after (StarLate in cbf_e9.py)
          CAP69 CAP92    F-C: M5 with its age-made extra capped at 0.9/1.3 and 1.2/1.3 d_safe (amr: E8's 0.9 m, 1.2 m)
  Channel: the S2 main outage model (mean 0.3 s, 2 % of the time; e5_channels.make_s2_channel), exactly as in E6 / E8
  Part S. All arms of a (cell, seed) share the channel realisation (paired).
  Seeds: 100000-100099 (E9_SEEDS), the same 100 for every cell. Not run on L2, no P_ref (the ideal-channel reference
  run of E5/E6 is skipped: nothing in E9 uses E = P_ref - P).

Step 0 (docs/e9-plan.md section 11; run ONLY after confirming the plan is final, before any E9 run):
  .venv/bin/python experiments/e9_run.py pilot     # M0 only, lattice only, N = 10, both platforms, try-out seeds 97000-97029,
                                                   # kappa in 0.8, 0.9, 1.0 (stops at the first that passes); prints only M0's
                                                   # crowded_end and below-0.83 share; writes docs/e9-frozen.json
  Before step 0: the final plan / code / tests are committed and tagged `git tag e9-frozen`; `pilot` and `sim` refuse
  to start without the tag or when src / experiments / pyproject.toml / docs/e9-plan.md / tests/test_e9_*.py /
  tests/test_cbf_e9.py differ between the tag and HEAD (docs/e9-frozen.json is committed after the tag).
  docs/e9-frozen.json must then be committed. `sim` refuses to start without it, records its kappa in every lattice row,
  and drops Part G entirely when the pilot found no kappa.
Usage (from the repo root). Heavy: check `free -h` (available >= 8 GB; the script refuses below that), cap the memory:
  systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 nice -n 10 \\
      .venv/bin/python experiments/e9_run.py sim --workers 2
  .venv/bin/python experiments/e9_run.py sim --list      # counts, done / to do, wall-time estimate; runs nothing
  --limit K   run only the first K runs still to do (they are REAL E9 rows and are kept; use it only to read wall_s)
Rows also carry crowded_end (at the end of the run, >= N/2 robot pairs within 1.2 d_safe), pairs_close_end and
max_dist_end_over_dsafe, and at t = 8.0 s (the start of the F-L window) pairs_close_t_on / crowded_t_on and
star_nbrs_t_on (robots within 1.2 d_safe of j* = seed % N); star_nbrs_end counts the robots within 1.2 (d_safe + X) of
j* at the end (X = the F-S extra, 0 for every other arm). All computed from the trajectory for every cell and arm.
After the batch, BEFORE the analysis:  .venv/bin/python experiments/e9_run.py manifest   writes docs/e9-manifest.json
(sha256 and row count of the results CSV, git_head); commit it; e9_analyze.py refuses a set without a matching one.
Resumable: a (cell, arm, seed) already in <out>/l0_runs.csv is skipped. Writes one CSV line per finished run; a
killed process may leave a cut-off last line: the next start refuses until that line is removed by hand.
Each row records git (describe) and git_head (information only), code_dirty (src / experiments / pyproject.toml /
docs/e9-plan.md / docs/e9-frozen.json / tests/test_e9_*.py differ from HEAD, untracked new files included), and the values
that e9_analyze.py requires to be ONE value for the whole batch: code_sha (hash of all code that decides the numbers,
the new controller included), plan_sha, frozen_sha, analysis_sha (e9_analyze.py + e8_analyze.py), python / numpy / scipy /
quadprog / qpsolvers versions, and the QP solver SafetyFilter picks. e9_analyze.py also checks that the CURRENT plan,
frozen file and analysis files still have those hashes.
Robustness: a worker that is killed (for example by the memory cap) would make a plain Pool wait forever; the result
loop times out after RUN_TIMEOUT_S seconds without a finished run and stops with an error (rerun the same command to
resume). `sim` also stops by itself when, after the first 5 seeds, the projected wall time exceeds --max-hours (12).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import hashlib
import io
import platform as pyplatform
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import e5_run as r5  # noqa: E402
import e6_run as r6  # noqa: E402
import e6_seed_check as sc6  # noqa: E402
import e7_ros_run as e7  # noqa: E402
import e8_run as e8  # noqa: E402
from motivation_lib import PLATFORMS  # noqa: E402
from mrdc.controllers.cbf import M5  # noqa: E402
from mrdc.controllers.cbf_e9 import StarFixed, StarLate  # noqa: E402
from mrdc.e5_channels import single_outage_robot  # noqa: E402

E6_BUILD_ARM = r6.build_arm  # r6.run_arm looks this name up in r6; l0_task swaps it for a moment (as e8_run does)

# ------------------------------------------------------------------------------------------ registered numbers
SEED0, N_SEEDS = 100000, 100
E9_SEEDS = ("E9", SEED0, SEED0 + N_SEEDS - 1)
TRIAL_USED = e8.TRIAL_USED  # 97000-97029, 98000-98011: try-out seeds, only unit-test smoke runs may use them
PLATS = ("amr", "drone")
N_VALUES = (5, 10, 20)  # Part N
N_FIXED = 10  # Parts F and G
BELOW_FRAC = 0.83  # primary ruler: min_dist < BELOW_FRAC * d_safe, one line for both platforms
# Part F sizes, in multiples of d_safe (the same on both platforms)
FU_MULT = {"U25": 0.25, "U50": 0.5, "U100": 1.0}  # F-U: fixed extra on every neighbour
FS_MULT = {"S70": 0.7, "S100": 1.0, "S150": 1.5, "S250": 2.5}  # F-S: fixed extra on the rows of one robot j*
FL_MULT = {"L70": 0.7, "L100": 1.0, "L150": 1.5, "L250": 2.5}  # F-L: the same, only inside [FL_T_ON, FL_T_ON + FL_LEN)
FL_T_ON = e8.D_START_S  # 8.0 s: E8 Part D's single outage starts here (the group has crowded by then)
FL_LEN = max(e8.D_VALUES_S)  # 0.8 s: E8 Part D's longest single outage
FC_MULT = {"CAP69": 0.9 / 1.3, "CAP92": 1.2 / 1.3}  # F-C: cap on M5's age-made extra (amr: 0.9 m and 1.2 m of E8)
GAP_PAIR = 1.2  # crowded_end: pairs closer than GAP_PAIR * d_safe at the end of the run
BASE_ARMS = ("M0", "M5", "M5A", "M5C")
# step 0 (lattice pilot): fixed order, from tight to loose; the first kappa that passes both platforms is frozen
PILOT_KAPPAS = (0.8, 0.9, 1.0)
PILOT_CROWDED_MIN = 0.8  # M0 share with crowded_end, each platform, at least
PILOT_BELOW_MAX = 0.35  # M0 share below 0.83 d_safe, each platform, at most (main analysis: 0.50; 0.15 below it is about
#                         1.5 standard errors of a 30-seed share near 0.4, so a kappa that passes here is unlikely to be saturated)
PILOT_SEEDS = list(range(97000, 97030))
FROZEN = ROOT / "docs" / "e9-frozen.json"
ACTIVE_KAPPA: float | None = None  # lattice spacing used by l0_task; cmd_sim / cmd_pilot set it (None = scenarios default)


ARM_SPECS: dict[str, dict] = {a: dict(e6=a, kind="base", mult=None) for a in BASE_ARMS}
ARM_SPECS.update({a: dict(e6="M0", kind="U", mult=m) for a, m in FU_MULT.items()})
ARM_SPECS.update({a: dict(e6="M0", kind="S", mult=m) for a, m in FS_MULT.items()})
ARM_SPECS.update({a: dict(e6="M0", kind="L", mult=m) for a, m in FL_MULT.items()})
ARM_SPECS.update({a: dict(e6="M5", kind="C", mult=m) for a, m in FC_MULT.items()})
FU_ARMS, FS_ARMS, FL_ARMS, FC_ARMS = tuple(FU_MULT), tuple(FS_MULT), tuple(FL_MULT), tuple(FC_MULT)
F_ARMS = FU_ARMS + FS_ARMS + FL_ARMS + FC_ARMS


def arm_extra_m(arm: str, platform: str) -> float | None:
    """The arm's extra distance (U, S arms) or cap (C arms) in metres on ``platform``, = multiple * d_safe rounded to
    1 um (amr CAP69 / CAP92 are exactly E8's 0.9 m / 1.2 m); None for the base arms."""
    m = ARM_SPECS[arm]["mult"]
    return None if m is None else round(m * PLATFORMS[platform]["d_safe"], 6)


# ----------------------------------------------------------------------------------------------- cells
def cell_id(platform: str, scenario: str, n: int) -> str:
    return f"{platform}-{scenario}-N{n}"


def make_cell(platform: str, scenario: str) -> r5.Cell:
    """E5's S2 Cell (same constants as r5.s2_cells) for any scenario name make_scenario knows, 'lattice' included."""
    p = PLATFORMS[platform]
    return r5.Cell(f"{platform}-{scenario}", "s2", scenario, p["d_safe"], p["v_max"], p["t_c_ms"] / 1000.0, p["gamma"],
                   p["r_body"], p["margin"], platform)


def _cells() -> dict[str, dict]:
    out = {}
    for plat in PLATS:
        for n in N_VALUES:
            out[cell_id(plat, "rendezvous", n)] = dict(platform=plat, scenario="rendezvous", n=n, part="N")
        out[cell_id(plat, "lattice", N_FIXED)] = dict(platform=plat, scenario="lattice", n=N_FIXED, part="G")
    for c in out.values():
        c["cell"] = make_cell(c["platform"], c["scenario"])
    return out


CELLS9 = _cells()
PART_N_CELLS = tuple(k for k, c in CELLS9.items() if c["part"] == "N")
PART_G_CELLS = tuple(k for k, c in CELLS9.items() if c["part"] == "G")
PART_F_CELLS = tuple(cell_id(p, "rendezvous", N_FIXED) for p in PLATS)


def arms_of_cell(cid: str) -> tuple:
    """Arms run in a cell: the 4 base arms everywhere, plus the Part F arms in the two N = 10 rendezvous cells."""
    return BASE_ARMS + (F_ARMS if cid in PART_F_CELLS else ())


def part_of(cid: str, arm: str) -> str:
    return "F" if arm in F_ARMS else CELLS9[cid]["part"]


# -------------------------------------------------------------------------------------------------- seeds
def prior_ranges() -> list[tuple[int, int]]:
    """Every seed range any earlier experiment is known to have used (registered ones of e6_seed_check, E7, E8, and
    the two try-out ranges)."""
    e7_range = (e7.SEED0, e7.SEED0 + e7.N_SEEDS_FULL - 1)
    return ([(a, b) for _, a, b, _ in sc6.ALL] + list(e7.STATED_USED) + [e7_range, (e8.SEED0, e8.SEED0 + e8.N_SEEDS_FULL - 1)]
            + list(TRIAL_USED))


def check_seeds(seeds, smoke: bool = False) -> None:
    """Real run: exactly the consecutive range E9_SEEDS (no gaps, no repeats), overlapping nothing earlier, and ABOVE
    every earlier range (so even an earlier range missing from the lists cannot overlap). Smoke (unit tests): only
    seeds inside the try-out ranges, which hold no data any decision depends on."""
    seeds = list(seeds)
    if not seeds:
        raise RuntimeError("no seeds")
    _, lo, hi = E9_SEEDS
    sc6.check()
    prior = prior_ranges()
    bad = [(a, b) for a, b in prior if a <= hi and lo <= b]
    if bad:
        raise RuntimeError(f"E9 seed range {lo}..{hi} overlaps earlier ranges {bad}")
    if max(b for _, b in prior) >= lo:
        raise RuntimeError(f"an earlier range reaches {max(b for _, b in prior)} >= E9's first seed {lo}")
    if smoke:
        out = [s for s in seeds if not any(a <= s <= b for a, b in TRIAL_USED)]
        if out:
            raise RuntimeError(f"smoke seeds must lie in {TRIAL_USED}, got {out}")
        return
    if sorted(set(seeds)) != list(range(min(seeds), max(seeds) + 1)) or len(seeds) != len(set(seeds)):
        raise RuntimeError("seeds are not a consecutive range without repeats")
    if min(seeds) < lo or max(seeds) > hi:
        raise RuntimeError(f"seeds {min(seeds)}..{max(seeds)} outside the E9 range {lo}..{hi}")


def real_seeds() -> list[int]:
    seeds = list(range(SEED0, SEED0 + N_SEEDS))
    check_seeds(seeds)
    return seeds


def select_kappa(pilot: dict):
    """Step 0 rule. ``pilot`` = {kappa: {platform: {"crowded_end": share, "below_083": share}}} of M0 on lattice N = 10
    (seeds 97000-97029). Walk PILOT_KAPPAS in order; the first kappa for which BOTH platforms have M0 crowded_end share
    >= PILOT_CROWDED_MIN and M0 below-0.83 share <= PILOT_BELOW_MAX is the answer; None if none passes."""
    for k in PILOT_KAPPAS:
        r = pilot.get(k)
        if r is not None and all(r[p]["crowded_end"] >= PILOT_CROWDED_MIN and r[p]["below_083"] <= PILOT_BELOW_MAX
                                 for p in PLATS):
            return k
    return None


def frozen_sha() -> str:
    return hashlib.sha256(FROZEN.read_bytes()).hexdigest() if FROZEN.exists() else "no-frozen-file"


def load_frozen(path: Path | None = None) -> dict:
    """docs/e9-frozen.json -> dict with 'kappa' (float or None). Refuses a missing file or one whose kappa is not what
    select_kappa gives for the pilot numbers stored in it."""
    import json

    f = path or FROZEN
    if not f.exists():
        raise SystemExit(f"{f} not found: run `e9_run.py pilot` (step 0) and commit its output before `sim`")
    d = json.loads(f.read_text())
    pilot = {float(k): v for k, v in d["pilot"].items()}
    if select_kappa(pilot) != d["kappa"]:
        raise RuntimeError(f"{f}: kappa {d['kappa']} is not what the rule gives for the stored pilot numbers")
    return d


# ------------------------------------------------------------------------------------------------- plan
def plan(seeds, arms=None, cells=None, include_g: bool = True) -> list[tuple]:
    """Seed-major list of (cell id, arm, seed): after k seeds every cell and arm has the same k seeds.
    include_g=False drops the lattice cells (the pilot found no kappa)."""
    out = []
    for s in seeds:
        for cid in CELLS9:
            if cells is not None and cid not in cells:
                continue
            if not include_g and cid in PART_G_CELLS:
                continue
            for a in arms_of_cell(cid):
                if arms is None or a in arms:
                    out.append((cid, a, int(s)))
    return out


KEY_COLS = ("cell", "arm", "seed")


def key_of(t) -> tuple:
    return (str(t[0]), str(t[1]), int(t[2]))


def read_rows(f: Path) -> pd.DataFrame:
    """The results CSV, refusing a file whose last line was cut off (a kill in the middle of a write): every line must
    have as many fields as the header and the file must end with a newline."""
    import csv

    text = f.read_text()
    rows = list(csv.reader(io.StringIO(text)))
    if not text.endswith("\n") or any(len(r) != len(rows[0]) for r in rows):
        raise RuntimeError(f"{f}: a line is cut off or has the wrong number of fields; remove it by hand")
    return pd.read_csv(f)


def done_set(f: Path) -> set:
    if not f.exists():
        return set()
    d = read_rows(f)
    return {key_of(r) for r in zip(d.cell, d.arm, d.seed)}


# ----------------------------------------------------------------------------------------------- L0 run
def build_arm_l0(cid: str, arm: str, seed: int, horizon: float):
    """-> (sim, scenario, meters, s2setup) for one arm. r5.N must already be the cell's N (l0_task does that).
    base arms: E6's build_arm (E5's build_sim, plus E6's fallback filter for M5A / M5C); M0 and M5 are therefore the
    unmodified E5 path (tests compare them with results/e6/main_runs.csv).
    U arms (F-U): r5.build_sim with arm "D" (D(delta) on every neighbour, default slack fallback).
    S arms (F-S): M0, then robot i's mitigation is StarFixed(X, star = seed % N, me = i).
    L arms (F-L): M0, then robot i's mitigation is StarLate(X, star = seed % N, me = i, FL_T_ON, FL_LEN).
    C arms (F-C): E6's M5 plus margin_cap, rebuilt exactly as e8_run.build_arm_l0 does."""
    c = CELLS9[cid]
    cell, spec = c["cell"], ARM_SPECS[arm]
    extra = arm_extra_m(arm, c["platform"])
    if spec["kind"] == "U":
        return r5.build_sim(cell, "D", seed, r5.Frozen(), delta=extra, variant="main", horizon=horizon)
    sim, sc, meters, s2 = E6_BUILD_ARM(cell, spec["e6"], seed, "main", horizon)
    if spec["kind"] == "C":
        for m in meters:
            assert isinstance(m.inner.mitigation, M5)
            m.inner.mitigation = M5(cell.v_max, cell.a_max, cell.a_cap, margin_cap=extra)
    elif spec["kind"] in ("S", "L"):
        star = single_outage_robot(seed, c["n"])
        for i, ctrl in enumerate(sim.controllers):  # Simulation builds controller i for robot i, in order
            ctrl.inner.mitigation = (StarFixed(extra, star, i) if spec["kind"] == "S"
                                     else StarLate(extra, star, i, t_on=FL_T_ON, t_len=FL_LEN))
    return sim, sc, meters, s2


def _solver_name() -> str:
    from qpsolvers import available_solvers

    return "quadprog" if "quadprog" in available_solvers else "osqp"


def _pkg_version(name: str) -> str:
    try:
        return metadata.version(name)
    except Exception:
        try:
            return str(__import__(name).__version__)
        except Exception:
            return "unknown"


CODE_FILES = ("e0_analyze", "e1_run", "e5_run", "e5_seed_check", "e6_run", "e6_seed_check", "e7_ros_run", "e8_run",
              "e9_run", "motivation_lib")


def code_sha() -> str:
    """Hash of every file that decides the numbers: src/mrdc/**/*.py and the experiment modules E9 imports."""
    files = sorted((ROOT / "src" / "mrdc").rglob("*.py")) + [ROOT / "experiments" / f"{m}.py" for m in CODE_FILES]
    h = hashlib.sha256()
    for f in files:
        h.update(str(f.relative_to(ROOT)).encode() + b"\0" + hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()


def plan_sha() -> str:
    f = ROOT / "docs" / "e9-plan.md"
    return hashlib.sha256(f.read_bytes()).hexdigest() if f.exists() else "no-plan-file"


def analysis_sha() -> str:
    """Hash of the analysis code (e9_analyze.py and the McNemar / Holm it imports from e8_analyze.py), recorded at run
    time so that the thresholds cannot be edited after the data exist without e9_analyze.py noticing."""
    h = hashlib.sha256()
    for m in ("e9_analyze", "e8_analyze"):
        h.update(m.encode() + b"\0" + hashlib.sha256((ROOT / "experiments" / f"{m}.py").read_bytes()).digest())
    return h.hexdigest()


DIRTY_PATHS = ("src", "experiments", "pyproject.toml", "docs/e9-plan.md", "docs/e9-frozen.json", "tests/test_e9_*.py",
               "tests/test_cbf_e9.py")
FREEZE_TAG = "e9-frozen"  # docs/e9-plan.md section 11: set after the final commit, before step 0 and every run
TAG_PATHS = tuple(p for p in DIRTY_PATHS if p != "docs/e9-frozen.json")  # the frozen file is committed after the tag
MANIFEST = ROOT / "docs" / "e9-manifest.json"


def _git(*args) -> str:
    env = dict(os.environ, GIT_CEILING_DIRECTORIES=str(ROOT.resolve().parent))  # never use a .git further up the tree
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, cwd=ROOT, env=env).stdout.strip()
    except OSError:
        return ""


def provenance() -> dict:
    """The columns that tie every row to the code, plan and numerical stack that produced it."""
    dirty = _git("status", "--porcelain", "--", *DIRTY_PATHS)  # untracked new files count too
    return dict(git=_git("describe", "--always", "--dirty") or "nogit", git_head=_git("rev-parse", "HEAD") or "nogit",
                code_dirty=bool(dirty), code_sha=code_sha(), plan_sha=plan_sha(), frozen_sha=frozen_sha(),
                analysis_sha=analysis_sha(), python=pyplatform.python_version(),
                numpy=np.__version__, scipy=_pkg_version("scipy"), quadprog=_pkg_version("quadprog"),
                qpsolvers=_pkg_version("qpsolvers"), solver=_solver_name())


def tag_problem() -> str | None:
    """None if the tag FREEZE_TAG exists and HEAD has the same TAG_PATHS as the tag; otherwise what is wrong. (A tag can
    still be moved on purpose; this only makes an unintended edit after the freeze impossible to run.)"""
    if not _git("rev-parse", "-q", "--verify", f"refs/tags/{FREEZE_TAG}"):
        return f"git tag {FREEZE_TAG} not found: tag the final commit before step 0 and before any run (plan section 11)"
    changed = _git("diff", "--name-only", FREEZE_TAG, "HEAD", "--", *TAG_PATHS)
    if changed:
        return f"files changed between tag {FREEZE_TAG} and HEAD: {changed.split()}"
    return None


def end_state_metrics(states, d_safe: float) -> dict:
    """From the final positions: number of robot pairs closer than GAP_PAIR * d_safe, whether that is >= N / 2
    (crowded_end: the group really ended up pressed together) and the largest pairwise distance in units of d_safe."""
    pos = np.asarray(states[-1])[:, :2]
    d = np.linalg.norm(pos[:, None] - pos[None], axis=2)
    iu = np.triu_indices(len(pos), 1)
    pairs = int((d[iu] <= GAP_PAIR * d_safe).sum())
    return dict(pairs_close_end=pairs, crowded_end=bool(pairs >= len(pos) / 2), max_dist_end_over_dsafe=float(d.max() / d_safe))


def star_metrics(states, dt: float, d_safe: float, star: int, x_s: float) -> dict:
    """Descriptive checks of Part F (docs/e9-plan.md 2.4): was the group crowded, and was j* inside it, when the F-L
    window opens (t = FL_T_ON); how many robots are near j*'s (F-S) circle at the end. NaN when the run is shorter
    than FL_T_ON (unit-test smoke runs only; every real run lasts >= 20 s)."""
    states = np.asarray(states)
    n = states.shape[1]
    k = int(round(FL_T_ON / dt))

    def near(pos, r):
        return int((np.linalg.norm(pos - pos[star], axis=1) <= r).sum() - 1)  # minus j* itself

    out = dict(star=int(star), star_nbrs_end=near(states[-1][:, :2], GAP_PAIR * (d_safe + x_s)))
    if k < len(states):
        pos = states[k][:, :2]
        d = np.linalg.norm(pos[:, None] - pos[None], axis=2)
        pairs = int((d[np.triu_indices(n, 1)] <= GAP_PAIR * d_safe).sum())
        out.update(pairs_close_t_on=pairs, crowded_t_on=bool(pairs >= n / 2), star_nbrs_t_on=near(pos, GAP_PAIR * d_safe))
    else:
        out.update(pairs_close_t_on=np.nan, crowded_t_on=np.nan, star_nbrs_t_on=np.nan)
    return out


def l0_task(task) -> dict:
    """One L0 run -> one row: r6.run_arm's E5/E6 columns on the E9 build, with r5.N set to the cell's N for the
    duration of the call (e5_run reads its module-level N when it builds the scenario and the channel), then put back.
    The lattice spacing is ACTIVE_KAPPA (passed through a wrapper of r5.make_scenario, also restored); the final
    positions are taken from r5.run_fixed (wrapped the same way) for the end-of-run metrics."""
    cid, arm, seed = task
    c, spec = CELLS9[cid], ARM_SPECS[arm]
    from mrdc.scenarios import LATTICE_KAPPA

    kappa = LATTICE_KAPPA if ACTIVE_KAPPA is None else ACTIVE_KAPPA
    orig_build, orig_n, orig_ms, orig_rf = r6.build_arm, r5.N, r5.make_scenario, r5.run_fixed
    captured = {}
    r5.N = c["n"]
    r5.make_scenario = lambda name, n, seed=0, d_safe=None, v_max=None: orig_ms(
        name, n, seed, d_safe=d_safe, v_max=v_max, **({"lattice_kappa": kappa} if name == "lattice" else {}))
    def _run_fixed(sim, duration):  # keep the trajectory (and its sample step) for the end-of-run / t_on metrics
        captured.setdefault("dt", sim.dt_sim)
        return captured.setdefault("states", orig_rf(sim, duration))

    r5.run_fixed = _run_fixed
    r6.build_arm = lambda cell, a, s, v, h: build_arm_l0(cid, arm, s, h)
    try:
        row = r6.run_arm(c["cell"], spec["e6"], seed, float("nan"))  # no P_ref (see module docstring)
    finally:
        r6.build_arm, r5.N, r5.make_scenario, r5.run_fixed = orig_build, orig_n, orig_ms, orig_rf
    cell = c["cell"]
    extra = arm_extra_m(arm, c["platform"])
    row.update(cell=cid, arm=arm, part=part_of(cid, arm), platform=c["platform"], scenario=c["scenario"], n=c["n"],
               arm_kind=spec["kind"], arm_mult=np.nan if spec["mult"] is None else spec["mult"],
               extra_m=np.nan if extra is None else extra,
               kappa=kappa if c["scenario"] == "lattice" else np.nan,
               d_safe=cell.d_safe, min_dist_over_dsafe=row["min_dist"] / cell.d_safe,
               below_083=bool(row["min_dist"] < BELOW_FRAC * cell.d_safe), body_contact=bool(row["collided"]),
               **end_state_metrics(captured["states"], cell.d_safe),
               **star_metrics(captured["states"], captured["dt"], cell.d_safe, single_outage_robot(seed, c["n"]),
                              extra if spec["kind"] == "S" else 0.0))
    return row


# ------------------------------------------------------------------------------------- time and memory
# Seconds per run for ONE worker on an idle machine. Anchors: E8 L0 (results/e8/l0_runs.csv wall_s, N = 10): amr
# rendezvous 1.7, drone rendezvous 4.3. N = 5 and N = 20 are extrapolated from 2-second timing probes at N = 3, 4, 5 and
# the N = 10 anchor with a + b N + c N^2 per simulated second (docs/e9-plan.md section 8). Lattice: assumed = rendezvous.
EST_S = {"amr": {5: 0.7, 10: 1.7, 20: 5.4}, "drone": {5: 2.0, 10: 4.3, 20: 16.0}}
# M5-type arms (M5, M5A, M5C, CAP69, CAP92) take about 1.1 x M0's wall time (E5 S2 rendezvous, median wall_s M5 / M0:
# amr 6.73 / 6.01 = 1.12, drone 16.39 / 15.08 = 1.09); the M0-rule arms (M0, U, S, L) 1.0 (E5's fixed-distance arm DM5
# took the same wall time as M0: 6.02 / 6.01 and 14.98 / 15.08). The old flat 1.5 for Part F had no support in the data.
EST_M5_FACTOR = 1.1
EST_LOADED = 3.6  # second anchor: E6 main wall_s (main machine under load) / E8 L0 wall_s, same cells: 6.33/1.72 and 15.4/4.3
RUN_TIMEOUT_S = 900  # no finished run for this long: a worker was probably killed (memory cap); stop instead of waiting
MAX_HOURS_DEFAULT = 12.0  # sim stops after the first 5 seeds if the projected wall time is above this
CHECK_AFTER_SEEDS = 5


def drain(it, timeout: float = RUN_TIMEOUT_S):
    """Yield the results of a multiprocessing result iterator; raise RuntimeError instead of waiting for ever when
    nothing arrives for ``timeout`` seconds (a Pool whose worker was killed never returns that task)."""
    import multiprocessing

    while True:
        try:
            yield it.next(timeout=timeout)
        except StopIteration:
            return
        except multiprocessing.TimeoutError:
            raise RuntimeError(f"no run finished for {timeout:.0f} s: a worker was probably killed (memory cap?). "
                               "Rows written so far are kept; rerun the same command to resume.") from None


def runs_per_seed(include_g: bool = True) -> int:
    return len(plan([SEED0], include_g=include_g))


def est_seconds(t) -> float:
    cid, arm, _ = t
    c = CELLS9[cid]
    return EST_S[c["platform"]][c["n"]] * (EST_M5_FACTOR if ARM_SPECS[arm]["e6"] != "M0" else 1.0)


def mem_available_gib() -> float:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return float(line.split()[1]) / 2**20
    return float("nan")


MIN_AVAILABLE_GIB = 8.0


# --------------------------------------------------------------------------------------------- commands
def _setup_out(a):
    out = Path(a.out) if a.out else ROOT / "results" / "e9"
    return out if out.is_absolute() else ROOT / out


def cmd_pilot(a) -> None:
    """Step 0: M0 on lattice, N = 10, both platforms, try-out seeds, kappa in PILOT_KAPPAS order; only M0's crowded_end
    and below-0.83 share are computed and printed. Writes docs/e9-frozen.json (never overwrites an existing one)."""
    import json
    import multiprocessing

    global ACTIVE_KAPPA
    check_seeds(PILOT_SEEDS, smoke=True)
    if FROZEN.exists():
        raise SystemExit(f"{FROZEN} already exists: step 0 is done once, before any E9 run")
    avail = mem_available_gib()
    if not avail >= MIN_AVAILABLE_GIB and not a.skip_mem_check:
        raise SystemExit(f"MemAvailable {avail:.1f} GiB < {MIN_AVAILABLE_GIB} GiB: not starting")
    prov = provenance()
    if prov["code_dirty"] and not a.allow_dirty:
        raise SystemExit("files under " + ", ".join(DIRTY_PATHS) + " differ from HEAD: commit first (--allow-dirty overrides)")
    tp = tag_problem()
    if tp:
        raise SystemExit(tp)
    pilot: dict = {}
    for k in PILOT_KAPPAS:
        ACTIVE_KAPPA = k
        tasks = [(cell_id(p, "lattice", N_FIXED), "M0", s) for p in PLATS for s in PILOT_SEEDS]
        with multiprocessing.get_context("fork").Pool(max(1, min(a.workers, 2))) as pool:  # fork: ACTIVE_KAPPA is inherited
            rows = list(drain(pool.imap_unordered(l0_task, tasks)))
        pilot[k] = {}
        for p in PLATS:
            r = [x for x in rows if x["platform"] == p]
            pilot[k][p] = dict(n=len(r), crowded_end=float(np.mean([x["crowded_end"] for x in r])),
                               below_083=float(np.mean([x["below_083"] for x in r])))
            print(f"pilot kappa={k} {p}: M0 crowded_end {pilot[k][p]['crowded_end']:.2f}, "
                  f"M0 below 0.83 {pilot[k][p]['below_083']:.2f}", flush=True)
        if select_kappa(pilot) is not None:
            break
    chosen = select_kappa(pilot)
    FROZEN.write_text(json.dumps(dict(
        kappa=chosen, kappa_order=list(PILOT_KAPPAS), rule=dict(crowded_min=PILOT_CROWDED_MIN, below_max=PILOT_BELOW_MAX,
                                                               crowded_end=f"pairs within {GAP_PAIR} d_safe at the end >= N/2",
                                                               arm="M0 only", scenario="lattice N=10"),
        seeds=[PILOT_SEEDS[0], PILOT_SEEDS[-1]], pilot={str(k): v for k, v in pilot.items()}, provenance=prov,
        note="Part G is not run" if chosen is None else "Part G uses this kappa"), indent=1, sort_keys=True) + "\n")
    print(f"kappa = {chosen}; wrote {FROZEN}; commit it before `sim`", flush=True)


def cmd_sim(a) -> None:
    global ACTIVE_KAPPA
    seeds = real_seeds()
    out = _setup_out(a)
    f = out / "l0_runs.csv"
    arms = a.arms.split(",") if a.arms else None
    cells = a.cells.split(",") if a.cells else None
    for x in (arms or []):
        if x not in ARM_SPECS:
            raise ValueError(f"unknown arm {x}; known {list(ARM_SPECS)}")
    for x in (cells or []):
        if x not in CELLS9:
            raise ValueError(f"unknown cell {x}; known {list(CELLS9)}")
    if FROZEN.exists() or not a.list:
        frozen = load_frozen()  # refuses to start without it
        ACTIVE_KAPPA, include_g = frozen["kappa"], frozen["kappa"] is not None
        note = ""
    else:
        include_g, note = True, " (docs/e9-frozen.json missing: `sim` would refuse; counted as if Part G runs)"
    tasks = plan(seeds, arms, cells, include_g)
    done = done_set(f)
    todo = [t for t in tasks if key_of(t) not in done]
    w = max(1, min(a.workers, 2))
    est = sum(est_seconds(t) for t in todo)
    print(f"e9 L0: {len(tasks)} runs, {len(tasks) - len(todo)} done, {len(todo)} to do; estimate {est / 3600:.2f} "
          f"worker-h; wall time with {w} workers: {est / w / 3600:.2f} h (E8 anchor, idle) / "
          f"{est / w / 3600 * EST_LOADED:.2f} h (E6 anchor, loaded main machine); stop line {a.max_hours:g} h{note}", flush=True)
    if a.list:
        by = pd.DataFrame([dict(cell=t[0], arm=t[1], part=part_of(t[0], t[1])) for t in todo])
        if len(by):
            print(by.groupby(["part", "cell"]).size().to_string())
        return
    if not todo:
        return
    avail = mem_available_gib()
    if not avail >= MIN_AVAILABLE_GIB and not a.skip_mem_check:
        raise SystemExit(f"MemAvailable {avail:.1f} GiB < {MIN_AVAILABLE_GIB} GiB: not starting (free -h; --skip-mem-check overrides)")
    prov = provenance()
    if prov["code_dirty"] and not a.allow_dirty:
        raise SystemExit("files under " + ", ".join(DIRTY_PATHS) + " differ from HEAD: commit first (the rows record this; "
                         "e9_analyze refuses a set with code_dirty rows). --allow-dirty overrides.")
    tp = tag_problem()
    if tp:
        raise SystemExit(tp)
    todo = todo[: a.limit] if a.limit else todo
    out.mkdir(parents=True, exist_ok=True)
    import multiprocessing

    cols = list(pd.read_csv(f, nrows=0).columns) if f.exists() else None
    t0 = time.time()
    check_at = CHECK_AFTER_SEEDS * runs_per_seed(include_g)
    with multiprocessing.get_context("fork").Pool(w) as pool:
        for k, row in enumerate(drain(pool.imap_unordered(l0_task, todo)), 1):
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
            # no outcome column is printed on purpose: nobody should read results off the console while the batch runs
            proj_h = (time.time() - t0) / k * len(todo) / 3600  # whole to-do list, wall hours at the pace so far
            print(f"[{k}/{len(todo)}] {row['cell']} {row['arm']} s{row['seed']} wall={row['wall_s']:.1f}s "
                  f"elapsed={(time.time() - t0) / 60:.1f}min projected_total={proj_h:.1f}h", flush=True)
            if k >= check_at and proj_h > a.max_hours:
                raise SystemExit(f"projected wall time {proj_h:.1f} h > {a.max_hours:g} h after {k} runs: stopped. Rows are kept; "
                                 "check docs/e9-plan.md section 8 before resuming.")


def cmd_manifest(a) -> None:
    """After the batch, before the analysis: write MANIFEST (sha256 and row count of the results CSV, git_head now).
    Never overwrites; commit the file, e9_analyze.py then requires it to match the CSV."""
    import json

    f = _setup_out(a) / "l0_runs.csv"
    if MANIFEST.exists():
        raise SystemExit(f"{MANIFEST} already exists: the manifest is written once, after the batch")
    if not f.exists():
        raise SystemExit(f"{f} not found")
    d = read_rows(f)
    MANIFEST.write_text(json.dumps(dict(csv=str(f.relative_to(ROOT)) if f.is_relative_to(ROOT) else str(f),
                                        sha256=hashlib.sha256(f.read_bytes()).hexdigest(), rows=int(len(d)),
                                        git_head=_git("rev-parse", "HEAD") or "nogit"), indent=1, sort_keys=True) + "\n")
    print(f"wrote {MANIFEST}: {len(d)} rows; commit it before e9_analyze.py", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("sim")
    p.add_argument("--out", default=None, help="default results/e9")
    p.add_argument("--workers", type=int, default=2, help="at most 2")
    p.add_argument("--arms", default=None, help="comma list; default every arm of each cell")
    p.add_argument("--cells", default=None, help="comma list of cell ids; default all 8")
    p.add_argument("--list", action="store_true", help="count the runs and estimate the time; run nothing")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--allow-dirty", action="store_true")
    p.add_argument("--skip-mem-check", action="store_true")
    p.add_argument("--max-hours", type=float, default=MAX_HOURS_DEFAULT)
    q = sub.add_parser("pilot", help="step 0: lattice kappa pilot (M0 only, try-out seeds); writes docs/e9-frozen.json")
    q.add_argument("--workers", type=int, default=2)
    q.add_argument("--allow-dirty", action="store_true")
    q.add_argument("--skip-mem-check", action="store_true")
    m = sub.add_parser("manifest", help="after the batch: write docs/e9-manifest.json (CSV sha256, rows, git_head)")
    m.add_argument("--out", default=None, help="default results/e9")
    a = ap.parse_args(argv)
    {"sim": cmd_sim, "pilot": cmd_pilot, "manifest": cmd_manifest}[a.cmd](a)


if __name__ == "__main__":
    main()
