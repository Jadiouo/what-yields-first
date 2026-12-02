"""E10: redo the tick-by-tick mechanism analysis of the M5 failure in SIMULATION (L0), so anyone can rerun it.

Why this exists: the mechanism in the paper (section 4.1, appendix B.4) was found by replaying the logs of 270 real
ROS 2 runs. Those logs are lost (the machine they lived on was wiped), so nobody, including us, can reproduce the
numbers. E10 runs the same scenario (amr-rendezvous, N = 10, the S2 random-outage channel) in the simulator on NEW seeds
and records, for every robot at every control tick, what the safety filter saw and decided:
which neighbour rows it had, how old each row's data was, how big each row's circle was, whether the hard QP had a
solution, and how much slack the fallback spent on each row. experiments/e10_analyze.py then applies the SAME definitions
as the original ROS 2 log analysis (not distributed; pushed robot, silent robot, source-row amplification, angle, collision segment) to
those traces, and checks them against the numbers written down BEFORE the run in docs/e10-plan.md.

Arms (all paired: one seed = one start position and one outage table for every arm):
  M0 M5 M5A M5C          the four arms of E6 (E6's build_arm; M0 and M5 are the unmodified E5 path)
  rho1 norm weighted     the three relaxation variants of appendix B4 / table B9: slack weight 1 instead of 1e4;
                         constraints normalised to distance-rate units before the slack is added; the added part of
                         the circle weighted 1/100 in one soft QP (no hard rows). All three keep M5's margin rule.
  oneA nodbl sym         the three margin-rule variants of B9: one age term; second term without the repeated elapsed
                         time; both terms equal to the age of the message in use (no report).
  cap03 cap06 cap09 cap12 cap15   M5 with the age-made extra of one row capped at 0.3 ... 1.5 m (M5's own
                         ``margin_cap``, the same mechanism E8 used).
  M5A is the "layered" (margin-first) variant of B9 and M5C is "stop".
Cells: amr-rendezvous with all 15 arms (the analysis cell); drone-rendezvous with M0 M5 M5A M5C (descriptive only).
The ARMS listed in TRACED also write a per-tick trace (results/e10/trace/*.npz); the others only the one-row outcome.

The trace is a pure OBSERVER: ``TickRecorder`` calls the real controller first, with exactly the inputs it would have
had, and only then re-derives the constraint rows from the same inputs (``prepare`` and ``_constraints`` have no side
effects). It never changes what the controller returns; tests/test_e10.py checks that a traced run and an untraced run
give the same trajectory, bit for bit. Nothing under src/mrdc is changed.

Seeds: 101000-101099 (E10_SEEDS), above every earlier range, including E9's 100000-100099. Plan with every criterion:
docs/e10-plan.md. Smoke runs (unit tests, --smoke) may ONLY use the try-out seeds 97000-97029 / 98000-98011.

Usage (from the repo root; heavy: check ``free -h`` first, available >= 8 GB, the script refuses below that):
  systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 nice -n 10 \\
      .venv/bin/python experiments/e10_run.py sim --workers 2
  .venv/bin/python experiments/e10_run.py sim --list          # counts, done / to do, wall-time estimate; runs nothing
  .venv/bin/python experiments/e10_run.py smoke --seeds 97000,97001 --out results/e10_smoke   # try-out seeds only
Resumable: a (cell, arm, seed) already in <out>/runs.csv is skipped.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import hashlib
import io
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
import e6_seed_check as sc6  # noqa: E402
import e9_run as r9  # noqa: E402
from mrdc.controllers.base import Controller  # noqa: E402
from mrdc.controllers.cbf import M5, Prepared, SafetyFilter  # noqa: E402
from mrdc.controllers.cbf_e6 import SafetyFilterE6  # noqa: E402

E6_BUILD_ARM = r6.build_arm  # l0_task swaps r6.build_arm for a moment (as e8_run / e9_run do); keep the real one

# ------------------------------------------------------------------------------------------------ registered
SEED0, N_SEEDS = 101000, 100
E10_SEEDS = ("E10", SEED0, SEED0 + N_SEEDS - 1)
TRIAL_USED = r9.TRIAL_USED  # 97000-97029, 98000-98011: try-out seeds, only smoke runs may use them
N = r5.N  # 10 robots, both platforms
BELOW_FRAC = r9.BELOW_FRAC  # 0.83: the paper's "too close" line (for amr it is body contact, 1.079 m vs 1.08 m)
CAPS_M = {"cap03": 0.3, "cap06": 0.6, "cap09": 0.9, "cap12": 1.2, "cap15": 1.5}  # metres, as in table B9
CORE_ARMS = ("M0", "M5", "M5A", "M5C")
RELAX_ARMS = ("rho1", "norm", "weighted")
RULE_ARMS = ("oneA", "nodbl", "sym")
CAP_ARMS = tuple(CAPS_M)
AMR_ARMS = CORE_ARMS + RELAX_ARMS + RULE_ARMS + CAP_ARMS
DRONE_ARMS = CORE_ARMS
TRACED = CORE_ARMS  # arms that write a per-tick trace
CELL_ARMS = {"amr-rendezvous": AMR_ARMS, "drone-rendezvous": DRONE_ARMS}
CELLS = {c.key: c for c in r5.s2_cells() if c.key in CELL_ARMS}
# the E6 arm that builds the base filter of each E10 arm (variants start from M5 and are changed afterwards)
E6_BASE = {a: (a if a in CORE_ARMS else "M5") for a in AMR_ARMS}
KEY_COLS = ("cell", "arm", "seed")
A_MAX_RULE = "2 T_c"  # M5's A_max (cell.a_max)


# ------------------------------------------------------------------------------------------------ seeds
def e10_ranges() -> list[tuple[str, int, int]]:
    """Every registered / used seed range as (name, lo, hi): e6_seed_check's list, E7, E8, E9, the try-outs."""
    out = [(n, a, b) for n, a, b, _ in sc6.ALL]
    out += [("E7 stated", a, b) for a, b in r9.e7.STATED_USED] + [("E7 ROS batch", r9.e7.SEED0, r9.e7.SEED0 + 29)]
    out += [("E8", r9.e8.SEED0, r9.e8.SEED0 + r9.e8.N_SEEDS_FULL - 1)]
    out += [(f"try-out {a}", a, b) for a, b in TRIAL_USED]
    out += [("E9", r9.SEED0, r9.SEED0 + r9.N_SEEDS - 1)]
    return out


def overlaps_e10() -> list[str]:
    """Names of earlier ranges that overlap E10's own range. Empty = fine. (Only E10 against the rest is checked here;
    the earlier ranges among themselves are e6_seed_check's job and are checked by sc6.check().)"""
    _, lo, hi = E10_SEEDS
    return [n for n, a, b in e10_ranges() if a <= hi and lo <= b]


def check_seeds(seeds, smoke: bool = False) -> None:
    """Real run: exactly the consecutive range E10_SEEDS, overlapping no earlier range, and ABOVE every earlier range
    (so even a range missing from the lists cannot overlap). Smoke: only seeds inside the try-out ranges, which hold
    no data any decision depends on."""
    seeds = list(seeds)
    if not seeds:
        raise RuntimeError("no seeds")
    _, lo, hi = E10_SEEDS
    prior = e10_ranges()
    bad = [(n, a, b) for n, a, b in prior if a <= hi and lo <= b]
    if bad:
        raise RuntimeError(f"E10 seed range {lo}..{hi} overlaps earlier ranges {bad}")
    if max(b for _, _, b in prior) >= lo:
        raise RuntimeError(f"an earlier range reaches {max(b for _, _, b in prior)} >= E10's first seed {lo}")
    if smoke:
        out = [s for s in seeds if not any(a <= s <= b for a, b in TRIAL_USED)]
        if out:
            raise RuntimeError(f"smoke seeds must lie in {TRIAL_USED}, got {out}")
        return
    if sorted(set(seeds)) != list(range(min(seeds), max(seeds) + 1)) or len(seeds) != len(set(seeds)):
        raise RuntimeError("seeds are not a consecutive range without repeats")
    if min(seeds) < lo or max(seeds) > hi:
        raise RuntimeError(f"seeds {min(seeds)}..{max(seeds)} outside the E10 range {lo}..{hi}")


def real_seeds() -> list[int]:
    seeds = list(range(SEED0, SEED0 + N_SEEDS))
    check_seeds(seeds)
    return seeds


# --------------------------------------------------------------------------- variants (experiment-local)
class NormSlack(SafetyFilter):
    """Table B9 "normalised constraints": before the slack is added every row is divided by its own gradient length
    and rescaled so a row at distance d_safe keeps its size. Then a slack unit means the same rate of distance
    change on every row, instead of weighing a heavily enlarged circle more (rows are in squared-distance units)."""

    @classmethod
    def from_filter(cls, f: SafetyFilter) -> "NormSlack":
        return cls(f.nominal, f.d_safe, f.v_max, gamma=f.gamma, mitigation=f.mitigation, slack_penalty=f.rho,
                   solver=f.solver, alpha=f.alpha, obstacles=f.obstacles, obstacle_clearance=f.obstacle_clearance)

    def _slack(self, u_nom, G, b, box):
        n = np.linalg.norm(G, axis=1, keepdims=True)
        s = 2.0 * self.d_safe
        return super()._slack(u_nom, G / n * s, b / n[:, 0] * s, box)


class OneAge(M5):
    """B9 "one age term only": d = d_safe + v_max * A_ij (the age of the message in use; nothing reported)."""

    name = "M5-oneA"

    def prepare(self, self_state, msgs, t, d_safe):
        pos = np.array([m.state[:2] for m in msgs], float).reshape(-1, 2)
        return Prepared(pos, np.array([d_safe + self.v_max * m.age(t) for m in msgs]))


class NoRepeat(M5):
    """B9 "second age term is only what the neighbour reported": M5 without rule 2 (a stale message does not add
    its own elapsed time to the report a second time)."""

    name = "M5-nodbl"

    def prepare(self, self_state, msgs, t, d_safe):
        base = super().prepare(self_state, msgs, t, d_safe)
        rad = base.d_safe.copy()
        for k, m in enumerate(msgs):
            a_ij = m.age(t)
            a_rep = self.a_cap if (m.t_rep is not None and m.a_ji_rep is None) else m.a_ji_rep
            rad[k] = d_safe + self.v_max * (a_ij + (a_ij if m.t_rep is None else a_rep))
        return Prepared(base.positions, rad, base.one_sided, base.n_rep_missing, base.n_never_heard)


class SymAge(M5):
    """B9 "both age terms equal to the age of the message in use": d = d_safe + 2 v_max A_ij; nothing reported is used."""

    name = "M5-sym"

    def prepare(self, self_state, msgs, t, d_safe):
        pos = np.array([m.state[:2] for m in msgs], float).reshape(-1, 2)
        return Prepared(pos, np.array([d_safe + 2.0 * self.v_max * m.age(t) for m in msgs]))


def make_filter(f: SafetyFilter, arm: str, cell) -> SafetyFilter:
    """The filter of one robot for ``arm``. ``f`` is what E6's build_arm gave for E6_BASE[arm]."""
    v, am, ac = cell.v_max, cell.a_max, cell.a_cap
    if arm in CORE_ARMS:
        return f
    if arm == "rho1":
        f.rho = 1.0  # the slack weight is read at solve time
        return f
    if arm == "norm":
        return NormSlack.from_filter(f)
    if arm == "weighted":
        return SafetyFilterE6.from_filter(f, fallback="weighted")  # infl_weight = 0.01: "one hundredth"
    if arm == "oneA":
        f.mitigation = OneAge(v, am, ac)
    elif arm == "nodbl":
        f.mitigation = NoRepeat(v, am, ac)
    elif arm == "sym":
        f.mitigation = SymAge(v, am, ac)
    elif arm in CAPS_M:
        f.mitigation = M5(v, am, ac, margin_cap=CAPS_M[arm])
    else:
        raise ValueError(arm)
    return f


# ------------------------------------------------------------------------------------------ the recorder
ROW_FIELDS = ("tick", "j", "A", "a_rep", "rad", "d_bel", "d_true", "slack", "viol_base", "out_j", "pbx", "pby")
TICK_FIELDS = ("i", "k", "t", "ux", "uy", "unx", "uny", "infeasible", "n_rows", "out_i", "px", "py")


def _in_outage(table, r: int, t: float) -> bool:
    st, en = table[r]
    k = int(np.searchsorted(st, t, side="right")) - 1
    return bool(k >= 0 and t < en[k])


class TraceStore:
    """Plain lists the recorders of one run append to; ``arrays()`` turns them into numpy arrays at the end."""

    def __init__(self):
        self.ticks, self.rows, self.pall = [], [], []
        self.k_of = {}

    def arrays(self) -> dict:
        tk = np.array(self.ticks, float).reshape(-1, len(TICK_FIELDS))
        rw = np.array(self.rows, float).reshape(-1, len(ROW_FIELDS))
        out = {f"tk_{f}": tk[:, c].astype(np.float32 if f in ("ux", "uy", "unx", "uny", "px", "py") else np.float64)
               for c, f in enumerate(TICK_FIELDS)}
        out["tk_infeasible"] = tk[:, TICK_FIELDS.index("infeasible")].astype(bool)
        out["tk_out_i"] = tk[:, TICK_FIELDS.index("out_i")].astype(bool)
        out["tk_i"] = tk[:, 0].astype(np.int16)
        out["tk_k"] = tk[:, 1].astype(np.int32)
        out["tk_n_rows"] = tk[:, TICK_FIELDS.index("n_rows")].astype(np.int16)
        out["tk_pall"] = np.array(self.pall, np.float32).reshape(len(tk), -1, 2)
        for c, f in enumerate(ROW_FIELDS):
            dt = np.float32
            if f in ("tick",):
                dt = np.int32
            elif f in ("j",):
                dt = np.int16
            elif f in ("out_j",):
                dt = bool
            out[f"rw_{f}"] = rw[:, c].astype(dt)
        return out


class TickRecorder(Controller):
    """Observer around one robot's controller (the Meter that wraps the SafetyFilter).

    ``compute`` first lets the real controller decide, then re-derives, from the SAME inputs, what the filter saw:
    one row per neighbour message used. ``Mitigation.prepare`` and ``SafetyFilter._constraints`` are pure functions,
    so this cannot change the decision; the returned command is the controller's own, untouched.
    Per tick it stores the command, the nominal command, whether the hard QP had no solution, and all robots' true
    positions. Per row: the age of the data (A), the age the neighbour reported about us (a_rep), the radius asked
    (rad = d_safe + the age-made extra), the believed and the true distance, the slack the chosen command spends on
    this row (max(G u - b, 0): 0 on every row when the hard QP was solvable), the violation of the ORIGINAL d_safe row
    by the chosen command (viol_base), and whether the neighbour was silent (in an outage) at that moment.
    """

    def __init__(self, inner, sim, table, store: TraceStore):
        self.inner, self.sim, self.table, self.store = inner, sim, table, store
        self._k = 0

    # forward the M5 report path and the reset to the wrapped controller (the simulator reads these)
    @property
    def reports_ages(self):
        return self.inner.reports_ages

    def report(self):
        return self.inner.report()

    def reset(self):
        self.inner.reset()
        self._k = 0

    def compute(self, self_id, self_state, neighbor_msgs, t):
        filt = self.inner.inner  # Meter -> SafetyFilter (or a subclass of it)
        n_inf0 = filt.stats.n_infeasible
        u = self.inner.compute(self_id, self_state, neighbor_msgs, t)  # the real decision, untouched
        infeasible = filt.stats.n_infeasible > n_inf0
        p_i = np.asarray(self_state[:2], float)
        m = len(neighbor_msgs)
        st = self.store
        tick_idx = len(st.ticks)
        u_nom = np.asarray(filt.nominal.compute(self_id, self_state, neighbor_msgs, t), float)
        if m:
            prep = filt.mitigation.prepare(self_state, neighbor_msgs, t, filt.d_safe)
            G, b = filt._constraints(p_i, prep)
            Gb, bb = filt._constraints(p_i, Prepared(prep.positions, np.full(m, filt.d_safe)))
            slack = np.maximum(G @ u - b, 0.0)
            vbase = np.maximum(Gb @ u - bb, 0.0)
            diff = p_i[None, :] - prep.positions
            d_bel = np.linalg.norm(diff, axis=1)
            P = self.sim.states[:, :2]
            for r, msg in enumerate(neighbor_msgs):
                j = int(msg.id)
                st.rows.append((tick_idx, j, t - msg.stamp, np.nan if msg.a_ji_rep is None else msg.a_ji_rep,
                                prep.d_safe[r], d_bel[r], np.linalg.norm(P[self_id] - P[j]), slack[r], vbase[r],
                                _in_outage(self.table, j, t), prep.positions[r][0], prep.positions[r][1]))
        st.ticks.append((self_id, self._k, t, u[0], u[1], u_nom[0], u_nom[1], infeasible, m,
                         _in_outage(self.table, self_id, t), p_i[0], p_i[1]))
        st.pall.append(np.array(self.sim.states[:, :2], np.float32))
        self._k += 1
        return u


# --------------------------------------------------------------------------------------------- one run
def build_arm_l0(cid: str, arm: str, seed: int, horizon: float, store: TraceStore | None = None):
    """-> (sim, scenario, meters, s2setup). E6's build for the base arm, then the variant, then (traced arms) the
    recorders. Recorders are put in AFTER the Simulation was built, so its start-up (reset, reporting flag) is
    exactly the untraced one."""
    cell = CELLS[cid]
    sim, sc, meters, s2 = E6_BUILD_ARM(cell, E6_BASE[arm], seed, "main", horizon)
    for m in meters:
        m.inner = make_filter(m.inner, arm, cell)
    if store is not None:
        table = s2.outage.table
        sim.controllers = [TickRecorder(c, sim, table, store) for c in sim.controllers]
    return sim, sc, meters, s2


def first_contact(states: np.ndarray, r_body: float, dt: float):
    """(time, robot a, robot b) of the first dt_sim sample with a centre distance < 2 r_body; (nan, -1, -1) if none."""
    iu, ju = np.triu_indices(states.shape[1], 1)
    d = np.linalg.norm(states[:, iu, :2] - states[:, ju, :2], axis=-1)
    hit = np.flatnonzero((d < 2 * r_body - 1e-9).any(axis=1))
    if not len(hit):
        return float("nan"), -1, -1
    k = int(hit[0])
    p = int(d[k].argmin())
    return k * dt, int(iu[p]), int(ju[p])


def l0_task(task) -> dict:
    """One run -> one CSV row (E5/E6 columns on the E10 build, plus first-contact columns); traced arms also write
    <trace_dir>/<cell>_<arm>_s<seed>.npz. ``task`` = (cell id, arm, seed, trace_dir or None)."""
    cid, arm, seed, trace_dir = task
    cell = CELLS[cid]
    store = TraceStore() if (arm in TRACED and trace_dir) else None
    orig_build, orig_rf = r6.build_arm, r5.run_fixed
    cap = {}
    r5.run_fixed = lambda sim, duration: cap.setdefault("states", orig_rf(sim, duration))
    holder = {}

    def _build(c, a, s, v, h):
        out = build_arm_l0(cid, arm, s, h, store)
        holder["s2"] = out[3]
        return out

    r6.build_arm = _build
    try:
        row = r6.run_arm(cell, E6_BASE[arm], seed, float("nan"))  # no P_ref: nothing in E10 uses E = P_ref - P
    finally:
        r6.build_arm, r5.run_fixed = orig_build, orig_rf
    states = np.asarray(cap["states"])
    t_c, a, b = first_contact(states, cell.r_body, r5.DT_SIM)
    row.update(cell=cid, arm=arm, platform=cell.platform, n=N, d_safe=cell.d_safe, min_dist_over_dsafe=row["min_dist"] / cell.d_safe,
               below_083=bool(row["min_dist"] < BELOW_FRAC * cell.d_safe), body_contact=bool(row["collided"]),
               t_contact=t_c, pair_a=a, pair_b=b, traced=store is not None)
    row.pop("fallback", None)
    if store is not None:
        table = holder["s2"].outage.table
        flat = [(r, s, e) for r, (st, en) in enumerate(table) for s, e in zip(st, en)]
        Path(trace_dir).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            Path(trace_dir) / f"{cid}_{arm}_s{seed}.npz", **store.arrays(),
            states_ds=states[::10, :, :2].astype(np.float32),  # 10 ms grid, for the figure
            out_robot=np.array([f[0] for f in flat], np.int16), out_start=np.array([f[1] for f in flat]),
            out_end=np.array([f[2] for f in flat]),
            meta=np.array([seed, N, cell.d_safe, cell.v_max, cell.t_c, cell.r_body, cell.a_max, row["min_dist"], t_c, a, b,
                           row["H"], r5.DT_SIM]))
    return row


META_FIELDS = ("seed", "N", "d_safe", "v_max", "t_c", "r_body", "a_max", "min_dist", "t_contact", "pair_a", "pair_b",
               "duration", "dt")


# --------------------------------------------------------------------------------------- plan / provenance
def plan(seeds, cells=None, arms=None) -> list[tuple]:
    """Seed-major list of (cell id, arm, seed): after k seeds every cell and arm has the same k seeds."""
    out = []
    for s in seeds:
        for cid, ar in CELL_ARMS.items():
            if cells is not None and cid not in cells:
                continue
            out += [(cid, a, int(s)) for a in ar if arms is None or a in arms]
    return out


def done_set(f: Path) -> set:
    if not f.exists():
        return set()
    d = r9.read_rows(f)
    return {(str(c), str(a), int(s)) for c, a, s in zip(d.cell, d.arm, d.seed)}


FREEZE_TAG = "e10-frozen"
DIRTY_PATHS = ("src", "experiments", "pyproject.toml", "docs/e10-plan.md", "tests/test_e10.py")
CODE_FILES = ("e1_run", "e5_run", "e5_seed_check", "e6_run", "e6_seed_check", "e7_ros_run", "e8_run", "e9_run", "e10_run",
              "motivation_lib")


def code_sha() -> str:
    files = sorted((ROOT / "src" / "mrdc").rglob("*.py")) + [ROOT / "experiments" / f"{m}.py" for m in CODE_FILES]
    h = hashlib.sha256()
    for f in files:
        h.update(str(f.relative_to(ROOT)).encode() + b"\0" + hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()


def _file_sha(rel: str) -> str:
    f = ROOT / rel
    return hashlib.sha256(f.read_bytes()).hexdigest() if f.exists() else "missing"


def provenance() -> dict:
    dirty = r9._git("status", "--porcelain", "--", *DIRTY_PATHS)
    return dict(git=r9._git("describe", "--always", "--dirty") or "nogit", git_head=r9._git("rev-parse", "HEAD") or "nogit",
                code_dirty=bool(dirty), code_sha=code_sha(), plan_sha=_file_sha("docs/e10-plan.md"),
                analysis_sha=_file_sha("experiments/e10_analyze.py"), python=pyplatform.python_version(),
                numpy=np.__version__, scipy=r9._pkg_version("scipy"), quadprog=r9._pkg_version("quadprog"),
                qpsolvers=r9._pkg_version("qpsolvers"), solver=r9._solver_name())


def tag_problem() -> str | None:
    if not r9._git("rev-parse", "-q", "--verify", f"refs/tags/{FREEZE_TAG}"):
        return f"git tag {FREEZE_TAG} not found: tag the final commit before any real run (docs/e10-plan.md section 10)"
    changed = r9._git("diff", "--name-only", FREEZE_TAG, "HEAD", "--", *DIRTY_PATHS)
    return f"files changed between tag {FREEZE_TAG} and HEAD: {changed.split()}" if changed else None


# Seconds per run for ONE worker on an idle machine. Anchor: results/e8/l0_runs.csv wall_s, N = 10: amr rendezvous 1.7,
# drone rendezvous 4.3 (docs/e9-plan.md section 8); M5-type arms 1.1 x M0; a traced run costs EXTRA, measured in
# tests / the smoke run and written here (TRACE_FACTOR, see docs/e10-plan.md section 8).
EST_S = {"amr-rendezvous": 1.7, "drone-rendezvous": 4.3}
EST_M5_FACTOR = 1.1
TRACE_FACTOR = {"amr-rendezvous": 1.3, "drone-rendezvous": 1.3}  # measured on try-out seeds: a traced run takes 1.2-1.3 x an untraced one
EST_LOADED = 3.6  # E6 / E8 wall_s ratio on a loaded machine (docs/e9-plan.md section 8)


def est_seconds(t) -> float:
    cid, arm, _ = t
    s = EST_S[cid] * (1.0 if arm == "M0" else EST_M5_FACTOR)
    return s * (TRACE_FACTOR[cid] if arm in TRACED else 1.0)


def _setup_out(a) -> Path:
    out = Path(a.out) if a.out else ROOT / "results" / "e10"
    return out if out.is_absolute() else ROOT / out


def _run_tasks(tasks, out: Path, workers: int, prov: dict, max_hours: float = 12.0) -> None:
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
            # no outcome column is printed on purpose: nobody should read results off the console while the batch runs
            proj_h = (time.time() - t0) / k * len(tasks) / 3600
            print(f"[{k}/{len(tasks)}] {row['cell']} {row['arm']} s{row['seed']} wall={row['wall_s']:.1f}s "
                  f"elapsed={(time.time() - t0) / 60:.1f}min projected_total={proj_h:.2f}h", flush=True)
            if k >= 60 and proj_h > max_hours:
                raise SystemExit(f"projected wall time {proj_h:.1f} h > {max_hours:g} h: stopped; rows are kept. Check the "
                                 "plan before resuming.")


def cmd_sim(a) -> None:
    seeds = real_seeds()
    out = _setup_out(a)
    arms = a.arms.split(",") if a.arms else None
    cells = a.cells.split(",") if a.cells else None
    tasks = plan(seeds, cells, arms)
    done = done_set(out / "runs.csv")
    todo = [t for t in tasks if t not in done]
    w = max(1, min(a.workers, 2))
    est = sum(est_seconds(t) for t in todo)
    print(f"e10: {len(tasks)} runs, {len(tasks) - len(todo)} done, {len(todo)} to do; estimate {est / 3600:.2f} worker-h; wall "
          f"time with {w} workers: {est / w / 3600:.2f} h (idle anchor) / {est / w / 3600 * EST_LOADED:.2f} h (loaded anchor)",
          flush=True)
    if a.list or not todo:
        return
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
    trace_dir = str(out / "trace")
    _run_tasks([(c, ar, s, trace_dir) for c, ar, s in todo], out, w, prov, a.max_hours)


def cmd_smoke(a) -> None:
    """Try-out seeds only; writes under results/e10_smoke (or --out) and nothing else."""
    seeds = [int(s) for s in a.seeds.split(",")]
    check_seeds(seeds, smoke=True)
    out = _setup_out(a)
    if "smoke" not in out.name:
        raise SystemExit("smoke output directory must contain 'smoke' in its name")
    arms = a.arms.split(",") if a.arms else None
    cells = a.cells.split(",") if a.cells else None
    tasks = [(c, ar, s, str(out / "trace")) for c, ar, s in plan(seeds, cells, arms)]
    _run_tasks(tasks, out, max(1, min(a.workers, 2)), provenance())


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("sim")
    p.add_argument("--out", default=None, help="default results/e10")
    p.add_argument("--workers", type=int, default=2, help="at most 2")
    p.add_argument("--arms", default=None)
    p.add_argument("--cells", default=None)
    p.add_argument("--list", action="store_true")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--allow-dirty", action="store_true")
    p.add_argument("--skip-mem-check", action="store_true")
    p.add_argument("--max-hours", type=float, default=12.0)
    q = sub.add_parser("smoke")
    q.add_argument("--seeds", required=True, help="comma list inside 97000-97029 / 98000-98011")
    q.add_argument("--out", default="results/e10_smoke")
    q.add_argument("--workers", type=int, default=1)
    q.add_argument("--arms", default=None)
    q.add_argument("--cells", default=None)
    a = ap.parse_args(argv)
    {"sim": cmd_sim, "smoke": cmd_smoke}[a.cmd](a)


if __name__ == "__main__":
    main()
