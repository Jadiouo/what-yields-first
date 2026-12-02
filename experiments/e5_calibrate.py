"""E5 calibrations (docs/e5-additions-draft.md s2, s6): p99 of the information age, and the D / D_M5 offset Delta.

Nothing here runs by itself at import. Sub-commands (each writes into results/e5/frozen.json, merging):
  p99-s1   per S1 cell: p99 of the used information age on the age channel only (seeds 62000-62099)
  p99-s2   per platform: same on the S2 channel incl. outages (seeds 63000-63199)
  delta-d  per S1 cell: bisection of Delta so that E(D) matches E(M1-p99)   (seeds 61000-61039)
  delta-dm5 per S2 cell: bisection of Delta so that E(D_M5) matches E(M5)   (seeds 64000-64199)
Heavy (set a memory limit): systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice -n 10 \
    .venv/bin/python experiments/e5_calibrate.py delta-d [--cells 0,1] [--workers 2]

Bisection rules (frozen, "r2 M3"):
  * search interval [0, 0.5 d_safe], at most 12 evaluations;
  * E = P_ref - P_arm (progress loss, spec v4.1), mean over ALL calibration seeds (none excluded); match
    criterion |E_D - E_target| <= 2 pp;
  * no match within 12 evaluations -> take the Delta with the smallest |E_D - E_target|, flag "match_failed";
  * if unmatched, evaluate D at Delta = 0.5 d_safe: if its mean progress is below M0's by more than 5 pp
    (one-sided 95 % upper bound of the paired difference) -> flag "baseline_disabled".
Cells with either flag are counted: > 2 of 13 (S1, item 4) or > 1 of 8 (S2, item 6) -> the item is
"not decidable" (checked in e5_analyze.py).
"""
from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e5_run as R  # noqa: E402
import e5_seed_check  # noqa: E402
from mrdc.sim import channel_probe  # noqa: E402

MAX_EVALS = 12
E_TOL = 0.02  # |E_D - E_target| <= 2 pp of progress (spec v4.1)
PROGRESS_GAP = 0.05
MAX_FAIL = {"s1": 2, "s2": 1}  # cells (of 13 / of 8) that may fail before the item is not decidable
Z95 = 1.6449


def e_tol(e_target: float = 0.0) -> float:
    return E_TOL


def bisect_delta(eval_fn, d_safe: float, max_evals: int = MAX_EVALS):
    """Bisection of Delta in [0, 0.5 d_safe]. ``eval_fn(delta) -> (E_D, E_target, n_common)`` where both E are
    computed on the seeds where D (at this delta) and the target arm are both clean.

    Returns dict(delta, matched, n_evals, trace). E_D is assumed to grow with Delta (a more conservative D
    takes longer); the sign of E_D - E_target steers the bisection. NaN E (nobody clean) is treated as
    'too conservative' (D stalls) and steers down.
    """
    lo, hi = 0.0, 0.5 * d_safe
    best, trace = None, []
    for _ in range(max_evals):
        mid = 0.5 * (lo + hi)
        e_d, e_t, n = eval_fn(mid)
        diff = (e_d - e_t) if np.isfinite(e_d) and np.isfinite(e_t) else np.inf
        trace.append(dict(delta=mid, E_D=e_d, E_target=e_t, n_common=n, diff=diff))
        if best is None or abs(diff) < abs(best["diff"]):
            best = trace[-1]
        if np.isfinite(diff) and abs(diff) <= e_tol(e_t):
            return dict(delta=mid, matched=True, n_evals=len(trace), trace=trace)
        if diff > 0:  # D already more conservative than the target (or stalled): shrink
            hi = mid
        else:
            lo = mid
    return dict(delta=best["delta"], matched=False, n_evals=len(trace), trace=trace)


def progress_gap_upper(p_m0: np.ndarray, p_d: np.ndarray, B: int = 4000, seed: int = 0) -> float:
    """One-sided 95 % upper bound (percentile bootstrap, paired seeds) of mean P(M0) - mean P(D)."""
    d = np.asarray(p_m0, float) - np.asarray(p_d, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), (B, len(d)))
    return float(np.quantile(d[idx].mean(axis=1), 0.95))


# -------------------------------------------------------------------- D / D_M5 on real cells
def _arm_rows(cell, arm, seeds, fr, delta=None, p_ref=None):
    return [R.run_arm(cell, arm, s, fr, p_ref[s], delta=delta) for s in seeds]


def _common_E(rows_d, rows_t):
    """Mean progress loss E of D and of the target over all seeds; -> (E_D, E_target, n)."""
    return (float(np.mean([r["E"] for r in rows_d])), float(np.mean([r["E"] for r in rows_t])), len(rows_d))


def calibrate_cell(args):
    """args = (kind 'D'|'DM5', cell, seeds, frozen dict[, max_evals]) -> dict for frozen.json."""
    kind, cell, seeds, fd, *rest = args
    max_evals = rest[0] if rest else MAX_EVALS
    fr = R.Frozen(fd)
    target = "M1p99" if kind == "D" else "M5"
    p_ref = {s: R.ref_progress(cell, s, fr) for s in seeds}
    rows_t = _arm_rows(cell, target, seeds, fr, p_ref=p_ref)
    rows_0 = _arm_rows(cell, "M0", seeds, fr, p_ref=p_ref)

    def eval_fn(delta):
        rows_d = _arm_rows(cell, "D", seeds, fr, delta=delta, p_ref=p_ref)
        return _common_E(rows_d, rows_t)

    res = bisect_delta(eval_fn, cell.d_safe, max_evals)
    out = dict(cell=cell.key, kind=kind, delta=res["delta"], matched=res["matched"], n_evals=res["n_evals"],
               trace=res["trace"], n_seeds=len(seeds), baseline_disabled=False)
    if not res["matched"]:
        rows_hi = _arm_rows(cell, "D", seeds, fr, delta=0.5 * cell.d_safe, p_ref=p_ref)
        gap = progress_gap_upper([r["P"] for r in rows_0], [r["P"] for r in rows_hi])
        out.update(baseline_disabled=bool(gap > PROGRESS_GAP), progress_gap_upper_at_max=gap)
    return out


# ------------------------------------------------------------------------------ p99 of the age
def age_p99(cell, seeds, duration: float, fr=None) -> dict:
    """Pooled p99 of the used information age on the channel alone (no robots; complete graph)."""
    ages = []
    for s in seeds:
        if cell.kind == "s1":
            ch, phase = R.DelayChannel(0.0, prime_initial=True), np.random.default_rng(s).uniform(0, cell.t_c, R.N)
        else:
            s2 = R.make_s2_channel(s, R.N, cell.t_c, horizon=duration + 10.0)
            ch, phase = s2.channel, s2.phase
        for t, _, box in channel_probe(ch, R.N, duration, cell.t_c, phase=phase, seed=s):
            if t >= R.WARMUP_S:
                ages.extend(t - m.stamp for m in box)
    a = np.asarray(ages)
    return dict(p99=float(np.quantile(a, 0.99)), mean=float(a.mean()), max=float(a.max()), n=int(len(a)))


def _p99_job(args):
    cell, seeds, duration = args
    return cell, age_p99(cell, seeds, duration)


def merge_frozen(update: dict, path: Path | None = None):
    path = path or R.OUT / "frozen.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    cur = json.loads(path.read_text()) if path.exists() else {}
    for k, v in update.items():
        if isinstance(v, dict) and isinstance(cur.get(k), dict):
            cur[k].update(v)
        else:
            cur[k] = v
    path.write_text(json.dumps(cur, indent=1, default=float))
    return cur


def failure_count(calib: dict) -> int:
    return sum(1 for v in calib.values() if (not v["matched"]) or v.get("baseline_disabled"))


def main():
    e5_seed_check.check()
    cmd = sys.argv[1]
    cells = sys.argv[sys.argv.index("--cells") + 1].split(",") if "--cells" in sys.argv else None
    workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 2
    fr = R.Frozen.load()
    s1 = [c for c in R.s1_cells() if cells is None or c.key in cells]
    s2 = [c for c in R.s2_cells() if cells is None or c.key in cells]
    if cmd == "p99-s1":
        seeds = range(62000, 62100)
        assert e5_seed_check.in_range("S1 p99 calibration", seeds)
        with Pool(workers) as p:
            res = p.map(_p99_job, [(c, seeds, max(20.0, 3 * R.make_scenario(c.scenario, R.N, 0, d_safe=c.d_safe, v_max=c.v_max).duration / 3)) for c in s1])
        merge_frozen({"p99": {"s1": {c.key: r["p99"] for c, r in res}}, "p99_detail": {"s1": {c.key: r for c, r in res}}})
    elif cmd == "p99-s2":
        seeds = range(63000, 63200)
        assert e5_seed_check.in_range("S2 p99 calibration", seeds)
        one = {}
        for c in s2:  # platform x T_c x roam: one value per platform (pooled over its scenarios' channel = same channel)
            one.setdefault(c.platform, c)
        with Pool(workers) as p:
            res = p.map(_p99_job, [(c, seeds, 30.0) for c in one.values()])
        merge_frozen({"p99": {"s2": {c.platform: r["p99"] for c, r in res}}, "p99_detail": {"s2": {c.platform: r for c, r in res}}})
    elif cmd in ("delta-d", "delta-dm5"):
        kind, name, cs = ("D", "S1 D calibration", s1) if cmd == "delta-d" else ("DM5", "S2 D_M5 calibration", s2)
        seeds = list(range(61000, 61040)) if kind == "D" else list(range(64000, 64200))
        assert e5_seed_check.in_range(name, seeds)
        with Pool(workers) as p:
            res = p.map(calibrate_cell, [(kind, c, seeds, fr.d) for c in cs])
        key = "delta_D" if kind == "D" else "delta_DM5"
        merge_frozen({key: {r["cell"]: r["delta"] for r in res},
                      f"{key}_calibration": {r["cell"]: r for r in res}})
        print("cells failing (match failed or baseline disabled):", failure_count({r["cell"]: r for r in res}),
              "allowed:", MAX_FAIL["s1" if kind == "D" else "s2"])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
