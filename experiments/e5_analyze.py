"""E5 analysis: the 8-item Holm family, gates, progress guards (v4.1), worst-cell notes (docs/e5-additions-draft.md s3, s4).

Reads results/e5/s1_runs.csv, s2_runs.csv (written by e5_run.py) and results/e5/frozen.json; writes a Markdown/JSON
report. Written and tested on synthetic data only (tests/test_e5_analyze.py); it has never seen decision data.

Statistics (all frozen in the spec)
  * S1 endpoint: pooled normalised depth  D_arm = mean over the 13 cells of mean_seed(x),  x = pen_max / d_safe.
    Items 1-5: ln((D_X + eps)/(D_Y + eps)) < 0, eps = 0.001 (also in the delta-method SE).
    Item 7: theta = 0.2 D_M0 + 0.8 D_M1p99 - D_M5 > 0 (linear).
    S2 items 6, 8: pooled (8 cells, equal weight) paired collision-rate difference < 0.
  * p value: paired studentized bootstrap, resampling seeds within each cell, all arms of a seed together
    (B = 100 000, fixed numpy seed). t_obs = stat/SE, t* = (stat* - stat)/SE*, SE by the delta method;
    one-sided p = fraction of t* at least as extreme (towards H1) as t_obs. No "+1" correction (the spec says
    "the fraction"); with B = 100 000 the smallest p is 0 -> after x f it passes any Holm step, as it should.
  * One-sided 95 % bounds (gates, notes) come from the same bootstrap:  upper = stat - q05(t*) SE,  lower = stat - q95(t*) SE.
  * Holm: S1 p values x f (f from frozen.json, default 3) then merged with the S2 p values; k-th smallest vs 0.05/(9-k).
    Items that end up "not decidable" or guard-failed STAY in the family (the thresholds do not relax): conservative.
  * Gates: base-arm progress (R5, spec v4.1), progress guard (items 5-8), item-7 gate, D / D_M5 calibration failures and post-hoc
    matching check; verdict wording follows the spec.
Usage:  .venv/bin/python experiments/e5_analyze.py [--s1 f.csv] [--s2 f.csv] [--frozen f.json] [--out f.md] [--B 100000]
        .venv/bin/python experiments/e5_analyze.py nullcal --pilot-pi 0.3 --pilot-m1 0.1 [--reps 4000]   (post-pilot null calibration)
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EPS = 0.001
B_DEFAULT = 100_000
BOOT_SEED = 20261021
ALPHA = 0.05
FAMILY = 8
REACH_MARGIN = 0.05  # 5 pp
RETAIN = 0.8
# per-cell bound for the worst-cell note of item 7: 0.5 x E2 second-batch M0-level mean x_c (frozen in the spec; cell order of e2-rerun-cells.md)
B_C = [0.0106, 0.0104, 0.0562, 0.0106, 0.0099, 0.0098, 0.0104, 0.0087, 0.0100, 0.0082, 0.0102, 0.0103, 0.0175]
S2_CELL_NOTE = 0.03  # +3 pp
CONTRIB_CELLS = ("2", "12")

S1_ARMS = ("M0", "M2", "P", "M1p99", "D", "M5")
S2_ARMS = ("M0", "M1p99", "M5", "M6", "M5M6", "M1p99E3", "DM5")


# ----------------------------------------------------------------------------------- paired data
@dataclass
class Paired:
    """cells: name -> (n_c, K) array, column k = arm ``arms[k]``; row = one seed, all arms of that seed."""

    arms: list
    cells: dict

    def col(self, arm):
        return self.arms.index(arm)

    def one_cell(self, name):
        return Paired(self.arms, {name: self.cells[name]})


def build_paired(df: pd.DataFrame, arms, value, require=None, cells=None) -> Paired:
    """Pivot rows (cell, seed, arm) into per-cell paired arrays.

    value:   column name (e.g. 'x', 'collided', 'reach') or a callable(df) -> Series.
    require: None, or a column name (e.g. 'clean') that must be True in ALL the arms of a seed (E-type comparisons).
    Seeds with undefined T_ideal are dropped for every arm (the analysis reports how many)."""
    d = df[~df.ideal_undefined.fillna(False).astype(bool)] if "ideal_undefined" in df else df
    d = d[d.arm.isin(arms)].copy()
    d["_v"] = value(d) if callable(value) else d[value].astype(float)
    if require:
        d["_ok"] = d[require].astype(bool)
    out = {}
    for c, g in d.groupby("cell", sort=False):
        if cells is not None and str(c) not in cells:
            continue
        piv = g.pivot_table(index="seed", columns="arm", values="_v", aggfunc="first")
        piv = piv.reindex(columns=list(arms))
        ok = piv.notna().all(axis=1)
        if require:
            okp = g.pivot_table(index="seed", columns="arm", values="_ok", aggfunc="first").reindex(columns=list(arms))
            ok &= okp.fillna(False).astype(bool).all(axis=1)
        out[str(c)] = piv[ok].to_numpy(float)
    return Paired(list(arms), out)


# ------------------------------------------------------------------------------------ bootstrap
@dataclass
class Boot:
    theta: float
    se: float
    t_obs: float
    t_star: np.ndarray
    p_less: float  # H1: theta < 0
    p_greater: float  # H1: theta > 0
    lower95: float  # one-sided 95 % lower bound
    upper95: float


def _moments(Y):
    """Y (..., n, K) -> mean (..., K), covariance of the mean (..., K, K) = sample cov / n."""
    n = Y.shape[-2]
    m = Y.mean(axis=-2)
    c = Y - m[..., None, :]
    cov = np.matmul(np.swapaxes(c, -1, -2), c) / max(n - 1, 1)  # batched BLAS: ~3x faster than einsum here
    return m, cov / n


def _stat(M, V, kind, ia, ib, w, eps, C):
    """M (..., C, K) cell means, V (..., C, K, K) cell mean-covariances -> (stat, se) of the pooled equal-weight mean."""
    Mp = M.mean(axis=-2)  # (..., K)
    Vp = V.sum(axis=-3) / C**2  # (..., K, K)
    if kind == "ln":
        theta = np.log((Mp[..., ia] + eps) / (Mp[..., ib] + eps))
        g = np.zeros(Mp.shape)
        g[..., ia] = 1.0 / (Mp[..., ia] + eps)
        g[..., ib] = -1.0 / (Mp[..., ib] + eps)
    else:
        theta = Mp @ w
        g = np.broadcast_to(w, Mp.shape)
    var = np.einsum("...k,...kl,...l->...", g, Vp, g)
    return theta, np.sqrt(np.maximum(var, 0.0))


def boot(data: Paired, *, kind="lin", a=None, b=None, weights=None, eps=EPS, B=B_DEFAULT, seed=BOOT_SEED,
         batch=None) -> Boot:
    """Pooled statistic over the cells of ``data`` with its paired studentized bootstrap.

    kind 'ln':  ln((D_a + eps)/(D_b + eps));   kind 'lin': sum_k weights[arm_k] * D_arm_k  (weights: dict arm -> w)."""
    arms = data.arms
    K = len(arms)
    w = np.zeros(K)
    if kind == "lin":
        for arm, v in weights.items():
            w[arms.index(arm)] = v
    ia, ib = (arms.index(a), arms.index(b)) if kind == "ln" else (0, 0)
    names = list(data.cells)
    C = len(names)
    Ms, Vs = [], []
    for c in names:
        m, v = _moments(data.cells[c])
        Ms.append(m)
        Vs.append(v)
    M, V = np.stack(Ms), np.stack(Vs)
    theta, se = _stat(M, V, kind, ia, ib, w, eps, C)
    theta, se = float(theta), float(se)

    rng = np.random.default_rng(seed)
    nmax = max(len(data.cells[c]) for c in names)
    batch = batch or max(1, min(B, int(4e6 // (nmax * K * C + 1))))
    ts = []
    done = 0
    while done < B:
        bb = min(batch, B - done)
        Mb, Vb = [], []
        for c in names:
            Y = data.cells[c]
            idx = rng.integers(0, len(Y), (bb, len(Y)))
            m, v = _moments(Y[idx])  # (bb, n, K) -> (bb, K), (bb, K, K)
            Mb.append(m)
            Vb.append(v)
        th, s = _stat(np.stack(Mb, axis=1), np.stack(Vb, axis=1), kind, ia, ib, w, eps, C)
        with np.errstate(divide="ignore", invalid="ignore"):
            ts.append(np.where(s > 0, (th - theta) / s, 0.0))
        done += bb
    t_star = np.concatenate(ts)
    if se > 0:
        t_obs = theta / se
        p_less = float(np.mean(t_star <= t_obs))
        p_greater = float(np.mean(t_star >= t_obs))
        lower, upper = theta - np.quantile(t_star, 0.95) * se, theta - np.quantile(t_star, 0.05) * se
    else:  # all runs identical: no information about the sign
        t_obs, p_less, p_greater, lower, upper = 0.0, 1.0, 1.0, theta, theta
    return Boot(theta, se, float(t_obs), t_star, p_less, p_greater, float(lower), float(upper))


# ---------------------------------------------------------------------------------------- Holm
def holm(pvals: dict, alpha=ALPHA, m=FAMILY):
    """pvals: item -> p (already multiplied by f for S1). Step-down: k-th smallest vs alpha/(m-k+1).
    Returns item -> dict(p, threshold, reject)."""
    order = sorted(pvals, key=lambda k: pvals[k])
    out, stop = {}, False
    for k, item in enumerate(order, start=1):
        thr = alpha / (m - k + 1)
        rej = (not stop) and pvals[item] <= thr
        stop = stop or not rej
        out[item] = dict(p=pvals[item], threshold=thr, reject=bool(rej))
    return out


# ------------------------------------------------------------------------------------- the family
def mean_over_cells(P: Paired, arm):
    j = P.col(arm)
    return float(np.mean([P.cells[c][:, j].mean() for c in P.cells]))


def progress_diff(df, cells, test, comp, B, seed=BOOT_SEED):
    """Progress guard (spec v4.1): mean P(test) - mean P(comp), pooled equal-weight paired difference."""
    P = build_paired(df, [test, comp], "P", cells=cells)
    return boot(P, kind="lin", weights={test: 1.0, comp: -1.0}, B=B, seed=seed)


def e_match(df, d_arm, target, cells, B, seed=BOOT_SEED):
    """E(D) - E(target), E = P_ref - P (progress loss), all seeds (13 / 8 cells, equal weight)."""
    P = build_paired(df, [d_arm, target], "E", cells=cells)
    r = boot(P, kind="lin", weights={d_arm: 1.0, target: -1.0}, B=B, seed=seed)
    return r, mean_over_cells(P, target)


@dataclass
class Item:
    n: int
    name: str
    data: str
    h1: str
    boot: Boot | None = None
    p_raw: float = np.nan
    p_adj: float = np.nan
    holm: dict = field(default_factory=dict)
    status: str = ""
    notes: list = field(default_factory=list)


def analyse(s1: pd.DataFrame | None, s2: pd.DataFrame | None, frozen: dict, B=B_DEFAULT) -> dict:
    f = float(frozen.get("f", 3))
    items: dict[int, Item] = {}
    report: dict = dict(f=f, B=B, items={}, descriptive={})
    c1 = sorted({str(c) for c in s1.cell}) if s1 is not None else []
    c2 = sorted({str(c) for c in s2.cell}) if s2 is not None else []

    # ---------------------------------------------------------------- S1
    if s1 is not None:
        X = build_paired(s1, S1_ARMS, "x")
        spec = {1: ("M2 vs M0", ("M2", "M0")), 2: ("M1-p99 vs M0", ("M1p99", "M0")), 3: ("P vs M0", ("P", "M0")),
                4: ("M1-p99 vs D", ("M1p99", "D")), 5: ("M5 vs M0", ("M5", "M0"))}
        for n, (name, (a, b)) in spec.items():
            r = boot(X, kind="ln", a=a, b=b, B=B)
            it = Item(n, name, "S1", "ln(D_X/D_Y) < 0", r, r.p_less)
            it.p_adj = min(1.0, r.p_less * f)
            items[n] = it
        r7 = boot(X, kind="lin", weights={"M0": 1 - RETAIN, "M1p99": RETAIN, "M5": -1.0}, B=B)
        it = Item(7, "M5 retains M1-p99 effect", "S1", "0.2 D_M0 + 0.8 D_M1 - D_M5 > 0", r7, r7.p_greater)
        it.p_adj = min(1.0, r7.p_greater * f)
        items[7] = it
        report["descriptive"]["S1_pooled_depth"] = {a: mean_over_cells(X, a) for a in S1_ARMS}
        report["descriptive"]["S1_contrib_cells"] = contributions(X, CONTRIB_CELLS)
    # ---------------------------------------------------------------- S2
    if s2 is not None:
        Cc = build_paired(s2, S2_ARMS, "collided")
        for n, name, w in [(6, "M5 vs D_M5 (dynamic value)", {"M5": 1.0, "DM5": -1.0}),
                           (8, "M5+M6 vs M5 (M6 marginal value)", {"M5M6": 1.0, "M5": -1.0})]:
            r = boot(Cc, kind="lin", weights=w, B=B)
            it = Item(n, name, "S2", "collision-rate difference < 0", r, r.p_less)
            it.p_adj = r.p_less
            items[n] = it
        report["descriptive"]["S2_collision_rate"] = {a: mean_over_cells(Cc, a) for a in S2_ARMS}

    # ------------------------------------------------------------- Holm over the family
    ph = {n: it.p_adj for n, it in items.items()}
    hm = holm(ph)
    for n, it in items.items():
        it.holm = hm[n]

    # ---------------------------------------------------------------- gates and verdicts
    def progress_gate_base(df, cells, arm):
        r = progress_diff(df, cells, "M0", arm, B=min(B, 20000))
        return r.upper95 > REACH_MARGIN, r.upper95

    def guard(df, cells, test, comp):
        r = progress_diff(df, cells, test, comp, B=min(B, 20000))
        return r.lower95 >= -REACH_MARGIN, r.lower95

    status: dict[int, tuple[str, list]] = {}
    if s1 is not None:
        base_fail = {}
        for arm in ("M1p99", "D"):
            base_fail[arm] = progress_gate_base(s1, c1, arm)
        report["descriptive"]["S1_base_arm_progress_gap_upper95"] = {k: v[1] for k, v in base_fail.items()}
        cal = frozen.get("delta_D_calibration", {})
        n_fail_d = sum(1 for v in cal.values() if (not v["matched"]) or v.get("baseline_disabled"))
        for n in (1, 2, 3, 4, 5, 7):
            notes, undecidable = [], None
            if n in (2, 4, 7) and base_fail["M1p99"][0]:
                undecidable = "基準臂失能（M1-p99）：無法判定"
            if n == 4 and base_fail["D"][0]:
                undecidable = "基準臂失能（D）：無法判定"
            if n == 4 and undecidable is None and n_fail_d > 2:
                undecidable = f"D 匹配失敗／失能格數 {n_fail_d} > 2/13：無法判定"
            if n == 4 and undecidable is None:
                r, e_t = e_match(s1, "D", "M1p99", c1, min(B, 20000))
                tol = 0.02  # 2 pp of progress (spec v4.1)
                report["descriptive"]["item4_E_D_minus_E_M1_lower95"] = (r.lower95, -tol)
                if r.lower95 < -tol:
                    undecidable = "保守度不匹配，無法判定"
            if n == 7 and undecidable is None:
                g = boot(build_paired(s1, ["M0", "M1p99"], "x"), kind="lin", weights={"M0": 1.0, "M1p99": -1.0}, B=min(B, 20000))
                report["descriptive"]["item7_gate_M0_minus_M1_lower95"] = g.lower95
                if g.lower95 <= 0:
                    undecidable = "前置閘門未過（M0 − M1-p99 下界 ≤ 0）：無法判定"
            if n in (1, 3):
                ok, lo = guard(s1, c1, "M2" if n == 1 else "P", "M0")
                if not ok:
                    notes.append(f"以進度下降換得（進度差下界 {lo:.3f}）")
            if n in (5, 7):
                comp = "M0" if n == 5 else "M1p99"
                ok, lo = guard(s1, c1, "M5", comp)
                if not ok and undecidable is None:
                    undecidable = f"以進度換得，不判定（進度差下界 {lo:.3f}）"
            status[n] = (undecidable or "", notes)
    if s2 is not None:
        base_fail_dm5 = progress_gate_base(s2, c2, "DM5")
        report["descriptive"]["S2_base_arm_progress_gap_upper95"] = {"DM5": base_fail_dm5[1]}
        cal = frozen.get("delta_DM5_calibration", {})
        n_fail = sum(1 for v in cal.values() if (not v["matched"]) or v.get("baseline_disabled"))
        und6 = None
        if base_fail_dm5[0]:
            und6 = "基準臂失能（D_M5）：無法判定"
        elif n_fail > 1:
            und6 = f"D_M5 匹配失敗／失能格數 {n_fail} > 1/8：無法判定"
        else:
            r, e_t = e_match(s2, "DM5", "M5", c2, min(B, 20000))
            tol = 0.02  # 2 pp of progress (spec v4.1)
            report["descriptive"]["item6_E_DM5_minus_E_M5_lower95"] = (r.lower95, -tol)
            if r.lower95 < -tol:
                und6 = "保守度不匹配，無法判定"
        ok, lo = guard(s2, c2, "M5", "DM5")
        if not ok and und6 is None:
            und6 = f"以進度換得，不判定（進度差下界 {lo:.3f}）"
        status[6] = (und6 or "", [])
        ok, lo = guard(s2, c2, "M5M6", "M5")
        status[8] = ("" if ok else f"以進度換得，不判定（進度差下界 {lo:.3f}）", [])

    for n, it in items.items():
        und, notes = status.get(n, ("", []))
        it.notes += notes
        if und:
            it.status = und
        elif it.holm["reject"]:
            it.status = "通過"
        else:
            b = it.boot
            worse = (b.lower95 > 0) if it.h1.endswith("< 0") else (b.upper95 < 0)
            it.status = "較差（描述）" if worse else "不確定"

    # ---------------------------------------------------------------- worst-cell notes and triggers
    if s1 is not None and 7 in items:
        Xc = build_paired(s1, S1_ARMS, "x")
        for c in Xc.cells:
            r = boot(Xc.one_cell(c), kind="lin", weights={"M5": 1.0, "M1p99": -1.0}, B=min(B, 5000))
            bc = B_C[int(c)] if c.isdigit() and int(c) < len(B_C) else None
            if bc is not None and r.upper95 > bc:
                items[7].notes.append(f"最差格附註：格 {c} 的 D_M5 − D_M1 上界 {r.upper95:.4f} > b_c = {bc}；不得寫「各格皆保留」")
    if s2 is not None:
        Cc2 = build_paired(s2, S2_ARMS, "collided")
        for n, w in [(6, {"M5": 1.0, "DM5": -1.0}), (8, {"M5M6": 1.0, "M5": -1.0})]:
            if n in items:
                for c in Cc2.cells:
                    r = boot(Cc2.one_cell(c), kind="lin", weights=w, B=min(B, 5000))
                    if r.upper95 > S2_CELL_NOTE:
                        items[n].notes.append(f"最差格附註：格 {c} 差的單尾 95% 上界 {r.upper95:.3f} > +3 pp")
    report["descriptive"]["rates"] = {k: rates(df) for k, df in (("S1", s1), ("S2", s2)) if df is not None}
    report["items"] = {n: dict(name=it.name, data=it.data, h1=it.h1, theta=it.boot.theta, se=it.boot.se,
                               p_raw=it.p_raw, p_adj=it.p_adj, holm_threshold=it.holm["threshold"],
                               holm_reject=it.holm["reject"], status=it.status, notes=it.notes,
                               lower95=it.boot.lower95, upper95=it.boot.upper95) for n, it in sorted(items.items())}
    return report


def contributions(P: Paired, cells):
    """Share of cells ``cells`` in D_M0 (equal weight) and in theta = 0.2 M0 + 0.8 M1 - M5."""
    out = {}
    m0, m1, m5 = (P.col(a) for a in ("M0", "M1p99", "M5"))
    tot0 = np.mean([P.cells[c][:, m0].mean() for c in P.cells])
    th = {c: (1 - RETAIN) * P.cells[c][:, m0].mean() + RETAIN * P.cells[c][:, m1].mean() - P.cells[c][:, m5].mean() for c in P.cells}
    tot_th = np.mean(list(th.values()))
    for c in cells:
        if c in P.cells:
            out[c] = dict(share_D_M0=float(P.cells[c][:, m0].mean() / len(P.cells) / tot0) if tot0 else np.nan,
                          share_theta=float(th[c] / len(P.cells) / tot_th) if tot_th else np.nan)
    return out


def rates(df: pd.DataFrame) -> dict:
    """Per arm: mean progress P, mean E (progress loss), reach / clean rate and stagnation (descriptive only),
    M6 trigger rate, A > A_max rate."""
    d = df[~df.ideal_undefined.fillna(False).astype(bool)] if "ideal_undefined" in df else df
    out = {}
    for arm, g in d.groupby("arm"):
        out[arm] = dict(n=int(len(g)), P=float(g.P.mean()), reach=float(g.reach.mean()), clean=float(g.clean.mean()),
                        stagnation=float(1 - g.reach.mean()), E_mean=float(g.E.mean()),
                        m6_trigger=float(g.n_ghost.sum() / g.n_rows.sum()) if "n_ghost" in g and g.n_rows.sum() else np.nan,
                        over_amax=float(g.n_over_amax.sum() / g.age_n.sum()) if "age_n" in g and g.age_n.sum() else np.nan,
                        n_infeasible_per_solve=float(g.n_infeasible.sum() / g.n_solves.sum()) if "n_solves" in g and g.n_solves.sum() else np.nan)
    out["_ideal_undefined_rows"] = int(df.ideal_undefined.fillna(False).astype(bool).sum()) if "ideal_undefined" in df else 0
    return out


def to_markdown(rep: dict) -> str:
    L = [f"# E5 analysis (f = {rep['f']}, B = {rep['B']})", "",
         "| # | comparison | stat | SE | p raw | p (x f for S1) | Holm thr | result |", "|---|---|---|---|---|---|---|---|"]
    for n, it in rep["items"].items():
        L.append(f"| {n} | {it['name']} | {it['theta']:.4g} | {it['se']:.3g} | {it['p_raw']:.4g} | {it['p_adj']:.4g} | "
                 f"{it['holm_threshold']:.5f} | {it['status']} |")
    for n, it in rep["items"].items():
        for note in it["notes"]:
            L.append(f"- item {n}: {note}")
    L += ["", "```json", json.dumps(rep["descriptive"], indent=1, default=float), "```"]
    return "\n".join(L)


# ------------------------------------------------------------------ post-pilot null calibration
def null_calibration(base: dict, pi: float, m1: float, n: int = 200, reps: int = 4000, B: int = 2000, seed: int = 1):
    """Type-I error of the studentized-bootstrap p values at the Holm first step 0.05/8, for f in {3,4,5}.

    base: cell -> 1-D array of M0-level normalised depths (E2 second batch, group A).  pi, m1: pilot estimates
    (fraction of non-zero runs of M1-p99 / M5, and the share of the M0 mean they keep).  Constructions (all on the
    H0 boundary of the item): (a) split-half: both arms drawn from the same cell pool (items 1-5, independent);
    (b) item 2 / item 4: M1-p99 is zero-inflated with the SAME mean as its comparator (M0 resp. D = zero-inflated
    with mean m1 x M0); (c) item 7: theta = 0 with M1 = zero-inflated (mean m1 x M0), M5 zero-inflated with mean
    0.2 M0 + 0.8 M1, independent and paired (the same Bernoulli mask) versions.
    Returns dict construction -> {f: realised type-I error of 'p x f <= 0.05/8'} plus 'f_chosen'."""
    rng = np.random.default_rng(seed)
    cells = list(base)
    thr = ALPHA / FAMILY

    def draw(arr, size):
        return arr[rng.integers(0, len(arr), size)]

    def zi(arr, size, mean_target, mask=None):
        """zero-inflated heavy-tailed draw with expected value mean_target: Bernoulli(pi) x pool, scaled."""
        x = draw(arr, size)
        m = (rng.random(size) < pi) if mask is None else mask
        scale = mean_target / (pi * arr.mean()) if arr.mean() > 0 else 0.0
        return x * m * scale, m

    res = {k: [] for k in ("items1_5_split", "item2_boundary", "item4_boundary", "item7_indep", "item7_paired")}
    for r in range(reps):
        d = {k: {} for k in res}
        for c in cells:
            pool = np.asarray(base[c], float)
            mu = pool.mean()
            a, b = draw(pool, n), draw(pool, n)
            d["items1_5_split"][c] = np.stack([a, b], 1)
            z, _ = zi(pool, n, mu)  # M1 with the SAME mean as M0
            d["item2_boundary"][c] = np.stack([z, draw(pool, n)], 1)
            za, _ = zi(pool, n, m1 * mu)
            zb, _ = zi(pool, n, m1 * mu)
            d["item4_boundary"][c] = np.stack([za, zb], 1)
            m1x, mask = zi(pool, n, m1 * mu)
            m0x = draw(pool, n)
            target = (1 - RETAIN) * mu + RETAIN * m1 * mu
            m5i, _ = zi(pool, n, target)
            m5p = (draw(pool, n) * mask) * (target / (pi * mu)) if mu > 0 else np.zeros(n)
            d["item7_indep"][c] = np.stack([m0x, m1x, m5i], 1)
            d["item7_paired"][c] = np.stack([m0x, m1x, m5p], 1)
        sd = seed + r
        res["items1_5_split"].append(boot(Paired(["a", "b"], d["items1_5_split"]), kind="ln", a="a", b="b", B=B, seed=sd).p_less)
        res["item2_boundary"].append(boot(Paired(["m1", "m0"], d["item2_boundary"]), kind="ln", a="m1", b="m0", B=B, seed=sd).p_less)
        res["item4_boundary"].append(boot(Paired(["m1", "d"], d["item4_boundary"]), kind="ln", a="m1", b="d", B=B, seed=sd).p_less)
        for k in ("item7_indep", "item7_paired"):
            res[k].append(boot(Paired(["M0", "M1p99", "M5"], d[k]), kind="lin",
                               weights={"M0": 1 - RETAIN, "M1p99": RETAIN, "M5": -1.0}, B=B, seed=sd).p_greater)
    out = {k: {f: float(np.mean(np.array(v) * f <= thr)) for f in (3, 4, 5)} for k, v in res.items()}
    ok = [f for f in (3, 4, 5) if all(out[k][f] <= thr * 1.3 for k in out)]
    out["f_chosen"] = ok[0] if ok else None  # None: even f = 5 fails -> affected items become exploratory
    return out


def main():
    argv = sys.argv[1:]
    if argv and argv[0] == "nullcal":
        # driver: E2 second-batch group-A normalised depths (M0-level) as the base pool, pilot (pi, m1) as given
        g0 = lambda flag, default: argv[argv.index(flag) + 1] if flag in argv else default
        runs = pd.read_csv(ROOT / "results" / "e2_rerun" / "runs.csv")
        dsafe = pd.read_csv(ROOT / "docs" / "e2-rerun-cells.csv").set_index("cell").d_safe
        runs = runs[runs.group == "A"]
        base = {str(c): (s.pen_max / dsafe[c]).values for c, s in runs.groupby("cell")}
        out = null_calibration(base, float(g0("--pilot-pi", 0.3)), float(g0("--pilot-m1", 0.15)),
                               n=int(g0("--n", 200)), reps=int(g0("--reps", 4000)), B=int(g0("--B", 2000)),
                               seed=int(g0("--seed", 1)))
        out["pilot_pi"], out["pilot_m1"] = float(g0("--pilot-pi", 0.3)), float(g0("--pilot-m1", 0.15))
        out["reps"], out["B"], out["n"] = int(g0("--reps", 4000)), int(g0("--B", 2000)), int(g0("--n", 200))
        dst = Path(g0("--out", ROOT / "results" / "power" / "e5_nullcal_post_pilot.json"))
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(json.dumps(out, indent=1))
        print(json.dumps(out, indent=1))
        return
    g = lambda flag, default: argv[argv.index(flag) + 1] if flag in argv else default
    res = ROOT / "results" / "e5"
    s1p, s2p = Path(g("--s1", res / "s1_runs.csv")), Path(g("--s2", res / "s2_runs.csv"))
    fz = Path(g("--frozen", res / "frozen.json"))
    s1 = pd.read_csv(s1p) if s1p.exists() else None
    s2 = pd.read_csv(s2p) if s2p.exists() else None
    frozen = json.loads(fz.read_text()) if fz.exists() else {}
    rep = analyse(s1, s2, frozen, B=int(g("--B", B_DEFAULT)))
    out = Path(g("--out", res / "analysis.md"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(to_markdown(rep))
    print(to_markdown(rep))


if __name__ == "__main__":
    main()
