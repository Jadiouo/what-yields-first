"""Equivalence bounds and sample sizes for E2/E4, computed from existing a5f results (no simulation re-run).

    .venv/bin/python experiments/power_analysis.py     ->  results/power/{power.md, power_cells.csv, trial.csv}

Everything is fixed here BEFORE any new data are collected (pre-registration of the algorithm):

 Primary depth statistic   pen_max [mm] per run (= max over time/pairs of (d_safe - dist)+; c_runs.csv column
                           ``pen_max`` is in METRES, converted here). Group level: median, p90 (reported), and
                           the MEAN (used for the ratio, because the median is ~0 in low-violation cells).
 Violation                 pen_max > 10 mm (1 cm, the project's "substantive violation").
 Effect scale (doubling)   group A (random phases, tau=0, mean age 25 ms) vs group B_msg (sync clocks, age
                           constantly T_c = 50 ms -> mean age doubled), same seeds.
                           d_rate = rate(B_msg) - rate(A);  R = mean pen(B_msg) / mean pen(A).
 Equivalence bound         delta_rate = d_rate / 4 ;  depth ratio in [R^(-1/4), R^(1/4)]   (f = 1/4, f configurable)
 Non-saturated cell        violation rate of A in [0.10, 0.90].
 Paired variance           rate:  Var(paired risk diff) = (b + c)/n  (b, c = discordant counts) at ~zero true effect.
                           depth: delta-method Var of ln(mean_X/mean_Y) for paired data.
                           Taken from the "null-like" pairs A-B and A-B2 (marginally same age), per cell.
 TOST sample size          n = (z_{1-alpha} + z_{1-beta/2})^2 * v / delta^2, alpha=.05 (90% CI), power .8,
                           true effect 0 (beta/2 because both one-sided tests must pass), v = n*Var.
"""
from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
IN = ROOT / "results" / "a5f" / "c_runs.csv"
OUT = ROOT / "results" / "power"
FRAC = 0.25          # equivalence bound = FRAC * doubling effect
VIOL_MM = 10.0       # 1 cm
SAT = (0.10, 0.90)
ALPHA, POWER = 0.05, 0.80
Z = norm.ppf(1 - ALPHA) + norm.ppf(1 - (1 - POWER) / 2)   # 2.926
NBOOT = 10000
rng = np.random.default_rng(20261019)


def wide() -> dict:
    d = pd.read_csv(IN)
    d["pen_mm"] = d.pen_max * 1000.0
    out = {}
    for (sc, g), s in d.groupby(["scenario", "gamma"]):
        w = s.pivot(index="seed", columns="group", values="pen_mm").sort_index()
        out[(sc, g)] = w
    return out


def lnratio_var(x, y):
    """n * Var of ln(mean x / mean y), paired, delta method."""
    mx, my = x.mean(), y.mean()
    if mx <= 0 or my <= 0:
        return np.nan
    c = np.cov(x, y, ddof=1)
    return c[0, 0] / mx**2 + c[1, 1] / my**2 - 2 * c[0, 1] / (mx * my)


def rate_diff(x, y):
    return float(((x > VIOL_MM).mean()) - ((y > VIOL_MM).mean()))


def boot_ci(x, y, stat, level=0.90):
    n = len(x)
    idx = rng.integers(0, n, (NBOOT, n))
    v = np.array([stat(x[i], y[i]) for i in idx])
    v = v[np.isfinite(v)]
    return np.quantile(v, [(1 - level) / 2, 1 - (1 - level) / 2])


def n_tost(v, delta):
    return Z**2 * v / delta**2


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    W = wide()
    rows = []
    for (sc, g), w in W.items():
        a, bm = w["A"].values, w["B_msg"].values
        ra = (a > VIOL_MM).mean()
        sat = not (SAT[0] <= ra <= SAT[1])
        # null-like pairs for variance
        disc, vln = [], []
        for other in ("B", "B2", "C"):
            o = w[other].values
            disc.append(((a > VIOL_MM) != (o > VIOL_MM)).mean())
            vln.append(lnratio_var(a, o))
        r = dict(scenario=sc, gamma=g, rate_A=ra, rate_Bmsg=(bm > VIOL_MM).mean(),
                 med_A=np.median(a), p90_A=np.quantile(a, .9), med_Bmsg=np.median(bm), p90_Bmsg=np.quantile(bm, .9),
                 mean_A=a.mean(), mean_Bmsg=bm.mean(), saturated=sat,
                 d_rate=(bm > VIOL_MM).mean() - ra, R_mean=bm.mean() / a.mean() if a.mean() > 0 else np.nan,
                 p_disc=float(np.mean(disc)), v_ln=float(np.nanmean(vln)),
                 sd_paired_diff_mm_A_B=float(np.std(a - w["B"].values, ddof=1)))
        rows.append(r)
    cells = pd.DataFrame(rows)
    ns = cells[~cells.saturated].copy()

    # per-cell bound and n
    ns["delta_rate"] = FRAC * ns.d_rate
    ns["ratio_lo"] = ns.R_mean ** (-FRAC)
    ns["ratio_hi"] = ns.R_mean ** FRAC
    ns["n_rate"] = n_tost(ns.p_disc, ns.delta_rate.abs())
    ns["n_depth"] = n_tost(ns.v_ln, FRAC * np.log(ns.R_mean))
    cells = cells.merge(ns[["scenario", "gamma", "delta_rate", "ratio_lo", "ratio_hi", "n_rate", "n_depth"]],
                        on=["scenario", "gamma"], how="left")
    cells.to_csv(OUT / "power_cells.csv", index=False)

    # pooled (common bound) analysis over non-saturated cells
    d_pool = ns.d_rate.mean()
    lnR_pool = np.log(ns.R_mean).mean()
    k = len(ns)
    N_rate = n_tost(ns.p_disc.mean(), FRAC * abs(d_pool))
    N_depth = n_tost(ns.v_ln.mean(), FRAC * lnR_pool)
    # between-cell heterogeneity of the DEPTH log-ratio in the null-like A-B contrast (inference; k is tiny)
    het = []
    for (sc, g), w in W.items():
        if ((sc, g) in set(zip(ns.scenario, ns.gamma))):
            het.append(np.log(w["B"].mean() / w["A"].mean()))
    tau2 = float(np.var(het, ddof=1)) if len(het) > 1 else np.nan
    # mixed model: Var(est) = v/N + tau2/k <= (FRAC*lnR/Z')^2 ; only feasible if tau2/k small
    zhalf = norm.ppf(1 - ALPHA) + norm.ppf(1 - (1 - POWER) / 2)
    maxse = FRAC * lnR_pool / zhalf
    mixed_room = maxse**2 - tau2 / k
    N_mixed = ns.v_ln.mean() / mixed_room if mixed_room > 0 else np.inf

    # ---- trial run on existing data: bounds from the pooled doubling effect (common bound)
    trial = []
    dlt = FRAC * abs(d_pool)
    lo_r, hi_r = np.exp(-FRAC * lnR_pool), np.exp(FRAC * lnR_pool)
    for (sc, g), w in W.items():
        if not ((ns.scenario == sc) & (ns.gamma == g)).any():
            continue
        a = w["A"].values
        for other, label in (("B", "A vs B (marginal)"), ("C", "A vs C (marginal)"), ("B2", "A vs B2 (bidirectional kept)")):
            o = w[other].values
            # rate: paired risk diff (A - other), 90% bootstrap CI
            d_hat = rate_diff(a, o)
            lo, hi = boot_ci(a, o, rate_diff)
            rate_v = "equivalent" if (lo > -dlt and hi < dlt) else ("NOT equivalent" if (lo > dlt or hi < -dlt) else "inconclusive")
            rr = lambda x, y: np.log(x.mean() / y.mean()) if x.mean() > 0 and y.mean() > 0 else np.nan
            r_hat = a.mean() / o.mean()
            lo2, hi2 = np.exp(boot_ci(a, o, rr))
            dep_v = "equivalent" if (lo2 > lo_r and hi2 < hi_r) else ("NOT equivalent" if (lo2 > hi_r or hi2 < lo_r) else "inconclusive")
            trial.append(dict(scenario=sc, gamma=g, contrast=label, rate_diff=d_hat, rate_ci_lo=lo, rate_ci_hi=hi,
                              rate_verdict=rate_v, ratio=r_hat, ratio_ci_lo=lo2, ratio_ci_hi=hi2, depth_verdict=dep_v))
    tr = pd.DataFrame(trial)
    tr.to_csv(OUT / "trial.csv", index=False)

    f = lambda x: f"{x:.3g}"
    L = ["# Power analysis for E2/E4 (from results/a5f/c_runs.csv; no re-simulation)\n",
         f"Bound = {FRAC} x doubling effect (A vs B_msg). alpha={ALPHA} (90% CI), power={POWER}, z-sum={Z:.3f}. "
         f"Violation = pen_max > {VIOL_MM:.0f} mm. Non-saturated = rate(A) in {SAT}.\n",
         "## 1. All cells (50 paired seeds each)\n",
         "| scenario | gamma | rate A | rate B_msg | median A / B_msg [mm] | p90 A / B_msg [mm] | mean A / B_msg [mm] | saturated |",
         "|---|---|---|---|---|---|---|---|"]
    for _, r in cells.iterrows():
        L.append(f"| {r.scenario} | {r.gamma} | {r.rate_A:.2f} | {r.rate_Bmsg:.2f} | {r.med_A:.2f} / {r.med_Bmsg:.2f} | "
                 f"{r.p90_A:.1f} / {r.p90_Bmsg:.1f} | {r.mean_A:.2f} / {r.mean_Bmsg:.2f} | {'yes' if r.saturated else 'no'} |")
    L += ["", "## 2. Non-saturated cells: doubling effect, bound, seeds per cell\n",
          "| scenario | gamma | d_rate [pp] | delta_rate [pp] | R = mean ratio | depth-ratio bound | discordant frac (A vs B/B2/C) | n seeds (rate) | n seeds (depth) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for _, r in ns.iterrows():
        L.append(f"| {r.scenario} | {r.gamma} | {100*r.d_rate:.1f} | {100*r.delta_rate:.1f} | {r.R_mean:.2f} | "
                 f"[{r.ratio_lo:.2f}, {r.ratio_hi:.2f}] | {r.p_disc:.2f} | {r.n_rate:.0f} | {r.n_depth:.0f} |")
    L += ["", f"## 3. Pooled over {k} non-saturated cells (common bound)\n",
          f"- pooled doubling effect: d_rate = {100*d_pool:.1f} pp, R (geometric mean of cell ratios) = {np.exp(lnR_pool):.2f}",
          f"- common bound: rate +-{100*dlt:.1f} pp; depth ratio [{lo_r:.2f}, {hi_r:.2f}]",
          f"- total paired seeds, fixed-effect pooling (cells share the effect, no between-cell variance): rate {N_rate:.0f}, depth {N_depth:.0f}",
          f"- between-cell SD of ln(mean B/mean A) (null-like contrast), k={len(het)}: {np.sqrt(tau2):.3f} (tau^2={tau2:.4f}); "
          f"mixed-model total (Var = v/N + tau^2/k): {'infeasible (tau^2/k exceeds the allowed variance; adding seeds cannot help, add cells)' if not np.isfinite(N_mixed) else f'{N_mixed:.0f}'}",
          "", "## 4. Trial verdicts on existing data (common bound above; 90% paired bootstrap CI)\n",
          "| scenario | gamma | contrast | rate diff [pp] (90% CI) | rate | depth ratio (90% CI) | depth |", "|---|---|---|---|---|---|---|"]
    for _, r in tr.iterrows():
        L.append(f"| {r.scenario} | {r.gamma} | {r.contrast} | {100*r.rate_diff:.1f} ({100*r.rate_ci_lo:.1f}, {100*r.rate_ci_hi:.1f}) | {r.rate_verdict} | "
                 f"{r.ratio:.2f} ({r.ratio_ci_lo:.2f}, {r.ratio_ci_hi:.2f}) | {r.depth_verdict} |")
    (OUT / "power.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
