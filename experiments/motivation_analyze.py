"""Motivation experiment: tables and the motivation figure from results/motivation/runs.csv.

Descriptive only: Wilson 95 % intervals, no hypothesis tests. Writes results/motivation/tables.md and
results/motivation/motivation_age_vs_collision.png.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from motivation_lib import LEVELS, PLATFORMS, SCENS  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results" / "motivation"
INTRUDE = 1e-3  # m: intrusion = penetration > 1 mm (below that is numerical / sub-sampling noise)
E3_MEAN_MS = {"amr": 26.6, "drone": 11.6}  # E3 single-host mean age (T_c=50 N=10: 26.6; T_c=20 N=10: 11.6)
_ = None  # E3 single-host mean age at the platform's T_c (N=10)
E3_P99_MS = {"amr": 50.9, "drone": 21.5}


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def agg(g, margin):
    n = len(g)
    kc, ki = int((g.pen_max > margin + 1e-9).sum()), int((g.pen_max > INTRUDE).sum())
    pen = g.pen_max[g.pen_max > INTRUDE] * 1000
    lo, hi = wilson(kc, n)
    return dict(n=n, coll=kc / n, coll_lo=lo, coll_hi=hi, intr=ki / n, pen_med_mm=pen.median() if len(pen) else 0.0,
                pen_p90_mm=pen.quantile(.9) if len(pen) else 0.0, pen_max_mm=g.pen_max.max() * 1000,
                dmin_mm=g.min_dist.min() * 1000, age_mean_ms=g.age_mean.mean() * 1000, age_p99_ms=g.age_p99.mean() * 1000)


def table(df, by, margin_of):
    rows = []
    for k, g in df.groupby(by, sort=False):
        k = k if isinstance(k, tuple) else (k,)
        rows.append({**dict(zip(by, k)), **agg(g, margin_of(k))})
    return pd.DataFrame(rows)


def md(t, cols, fmt):
    h = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    return h + "".join("| " + " | ".join(fmt.get(c, str)(r[c]) for c in cols) + " |\n" for _, r in t.iterrows())


def main():
    df = pd.read_csv(OUT / "runs.csv")
    marg = lambda p: PLATFORMS[p]["margin"]
    base = df[(df.gamma_mult == 1) & (df.v_mult == 1)]
    pct = lambda x: f"{100 * x:.1f}"
    f1 = lambda x: f"{x:.1f}"
    fmt = dict(coll=pct, coll_lo=pct, coll_hi=pct, intr=pct, pen_med_mm=f1, pen_p90_mm=f1, pen_max_mm=f1,
               dmin_mm=f1, age_mean_ms=f1, age_p99_ms=f1)
    s = []
    # --- main table
    main_ = base[base.level.isin(LEVELS)]
    t = table(main_, ["platform", "scenario", "level"], lambda k: marg(k[0]))
    t["scenario"] = pd.Categorical(t.scenario, SCENS); t["level"] = pd.Categorical(t.level, LEVELS)
    t = t.sort_values(["platform", "scenario", "level"])
    t.to_csv(OUT / "main_table.csv", index=False)
    for p in PLATFORMS:
        s.append(f"\n### Main grid, {p} (d_safe {PLATFORMS[p]['d_safe']} m, collision = pen_max > margin {PLATFORMS[p]['margin']*1000:.0f} mm)\n")
        s.append(md(t[t.platform == p], ["scenario", "level", "n", "coll", "coll_lo", "coll_hi", "intr", "pen_med_mm", "pen_p90_mm",
                                          "pen_max_mm", "dmin_mm", "age_mean_ms", "age_p99_ms"], fmt))
    # --- margin sensitivity (main grid): collision rate if the margin were different
    s.append("\n### Collision rate (%) of the main grid if the margin were different (d_safe = 2 r_body + margin, r_body fixed)\n")
    rows = []
    for p in PLATFORMS:
        for sc in SCENS:
            for lv in LEVELS:
                g = main_[(main_.platform == p) & (main_.scenario == sc) & (main_.level == lv)]
                rows.append([p, sc, lv] + [pct((g.pen_max > m).mean()) for m in (0.0, 0.05, 0.1, 0.2, 0.3, 0.5)])
    s.append("| platform | scenario | level | pen>0 | pen>50 mm | >100 mm | >200 mm | >300 mm | >500 mm |\n|---|---|---|---|---|---|---|---|---|\n")
    s.append("".join("| " + " | ".join(r) + " |\n" for r in rows))
    # --- threshold sweeps
    tau = base[base.level.str.startswith("tau")].copy()
    tau["tau"] = tau.level.str[3:].astype(int)
    tt = table(tau, ["platform", "scenario", "tau"], lambda k: marg(k[0])).sort_values(["platform", "scenario", "tau"])
    tt.to_csv(OUT / "tau_table.csv", index=False)
    s.append("\n### Constant-delay sweep (random phases): collision rate vs measured mean age\n")
    for p in PLATFORMS:
        s.append(f"\n#### {p}\n")
        s.append(md(tt[tt.platform == p], ["scenario", "tau", "n", "age_mean_ms", "age_p99_ms", "coll", "coll_lo", "coll_hi", "intr", "pen_med_mm", "pen_max_mm"],
                    {**fmt, "tau": str}))
    s.append("\n### Transition bracket from the constant-delay sweep (mean age in ms; 100 seeds per point)\n")
    s.append("| platform | scenario | highest mean age with collision <= 5 % | lowest mean age with collision >= 50 % | lowest mean age with any collision |\n|---|---|---|---|---|\n")
    for (p_, sc_), g in tt.groupby(["platform", "scenario"], sort=False):
        g = g.sort_values("age_mean_ms")
        lo_ok = g[g.coll <= .05].age_mean_ms.max()
        hi = g[g.coll >= .5].age_mean_ms.min()
        any_ = g[g.coll > 0].age_mean_ms.min()
        s.append(f"| {p_} | {sc_} | {lo_ok:.0f} | {'none' if np.isnan(hi) else f'{hi:.0f}'} | {'none' if np.isnan(any_) else f'{any_:.0f}'} |\n")
    # --- speed and gamma sweeps (AMR crossing)
    sp = df[(df.platform == "amr") & (df.scenario == "crossing") & (df.gamma_mult == 1)].copy()
    sp["level"] = sp.level.astype(str)
    st = table(sp, ["v_mult", "level"], lambda k: marg("amr")).sort_values(["v_mult", "level"])
    st["v"] = st.v_mult * PLATFORMS["amr"]["v_max"]
    s.append("\n### AMR crossing, speed sweep (v_max = v_mult x 1.5 m/s)\n")
    s.append(md(st, ["v", "level", "n", "age_mean_ms", "coll", "coll_lo", "coll_hi", "intr", "pen_max_mm"], {**fmt, "v": lambda x: f"{x:.2f}"}))
    st.to_csv(OUT / "speed_table.csv", index=False)
    gm = df[(df.platform == "amr") & (df.scenario == "crossing") & (df.v_mult == 1) & df.level.isin(LEVELS)]
    gt = table(gm, ["gamma_mult", "level"], lambda k: marg("amr")).sort_values(["gamma_mult", "level"])
    s.append("\n### AMR crossing, gamma sweep (gamma_mult x 2.88 1/s)\n")
    s.append(md(gt, ["gamma_mult", "level", "n", "coll", "coll_lo", "coll_hi", "intr", "pen_max_mm"], fmt))
    (OUT / "tables.md").write_text("".join(s))
    figure(tt, t)
    print("".join(s)[:200], "... wrote tables.md")


def figure(tt, mt):
    col = {"crossing": "#c0392b", "swap": "#8e44ad", "corridors": "#d35400", "rendezvous": "#2c7fb8", "single_through": "#7f8c8d"}
    fig, axs = plt.subplots(2, 2, figsize=(11, 7.5), sharex="col")
    for c, p in enumerate(PLATFORMS):
        for r, (y, lab) in enumerate((("coll", "physical collision rate"), ("intr", "safety-distance intrusion rate"))):
            ax = axs[r, c]
            for sc in SCENS:
                g = tt[(tt.platform == p) & (tt.scenario == sc)].sort_values("age_mean_ms")
                ax.plot(g.age_mean_ms, 100 * g[y], marker="o", ms=3.5, color=col[sc], label=sc, ls="--" if sc == "single_through" else "-")
                if y == "coll":
                    ax.fill_between(g.age_mean_ms, 100 * g.coll_lo, 100 * g.coll_hi, color=col[sc], alpha=.12, lw=0)
            ax.axvline(E3_MEAN_MS[p], color="green", lw=2, alpha=.8, label="E3 measured (single host)")
            m = mt[(mt.platform == p) & (mt.scenario == "crossing")].set_index("level")
            for lv, mk in (("ros2", "D"), ("wifi", "s"), ("roam", "*")):  # the four realistic levels, crossing
                ax.plot(m.loc[lv, "age_mean_ms"], 100 * m.loc[lv, y], mk, color="navy", ms=11 if mk == "*" else 7, mfc="none" if mk != "*" else "navy",
                        zorder=5, label=f"realistic level '{lv}' (crossing)" if c == 0 and r == 0 else None)
            ax.set_ylabel(f"{lab} [%]")
            ax.grid(alpha=.3)
            if r == 0:
                pl = PLATFORMS[p]
                ax.set_title(f"{p}: v={pl['v_max']} m/s, d_safe={pl['d_safe']} m, T_c={pl['t_c_ms']} ms, margin={pl['margin']*1000:.0f} mm", fontsize=9)
            if r == 1:
                ax.set_xlabel("mean information age used by the controller [ms]", fontsize=9)
            ax.set_xscale("symlog", linthresh=10)
    axs[0, 0].legend(fontsize=7, loc="upper left")
    fig.suptitle("Stale neighbour data: when does it become a physical collision?\nlines: constant extra delay + random phases (N=10, 100 seeds/point, band = Wilson 95 %); markers: realistic age levels, 200 seeds", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "motivation_age_vs_collision.png", dpi=140)


if __name__ == "__main__":
    main()
