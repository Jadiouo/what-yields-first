"""Regenerate the figures of the paper.

Usage:  .venv/bin/python experiments/paper_figures.py          # fig1..fig4, fig1_v05, fig2_v05
        .venv/bin/python experiments/paper_figures.py --fig5   # only the dose-response figure fig5_v06
Output: figures/<name> (.pdf and .png at 300 dpi; the folder is created if missing). Nothing is simulated;
        the figures only read finished per-run tables, fig1 and fig1_v05 are drawings (no data).

Which output is which figure of the submitted paper:
  Fig. 1 = fig1_v05            Fig. 2 = fig2_v05            Fig. 4 = fig3            Fig. 5 = fig5_v06 (needs --fig5)
  Fig. 3 = experiments/e10_figure.py, which needs the per-tick traces of the mechanism check (not included); the
           finished figure is docs/supplement/e10/fig_e10_mechanism.* (see also docs/supplement/figures/).
  fig1, fig2 and fig4 below are earlier versions or supplementary figures and are not figures of the paper
  (fig4 is the progress of drones, docs/supplement/figures/fig4.*).
The sections below describe the data of each function; the numbering there is that of the function names.

Where every number on a figure comes from
-----------------------------------------
Fig. 1  No data. Geometry is schematic and not to scale.
Fig. 2  Simulation:  results/e6/main_runs.csv   (1000 runs per cell and method)
          columns used: cell, arm, min_dist, collided
          "too close" = min_dist / d_safe < 0.83, d_safe = 1.3 m (amr-*) or 0.30 m (drone-*);
          body contact = column `collided` (for the warehouse robot it nearly equals the 83 % test: 0.83 x 1.3 m =
          1.079 m against 1.08 m, at most 0.2 points apart in these 1000-run cells).
          Drawing: body contact (drone only) is a larger open ring drawn UNDER the filled dot, so that a dot is
          never hidden by its ring when the two values are almost equal.
          arms: M0 baseline filter, M5 age-aware margin, M5A margin-first relaxation, M5C stop.
        ROS 2 (30 runs per method):
          warehouse gathering  -> results/e7/l2_runs.csv        (arm, collided)
          warehouse crossing / place swap, drone gathering
                               -> results/e8/l2_runs.csv, part == "S"
                                  (cell, arm, below_083, collided)
          No ROS 2 data exist for opposing lanes or for drone passing, so no ROS 2 mark is drawn there.
Fig. 3  ROS 2, one robot disconnected once: results/e8/l2_runs.csv, part == "D", cell amr-rendezvous
          columns used: arm (M0, M5, M5cap09, M5cap12, M5A), D (outage length, s), collided
          30 runs per point; y = number of runs with contact, with Wilson 95 % interval x 30.
Fig. 4  Left (simulation): results/e9/l0_runs.csv, platform == "drone", arm_kind == "base"
          columns used: scenario (rendezvous / lattice), n, arm, P, body_contact ; completed = P >= 0.5
          (definition: PROGRESS_DONE in experiments/e9_analyze.py), 100 runs per point. P is counted up to the first body
          contact, so a run with contact loses progress; the open ring is the share completed among the runs
          WITHOUT body contact (same data as Table E3b; no interval drawn, the number of such runs is in the table).
        Right (ROS 2 and simulation): results/e8/l2_runs.csv and results/e8/l0_runs.csv,
          part == "S", cell drone-rendezvous, columns arm, P ; "more spread out" = P < 0; 30 runs.
          (In the e8 files "l2" = ROS 2, "l0" = simulation.)
All proportions carry 95 % Wilson intervals (function wilson()).

Method names follow the paper (no internal codes on the figures):
  M0 -> baseline filter, M5 -> age-aware margin, M5A -> margin-first relaxation, M5C -> stop.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "figures"

# ---------------------------------------------------------------- style
plt.rcParams.update({
    "font.size": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.titlesize": 8, "font.family": "DejaVu Sans",
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.grid": True, "grid.color": "#e3e3e3", "grid.linewidth": 0.5, "axes.axisbelow": True,
    "savefig.dpi": 300, "figure.dpi": 150,
})
INK = "#222222"
MUTED = "#6a6a6a"

# Okabe-Ito colours (colour-blind safe); the same four hues and shapes in every figure.
METHODS = ["M0", "M5", "M5A", "M5C"]
NAME = {"M0": "baseline filter", "M5": "age-aware margin",
        "M5A": "margin-first relaxation", "M5C": "stop"}
COL = {"M0": "#555555", "M5": "#D55E00", "M5A": "#0072B2", "M5C": "#009E73"}
MRK = {"M0": "s", "M5": "o", "M5A": "^", "M5C": "D"}
DSAFE = {"amr": 1.3, "drone": 0.30}
THRESH = 0.83


def wilson(k, n, z=1.96):
    """95 % Wilson score interval for k successes out of n."""
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("wrote", OUT / f"{name}.pdf", "and .png")


def point(ax, x, k, n, method, *, filled=True, edge=None, size=4.6, lw=0.8, zorder=3, ci_color=None):
    """One proportion with its Wilson interval. `filled=False` draws a hollow marker."""
    lo, hi = wilson(k, n)
    p = k / n
    c = COL[method]
    ax.plot([x, x], [lo, hi], color=ci_color or (edge or c), lw=lw, zorder=zorder - 1, solid_capstyle="butt")
    ax.plot([x], [p], marker=MRK[method], ms=size, mfc=c if filled else "white",
            mec=edge or c, mew=1.0 if edge else 0.9, ls="none", zorder=zorder)
    return p


# ================================================================= Fig. 1
def fig1():
    W, H = 7.16, 3.55
    fig = plt.figure(figsize=(W, H))
    axa = fig.add_axes([0.0, 0.0, 0.47, 0.93])
    rows = [(0.655, 0.0), (0.335, 0.0), (0.015, 0.0)]       # bottom edge of the three small scenes
    axb = [fig.add_axes([0.505, y, 0.205, 0.31]) for y, _ in rows]

    DS = 1.0                    # safety distance (drawing unit)
    S = np.array([-1.35, 0.0])  # stale neighbour (last reported position)
    R = np.array([0.0, 0.0])    # the robot
    F = np.array([1.35, 0.0])   # fresh neighbour
    RS = 2.35                   # swollen radius around the stale neighbour (safety + added part)
    ARM_COL = COL["M5"]

    def scene(ax, xlim, labels=False):
        ax.set_aspect("equal")
        ax.set_xlim(*xlim)
        ax.set_ylim(-2.6, 2.6)
        ax.axis("off")
        ax.add_patch(Circle(S, RS, fc=ARM_COL, alpha=0.08, ec="none"))
        ax.add_patch(Circle(S, RS, fc="none", ec=ARM_COL, lw=1.0, ls=(0, (4, 2.5))))
        ax.add_patch(Circle(S, DS, fc="none", ec=MUTED, lw=0.8))
        ax.add_patch(Circle(F, DS, fc="none", ec=MUTED, lw=0.8))
        ax.plot(*S, marker="o", ms=6, mfc="white", mec=INK, mew=1.1, zorder=5)
        ax.plot(*F, marker="o", ms=6, mfc=INK, mec=INK, zorder=5)
        ax.plot(*R, marker="o", ms=6, mfc="#bdbdbd", mec=INK, mew=1.1, zorder=6)
        if labels:
            ax.text(S[0], 0.3, "stale\nneighbour", ha="center", va="bottom", fontsize=7, color=INK)
            ax.text(R[0] - 0.05, -0.42, "robot", ha="center", va="top", fontsize=7, color=INK)
            ax.text(F[0] + 0.2, -1.2, "fresh\nneighbour", ha="center", va="top", fontsize=7, color=INK)

    def arrow(ax, tip, color, lw=2.0):
        ax.add_patch(FancyArrowPatch((0, 0.0), (tip, 0.0), arrowstyle="-|>", mutation_scale=8,
                                     lw=lw, color=color, zorder=7, shrinkA=3, shrinkB=0))

    # ---- panel a
    ax = axa
    scene(ax, (-4.9, 3.3), labels=True)
    arrow(ax, 1.05, ARM_COL)
    ax.annotate("equal-relaxation command:\naway from the swollen circle,\ninto the fresh neighbour",
                xy=(0.55, 0.12), xytext=(0.55, 1.55), fontsize=7, color=ARM_COL, ha="left", va="bottom",
                arrowprops=dict(arrowstyle="-", color=ARM_COL, lw=0.6))
    ax.annotate("safety distance", xy=(S[0] + DS * np.cos(np.radians(125)), DS * np.sin(np.radians(125))),
                xytext=(-4.85, 2.3), fontsize=7, color=MUTED, ha="left", va="center",
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
    ax.annotate("distance reserved\nfor old data", xy=(S[0] + RS * np.cos(np.radians(235)), RS * np.sin(np.radians(235))),
                xytext=(-4.85, -2.15), fontsize=7, color=ARM_COL, ha="left", va="center",
                arrowprops=dict(arrowstyle="-", color=ARM_COL, lw=0.6))
    fig.text(0.005, 0.975, "(a)", fontsize=9, fontweight="bold", ha="left", va="top")

    # ---- panel b: the same configuration, three fallbacks, scene left and description right
    titles = ["Equal relaxation", "Margin-first relaxation", "Stop"]
    notes = ["all constraints give way together;\nthe robot is pushed into the\nfresh neighbour",
             "the added part gives way first, the\nsafety distance to both is kept;\nthe robot moves only as far as is safe",
             "zero velocity; no constraint is\ntraded for another"]
    cols = [COL["M5"], COL["M5A"], COL["M5C"]]
    for i, ax in enumerate(axb):
        scene(ax, (-3.9, 2.4))
        if i == 0:
            arrow(ax, 1.05, cols[i])
        elif i == 1:
            arrow(ax, 0.33, cols[i], lw=2.4)
        else:
            ax.plot([0], [0], marker="o", ms=10, mfc="none", mec=cols[i], mew=1.6, zorder=7)
            ax.plot([0], [0], marker="s", ms=3.2, mfc=cols[i], mec=cols[i], zorder=8)
        ymid = rows[i][0] + 0.155
        fig.text(0.725, ymid + 0.075, titles[i], fontsize=7.5, fontweight="bold", color=cols[i],
                 ha="left", va="bottom")
        fig.text(0.725, ymid + 0.055, notes[i], fontsize=7, color=INK, ha="left", va="top", linespacing=1.2)
    fig.text(0.505, 0.975, "(b)  The same situation, three fallbacks (no command satisfies every constraint)",
             fontsize=7.5, fontweight="bold", ha="left", va="top")
    save(fig, "fig1")


# ================================================================= Fig. 2
def fig2():
    sim = pd.read_csv(RES / "e6/main_runs.csv",
                      usecols=["cell", "arm", "min_dist", "collided"])
    sim = sim[sim.arm.isin(METHODS)].copy()
    sim["plat"] = sim.cell.str.split("-").str[0]
    sim["scen"] = sim.cell.str.split("-", n=1).str[1]
    sim["close"] = sim.min_dist / sim.plat.map(DSAFE) < THRESH

    ros7 = pd.read_csv(RES / "e7/l2_runs.csv", usecols=["arm", "collided"])
    ros8 = pd.read_csv(RES / "e8/l2_runs.csv", usecols=["part", "cell", "arm", "below_083", "collided"])
    ros8 = ros8[ros8.part == "S"]
    ros = {}   # (platform, scenario, arm) -> (k_below83, k_contact, n)
    for arm, g in ros7.groupby("arm"):
        # warehouse robot: contact and the 83 % test coincide, so one count serves for both
        ros[("amr", "rendezvous", arm)] = (int(g.collided.sum()), int(g.collided.sum()), len(g))
    for (cell, arm), g in ros8.groupby(["cell", "arm"]):
        plat, scen = cell.split("-", 1)
        ros[(plat, scen, arm)] = (int(g.below_083.sum()), int(g.collided.sum()), len(g))

    scens = [("crossing", "crossing"), ("swap", "place swap"), ("corridors", "opposing lanes"),
             ("rendezvous", "gathering")]
    xs = {"crossing": 0.0, "swap": 1.0, "corridors": 2.0, "rendezvous": 3.45}
    off = {"M0": -0.30, "M5": -0.10, "M5A": 0.10, "M5C": 0.30}
    ROSDX = 0.065
    SIMDX = 0.045

    fig, axes = plt.subplots(2, 1, figsize=(7.16, 4.7), sharex=True)
    for ax, plat, title in zip(axes, ["amr", "drone"], ["Warehouse-size robots", "Drone-size robots"]):
        ax.set_title(title, loc="left", fontsize=8, fontweight="bold", color=INK, pad=3)
        ax.axvspan(2.75, 4.15, color="#f1f1f1", zorder=0, lw=0)
        for scen, _ in scens:
            for m in METHODS:
                g = sim[(sim.plat == plat) & (sim.scen == scen) & (sim.arm == m)]
                n = len(g)
                x = xs[scen] + off[m]
                xs_sim = x - SIMDX
                if plat == "drone":      # body contact, second threshold: open ring under the filled dot
                    point(ax, xs_sim, int(g.collided.sum()), n, m, filled=False, size=7.0, lw=0.0, zorder=2.2, ci_color="none")
                point(ax, xs_sim, int(g.close.sum()), n, m, size=4.2, lw=0.9, zorder=3.5)
                if (plat, scen, m) in ros:
                    k83, kc, nr = ros[(plat, scen, m)]
                    if plat == "drone":
                        point(ax, x + ROSDX, kc, nr, m, filled=False, edge="black", size=7.0, lw=0.0,
                              zorder=4.2, ci_color="none")
                    point(ax, x + ROSDX, k83, nr, m, edge="black", size=4.2, lw=0.7, zorder=5.5,
                          ci_color="#000000")
        ax.set_ylim(-0.03, 1.05)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_yticklabels(["0", "25", "50", "75", "100%"])
        ax.set_ylabel("Runs too close\n(below 83% of safety distance)" if plat == "amr" else
                      "Runs too close\n(below 83% of safety distance)")
        ax.grid(axis="x", visible=False)
    # headline numbers, read off the same data (simulation, gathering)
    g = lambda plat, m, col: sim[(sim.plat == plat) & (sim.scen == "rendezvous") & (sim.arm == m)][col].mean()
    axes[0].annotate(f"{g('amr','M0','close')*100:.0f}%", (xs["rendezvous"] + off["M0"], g('amr', 'M0', 'close')),
                     xytext=(-2, 9), textcoords="offset points", ha="center", fontsize=7, color=COL["M0"])
    axes[0].annotate(f"{g('amr','M5','close')*100:.0f}%", (xs["rendezvous"] + off["M5"], g('amr', 'M5', 'close')),
                     xytext=(0, 7), textcoords="offset points", ha="center", fontsize=7, color=COL["M5"],
                     fontweight="bold")
    axes[1].annotate(f"{g('drone','M0','close')*100:.0f}%", (xs["rendezvous"] + off["M0"], g('drone', 'M0', 'close')),
                     xytext=(-6, 4), textcoords="offset points", ha="right", va="center", fontsize=7, color=COL["M0"])
    axes[1].annotate(f"{g('drone','M5','close')*100:.0f}%", (xs["rendezvous"] + off["M5"], g('drone', 'M5', 'close')),
                     xytext=(-7, 3), textcoords="offset points", ha="right", va="center", fontsize=7,
                     color=COL["M5"], fontweight="bold")
    axes[1].set_xticks([xs[s] for s, _ in scens])
    axes[1].set_xticklabels([l for _, l in scens])
    axes[1].set_xlim(-0.55, 4.0)
    for ax in axes:
        ax.tick_params(axis="x", length=0)
    # group headers
    axes[0].text(1.0, 1.12, "passing", ha="center", va="bottom", fontsize=7.5, color=MUTED,
                 transform=axes[0].get_xaxis_transform())
    axes[0].text(xs["rendezvous"], 1.12, "all robots head for one point", ha="center", va="bottom", fontsize=7.5,
                 color=MUTED, transform=axes[0].get_xaxis_transform())
    axes[0].plot([-0.4, 2.4], [1.1, 1.1], color=MUTED, lw=0.6, clip_on=False,
                 transform=axes[0].get_xaxis_transform())
    axes[0].plot([2.9, 4.0], [1.1, 1.1], color=MUTED, lw=0.6, clip_on=False,
                 transform=axes[0].get_xaxis_transform())
    # legends: methods (colour+shape), then marks
    h_m = [Line2D([], [], marker=MRK[m], ls="none", ms=5, mfc=COL[m], mec=COL[m], label=NAME[m]) for m in METHODS]
    h_k = [Line2D([], [], marker="o", ls="none", ms=5, mfc="#888888", mec="#888888", label="below 83% (simulation, 1000 runs)"),
           Line2D([], [], marker="o", ls="none", ms=7, mfc="white", mec="#888888", mew=0.9,
                  label="body contact, ring (drone only; nearly the same as 83% for warehouse)"),
           Line2D([], [], marker="o", ls="none", ms=5, mfc="#bbbbbb", mec="black", mew=0.8,
                  label="ROS 2 (30 runs), black outline")]
    leg1 = fig.legend(handles=h_m, loc="lower left", bbox_to_anchor=(0.06, 0.05), ncol=4, frameon=False,
                      handletextpad=0.2, columnspacing=1.3, borderaxespad=0)
    fig.legend(handles=h_k, loc="lower left", bbox_to_anchor=(0.06, 0.0), ncol=3, frameon=False,
               handletextpad=0.2, columnspacing=1.3, borderaxespad=0)
    fig.add_artist(leg1)
    fig.subplots_adjust(hspace=0.22, top=0.90, bottom=0.15)
    save(fig, "fig2")


# ================================================================= Fig. 3
def fig3():
    e = pd.read_csv(RES / "e8/l2_runs.csv", usecols=["part", "cell", "arm", "D", "collided"])
    e = e[(e.part == "D") & (e.cell == "amr-rendezvous")]
    Ds = [0.5, 0.6, 0.8]
    series = [  # (arm in file, label, colour, marker, linestyle, filled, x jitter)
        ("M0", "baseline filter", COL["M0"], "s", "-", True, -0.008),
        ("M5", "age-aware margin (no cap)", COL["M5"], "o", "-", True, 0.0),
        ("M5cap12", "age-aware margin, added part capped at 1.2 m", "#7B3294", "P", "--", True, 0.0),
        ("M5cap09", "age-aware margin, added part capped at 0.9 m", "#CC79A7", "v", ":", True, 0.008),
        ("M5A", "margin-first relaxation", COL["M5A"], "^", "-", True, 0.0),
    ]
    fig, ax = plt.subplots(figsize=(7.16, 2.5))
    for arm, label, c, mk, ls, filled, jit in series:
        ks, los, his = [], [], []
        for D in Ds:
            g = e[(e.arm == arm) & (np.isclose(e.D, D))]
            k, n = int(g.collided.sum()), len(g)
            lo, hi = wilson(k, n)
            ks.append(k); los.append(lo * n); his.append(hi * n)
        x = np.array(Ds) + jit
        ks = np.array(ks)
        ax.vlines(x, los, his, color=c, lw=0.8, zorder=2)
        ax.plot(x, ks, color=c, ls=ls, lw=1.1, marker=mk, ms=4.6, mfc=c, mec="white", mew=0.5, zorder=3,
                label=label)
    ax.set_xticks(Ds)
    ax.set_xlabel("Length of the single disconnection (s)")
    ax.set_ylabel("Runs with robot contact (of 30)")
    ax.set_ylim(-1.5, 31)
    ax.set_yticks([0, 10, 20, 30])
    h, l = ax.get_legend_handles_labels()
    ax.legend(h, l, loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, handlelength=2.4,
              labelspacing=0.5, borderaxespad=0)
    ax.set_xlim(0.45, 0.85)
    save(fig, "fig3")


# ================================================================= Fig. 4
def fig4():
    e9 = pd.read_csv(RES / "e9/l0_runs.csv", usecols=["platform", "scenario", "n", "arm", "arm_kind", "P", "body_contact"])
    e9 = e9[(e9.platform == "drone") & (e9.arm_kind == "base")].copy()
    e9["done"] = e9.P >= 0.5
    e9["body_contact"] = e9.body_contact.astype(bool)
    groups = [("rendezvous", 5, "5 drones"), ("rendezvous", 10, "10 drones"),
              ("rendezvous", 20, "20 drones"), ("lattice", 10, "10 drones,\ntight formation")]
    off = {"M0": -0.30, "M5": -0.10, "M5A": 0.10, "M5C": 0.30}

    fig, (axl, axr) = plt.subplots(1, 2, figsize=(7.16, 2.75), gridspec_kw={"width_ratios": [1.0, 1.0]})
    for i, (sc, n, _) in enumerate(groups):
        for m in METHODS:
            g = e9[(e9.scenario == sc) & (e9.n == n) & (e9.arm == m)]
            nc = g[~g.body_contact]          # runs without body contact: progress is not cut short by a collision
            x = i + off[m]
            axl.plot([x], [nc.done.mean()], marker=MRK[m], ms=8.0, mfc="white", mec=COL[m], mew=0.9, ls="none",
                     zorder=2.2)
            point(axl, x, int(g.done.sum()), len(g), m, size=4.2, zorder=3.5)
    axl.set_xticks(range(len(groups)))
    axl.set_xticklabels([g[2] for g in groups])
    axl.set_xlim(-0.55, 3.55)
    axl.set_ylim(-0.03, 1.05)
    axl.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    axl.set_yticklabels(["0", "25", "50", "75", "100%"])
    axl.set_ylabel("Runs completing at least half\nof the gathering")
    axl.set_title("Simulation (100 runs per point)", loc="left", fontsize=8, fontweight="bold", color=INK, pad=3)
    axl.grid(axis="x", visible=False)
    axl.tick_params(axis="x", length=0)

    s_ros = pd.read_csv(RES / "e8/l2_runs.csv", usecols=["part", "cell", "arm", "P"])
    s_sim = pd.read_csv(RES / "e8/l0_runs.csv", usecols=["part", "cell", "arm", "P"])
    for df in (s_ros, s_sim):
        df.drop(df[(df.part != "S") | (df.cell != "drone-rendezvous")].index, inplace=True)
    for j, m in enumerate(METHODS):
        g = s_ros[s_ros.arm == m]
        point(axr, j + 0.09, int((g.P < 0).sum()), len(g), m)
        g = s_sim[s_sim.arm == m]
        point(axr, j - 0.09, int((g.P < 0).sum()), len(g), m, filled=False, size=4.2)
    axr.set_xticks(range(4))
    axr.set_xticklabels(["baseline\nfilter", "age-aware\nmargin", "margin-first\nrelaxation", "stop"])
    axr.set_xlim(-0.55, 3.55)
    axr.set_ylim(-0.03, 1.2)
    axr.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    axr.set_yticklabels(["0", "25", "50", "75", "100%"])
    axr.set_ylabel("Runs ending more spread out\nthan they began")
    axr.set_title("Ten drones, 30 runs per point", loc="left", fontsize=8, fontweight="bold", color=INK, pad=3)
    axr.grid(axis="x", visible=False)
    axr.tick_params(axis="x", length=0)
    h_m = [Line2D([], [], marker=MRK[m], ls="none", ms=5, mfc=COL[m], mec=COL[m], label=NAME[m]) for m in METHODS]
    h_s = [Line2D([], [], marker="o", ls="none", ms=5, mfc="#888888", mec="#888888", label="ROS 2 (filled)"),
           Line2D([], [], marker="o", ls="none", ms=4.2, mfc="white", mec="#888888", mew=0.9,
                  label="simulation (hollow)")]
    fig.legend(handles=h_m, loc="lower left", bbox_to_anchor=(0.07, 0.0), ncol=4, frameon=False,
               handletextpad=0.2, columnspacing=1.3, borderaxespad=0)
    axr.legend(handles=h_s, loc="upper right", bbox_to_anchor=(1.0, 1.0), frameon=False, handletextpad=0.2,
               borderaxespad=0.1)
    h_r = [Line2D([], [], marker="o", ls="none", ms=5, mfc="#888888", mec="#888888", label="all runs (with Wilson interval)"),
           Line2D([], [], marker="o", ls="none", ms=8, mfc="white", mec="#888888", mew=0.9,
                  label="only runs without body contact (ring)")]
    fig.legend(handles=h_r, loc="lower left", bbox_to_anchor=(0.07, -0.075), ncol=2, frameon=False,
               handletextpad=0.2, columnspacing=1.3, borderaxespad=0)
    fig.subplots_adjust(wspace=0.30, bottom=0.27)
    save(fig, "fig4")


# ================================================================= v0.5 Fig. 1 (schematic, no data)
def fig1_v05():
    """Two things must hold together: (1) a large demanded violation (swollen circle of the stale
    neighbour), (2) a relaxation that cannot tell the added distance from the original one.
    Three panels on the same geometry; marks: robot (filled), neighbour (open), arrow = command."""
    DS, RS = 1.0, 2.35
    S, R, F = np.array([-1.35, 0.0]), np.array([0.0, 0.0]), np.array([1.35, 0.0])
    ADD = COL["M5"]
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.75))

    def scene(ax, rs, title, verdict, vcol, arrow_tip=None, bold=False):
        ax.set_aspect("equal"); ax.set_xlim(-3.9, 2.5); ax.set_ylim(-3.5, 2.9); ax.axis("off")
        ax.add_patch(Circle(S, rs, fc=ADD, alpha=0.10, ec="none"))
        ax.add_patch(Circle(S, rs, fc="none", ec=ADD, lw=1.2, ls=(0, (4, 2.5))))
        ax.add_patch(Circle(S, DS, fc="white", ec=MUTED, lw=0.9))
        ax.add_patch(Circle(F, DS, fc="none", ec=MUTED, lw=0.9))
        ax.plot(*S, "o", ms=6, mfc="white", mec=INK, mew=1.2, zorder=5)
        ax.plot(*F, "o", ms=6, mfc="white", mec=INK, mew=1.2, zorder=5)
        ax.plot(*R, "o", ms=7, mfc=INK, mec=INK, zorder=6)
        ax.text(S[0], 1.5, "old data", ha="center", va="bottom", fontsize=8, color=INK)
        ax.text(F[0], 1.5, "new data", ha="center", va="bottom", fontsize=8, color=INK)
        ax.plot([0, 0], [-0.15, -0.55], color=INK, lw=0.6)
        ax.text(0, -0.6, "robot", ha="center", va="top", fontsize=8, color=INK, zorder=8)
        if arrow_tip:
            ax.add_patch(FancyArrowPatch((0.12, -1.6), (arrow_tip, -1.6), arrowstyle="-|>", mutation_scale=9,
                                         lw=2.2, color=vcol, zorder=7, shrinkA=0, shrinkB=0))
        ax.text(0.0, 2.85, title, ha="center", va="top", fontsize=8.5, fontweight="bold", color=INK)
        ax.text(-0.3, -3.0, verdict, ha="center", va="center", fontsize=8, color=vcol,
                fontweight="bold", linespacing=1.25)

    scene(axes[0], RS, "(a) Both together", "Pushed into the\nnew-data neighbour", ADD, arrow_tip=1.15)
    scene(axes[1], DS + 0.35, "(b) Small added distance", "No violation to spread", MUTED)
    scene(axes[2], RS, "(c) Added part yields first", "Stays put", COL["M5A"])
    # one shared key, drawn once in text so no legend is needed
    fig.text(0.5, 0.0, "grey circle: safety distance      dashed circle: distance added for old data",
             ha="center", va="bottom", fontsize=7.5, color=MUTED)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.07, wspace=0.04)
    save(fig, "fig1_v05")


# ================================================================= v0.5 Fig. 2 (results)
def fig2_v05():
    """Two panels, one threshold each, four methods; simulation (1000 runs) with 95 % Wilson bars,
    ROS 2 (30 runs) is the only extra mark: same colour, black outline. Same CSVs as fig2()."""
    sim = pd.read_csv(RES / "e6/main_runs.csv", usecols=["cell", "arm", "min_dist", "collided"])
    sim = sim[sim.arm.isin(METHODS)].copy()
    sim["plat"] = sim.cell.str.split("-").str[0]
    sim["scen"] = sim.cell.str.split("-", n=1).str[1]
    sim["close"] = sim.min_dist / sim.plat.map(DSAFE) < THRESH
    ros7 = pd.read_csv(RES / "e7/l2_runs.csv", usecols=["arm", "collided"])
    ros8 = pd.read_csv(RES / "e8/l2_runs.csv", usecols=["part", "cell", "arm", "below_083", "collided"])
    ros8 = ros8[ros8.part == "S"]
    ros = {}   # (plat, scen, arm) -> (k_below83, k_contact, n)
    for arm, g in ros7.groupby("arm"):
        ros[("amr", "rendezvous", arm)] = (int(g.collided.sum()),) * 2 + (len(g),)
    for (cell, arm), g in ros8.groupby(["cell", "arm"]):
        plat, scen = cell.split("-", 1)
        ros[(plat, scen, arm)] = (int(g.below_083.sum()), int(g.collided.sum()), len(g))

    scens = [("crossing", "crossing"), ("swap", "place swap"), ("corridors", "opposing\nlanes"),
             ("rendezvous", "gathering")]
    xs = {"crossing": 0.0, "swap": 1.0, "corridors": 2.0, "rendezvous": 3.2}
    off = {"M0": -0.30, "M5": -0.10, "M5A": 0.10, "M5C": 0.30}
    # (platform, column, ROS tuple index, title)
    panels = [("amr", "collided", 1, "Warehouse robots: share of runs with body contact"),
              ("drone", "close", 0, "Drones: share of runs closer than 83% of the safety distance")]
    fig, axes = plt.subplots(2, 1, figsize=(7.16, 5.0), sharex=True)
    for ax, (plat, col, ri, title) in zip(axes, panels):
        ax.set_title(title, loc="left", fontsize=8.5, fontweight="bold", color=INK, pad=4)
        ax.axvspan(2.7, 3.75, color="#f1f1f1", zorder=0, lw=0)
        for scen, _ in scens:
            for m in METHODS:
                g = sim[(sim.plat == plat) & (sim.scen == scen) & (sim.arm == m)]
                x = xs[scen] + off[m]
                point(ax, x - 0.035, int(g[col].sum()), len(g), m, size=5.0, lw=1.0)
                if (plat, scen, m) in ros:
                    t = ros[(plat, scen, m)]
                    point(ax, x + 0.045, t[ri], t[2], m, edge="black", size=5.0, lw=0.7, zorder=5, ci_color="black")
        ax.set_ylim(-0.04, 1.05)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_yticklabels(["0", "25", "50", "75", "100%"])
        ax.grid(axis="x", visible=False)
    g = lambda plat, m, c: sim[(sim.plat == plat) & (sim.scen == "rendezvous") & (sim.arm == m)][c].mean()
    for ax, plat, col in zip(axes, ["amr", "drone"], ["collided", "close"]):
        for m, dy in (("M0", 8), ("M5", 8)):
            v = g(plat, m, col)
            ax.annotate(f"{v*100:.0f}%", (xs["rendezvous"] + off[m], v), xytext=(-3 if m == "M0" else -1, dy),
                        textcoords="offset points", ha="center", fontsize=8, color=COL[m],
                        fontweight="bold" if m == "M5" else "normal")
    axes[1].set_xticks([xs[s] for s, _ in scens]); axes[1].set_xticklabels([l for _, l in scens])
    axes[1].set_xlim(-0.55, 3.75)
    for ax in axes:
        ax.tick_params(axis="x", length=0)
    axes[0].text(1.0, 1.17, "robots pass each other", ha="center", fontsize=8, color=MUTED,
                 transform=axes[0].get_xaxis_transform())
    axes[0].text(xs["rendezvous"], 1.17, "robots gather", ha="center", fontsize=8, color=MUTED,
                 transform=axes[0].get_xaxis_transform())
    dc = g("drone", "M5", "collided")
    axes[1].text(3.72, 0.55, f"Drone body contact\nwith age-aware margin,\ngathering: {dc*100:.0f}%",
                 ha="right", va="center", fontsize=7.5, color=MUTED)
    axes[0].text(-0.5, -0.04, "", fontsize=1)
    h_m = [Line2D([], [], marker=MRK[m], ls="none", ms=6, mfc=COL[m], mec=COL[m], label=NAME[m]) for m in METHODS]
    h_m.append(Line2D([], [], marker="o", ls="none", ms=6, mfc="#bbbbbb", mec="black", mew=0.9,
                      label="ROS 2, 30 runs (outline)"))
    fig.legend(handles=h_m, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False,
               handletextpad=0.2, columnspacing=1.4, borderaxespad=0)
    fig.text(0.015, 0.5, "Share of runs (simulation: 1000 runs per point; bars: 95% intervals)",
             rotation=90, va="center", ha="center", fontsize=7.5)
    fig.subplots_adjust(hspace=0.32, top=0.90, bottom=0.17, left=0.09, right=0.99)
    save(fig, "fig2_v05")


# ================================================================= v0.6 Fig. 5 (dose-response)
def fig5_v06():
    """Failure rate against the relative weight of the age-made extra distance (E11 + E11b).
    Filled dots: split form (E11b, weight 1) then w = 0.3, 0.1, 0.03, 0.01 (E11); hollow dot at weight 1: the
    original QP form (E11 M5), thin dashed link = effect of the form; short dashed bar at the far right:
    margin-first (E11 M5A). Rate = mean of the event per cell and arm, 100 seeds (same seeds in E11 and E11b).
    Event: warehouse cells min_dist < 1.08 (body contact); drone cells column below_083 (< 0.83 d_safe).
    95 % Wilson bars are drawn on the filled dots only (hollow dot and margin-first bar carry none: the
    bars of five overlapping drone lines near 100 % would hide the lines; counts are in the notes file)."""
    e11 = pd.read_csv(RES / "e11/runs.csv", usecols=["cell", "arm", "min_dist", "below_083"])
    e11b = pd.read_csv(RES / "e11b/runs.csv", usecols=["cell", "arm", "min_dist", "below_083"])
    cells = [("amr-rendezvous-N20", "Warehouse, 20 gathering", "#D55E00", "o"),
             ("amr-lattice-N10", "Warehouse, 10 formation", "#0072B2", "s"),
             ("drone-rendezvous-N10", "Drone, 10 gathering", "#009E73", "^"),
             ("drone-rendezvous-N20", "Drone, 20 gathering", "#CC79A7", "D"),
             ("drone-lattice-N10", "Drone, 10 formation", "#000000", "v")]
    w = [1, 0.3, 0.1, 0.03, 0.01]
    arms = ["split1", "w030", "w010", "w003", "weighted"]

    def ev(df, cell, arm):
        g = df[(df.cell == cell) & (df.arm == arm)]
        hit = (g.min_dist < 1.08) if cell.startswith("amr") else g.below_083.astype(bool)
        return int(hit.sum()), len(g)

    table = {}
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.1), sharey=True)
    XM = 0.0043                                   # x of the margin-first bar (outside the weight range)
    for ax, plat, ylab, ttl in zip(axes, ["amr", "drone"],
                                   ["body contact", "too close (< 83% of safety dist.)"],
                                   ["(a) Warehouse robots", "(b) Drones"]):
        cl = [c for c in cells if c[0].startswith(plat)]
        for i, (cell, lab, col, mk) in enumerate(cl):
            jit = 10 ** ((i - (len(cl) - 1) / 2) * 0.018)       # tiny log-x offset so bars do not coincide
            ks = [ev(e11b, cell, "split1")] + [ev(e11, cell, a) for a in arms[1:]]
            k5, n5 = ev(e11, cell, "M5")
            kA, nA = ev(e11, cell, "M5A")
            kM, nM = ev(e11, cell, "M0")
            table[cell] = dict(M5=k5 / n5, M5A=kA / nA, M0=kM / nM,
                               **{a: k / n for a, (k, n) in zip(arms, ks)}, counts=[k for k, _ in ks])
            xs = np.array(w) * jit
            p = np.array([k / n for k, n in ks])
            ci = np.array([wilson(k, n) for k, n in ks])
            ax.vlines(xs, ci[:, 0], ci[:, 1], color=col, lw=0.7, alpha=0.8, zorder=2)
            ax.plot(xs, p, color=col, lw=1.1, zorder=3)
            ax.plot(xs, p, ls="none", marker=mk, ms=4.6, mfc=col, mec="white", mew=0.5, zorder=4)
            ax.plot([xs[0], xs[0]], [k5 / n5, p[0]], color=col, lw=0.6, ls=(0, (2, 2)), zorder=2.5)
            ax.plot([xs[0]], [k5 / n5], ls="none", marker=mk, ms=8.0, mfc="white", mec=col, mew=1.0, zorder=3.5)
            ax.hlines(kA / nA, XM * 0.8 * jit, XM * 1.25 * jit, color=col, lw=1.6, ls=(0, (2.2, 1.2)), zorder=3)
        ax.set_xscale("log")
        ax.set_xlim(1.3, 0.0031)
        ax.set_xticks(w + [XM])
        ax.set_xticklabels(["1", "0.3", "0.1", "0.03", "0.01", "margin-\nfirst"])
        ax.minorticks_off()
        ax.axvline(0.0068, color="#bbbbbb", lw=0.6)
        ax.set_ylim(-0.04, 1.04)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_yticklabels(["0", "0.25", "0.5", "0.75", "1"])
        ax.tick_params(axis="y", labelleft=True)
        ax.set_ylabel("Failure rate\n" + ylab, fontsize=7)
        ax.set_title(ttl, loc="left", fontsize=8, fontweight="bold", color=INK, pad=3)
        ax.grid(axis="x", visible=False)
        ax.set_xlabel("Relative weight of the added distance")
        hh = [Line2D([], [], color=c[2], marker=c[3], ms=4.6, mfc=c[2], mec="white", mew=0.5, lw=1.1, label=c[1])
              for c in cl]
        ax.legend(handles=hh, loc="upper center", bbox_to_anchor=(0.5, -0.27), frameon=False, ncol=1,
                  handlelength=2.0, labelspacing=0.3, borderaxespad=0)
    key = [Line2D([], [], ls="none", marker="o", ms=5, mfc="#777777", mec="white", label="filled: split form"),
           Line2D([], [], ls="none", marker="o", ms=5, mfc="white", mec="#777777", mew=1.0,
                  label="hollow: original form (weight 1)"),
           Line2D([], [], color="#777777", lw=1.6, ls=(0, (2.2, 1.2)), label="dashed bar: margin-first")]
    fig.legend(handles=key, loc="lower center", bbox_to_anchor=(0.5, -0.005), ncol=3, frameon=False,
               handletextpad=0.3, columnspacing=1.6, borderaxespad=0)
    fig.subplots_adjust(left=0.085, right=0.995, top=0.93, bottom=0.34, wspace=0.12)
    save(fig, "fig5_v06")
    return table


if __name__ == "__main__":
    import sys
    if "--fig5" in sys.argv:          # only the dose-response figure (Fig. 5)
        for _c, _r in fig5_v06().items():
            print(_c, {k: (round(v, 2) if not isinstance(v, list) else v) for k, v in _r.items()})
        raise SystemExit
    if "--fig2" in sys.argv:          # only the closest-approach figure (Fig. 2)
        fig2_v05()
        raise SystemExit
    fig1()
    fig2()
    fig3()
    fig4()
    fig1_v05()
    fig2_v05()
