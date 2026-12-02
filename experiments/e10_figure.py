"""E10 mechanism figure: one real collision from the simulated traces, drawn from DATA (not a sketch).

Which run is drawn is fixed by a rule written in docs/e10-plan.md section 6 BEFORE any run exists, so the picture cannot
be the best-looking one: the FIRST seed, in ascending order, whose M5 run ended with body contact (amr-rendezvous).
For that run the pair at first contact is taken, the pushed robot is the one whose command broke the original
d_safe row on the other more (anatomy of experiments/e10_analyze.py), and the silent robot is the most enlarged
non-partner row of the pushed robot at the worst tick of its push episode. If the run has no push episode the figure
still draws the pair and says so; nothing is replaced by another run.

Left: top view at the worst tick of the push. The silent robot is drawn where the pushed robot BELIEVES it is (hollow
marker, old message) and where it really is (filled); the filled orange disc is the circle the pushed robot must stay
outside (radius asked), the dashed circle the plain safety distance. The hit robot has its safety circle and the body
contact line. Arrows: the command (blue) and the command the task wanted (grey).
Right: the same robots over time, relative to first contact: radius asked around the silent robot and the hit robot,
true distances, unsolvable ticks and the violation of the plain safety row on the hit robot.

  .venv/bin/python experiments/e10_figure.py [--runs-dir results/e10] [--out results/e10/fig_mechanism] [--seed S]
--seed is for the try-out seeds in tests and smoke runs only; the real figure uses the rule.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import e10_analyze as A  # noqa: E402
import e10_run as R10  # noqa: E402

BLUE, ORANGE, RED, GREY = "#0072B2", "#E69F00", "#D55E00", "#6b6b6b"  # Okabe-Ito


def pick_run(runs: pd.DataFrame, cell: str = "amr-rendezvous", arm: str = "M5") -> int | None:
    """The rule: lowest seed whose M5 run ended with body contact. None if no run did."""
    d = runs[(runs.cell == cell) & (runs.arm == arm) & (runs.collided.astype(bool))]
    return int(d.seed.min()) if len(d) else None


def episode_of_run(tr: A.Trace, cell) -> tuple[dict, pd.Series | None]:
    eps = A.find_episodes(tr, A.push_viol(cell))
    an = A.anatomy(tr, eps)
    if not an or an.get("no_rows"):
        return an, None
    ep = eps[(eps.pushed == an["pushed"]) & (eps.partner == an["partner"]) & (eps.t0 <= tr.t_ref + A.WINDOW_AFTER)
             & (eps.t1 >= tr.t_ref - A.WINDOW_BEFORE)]
    return an, (ep.loc[ep.max_viol_base.idxmax()] if len(ep) else None)


def draw(tr: A.Trace, out: Path, cell_key: str = "amr-rendezvous", summary: pd.DataFrame | None = None) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    cell = R10.CELLS[cell_key]
    an, ep = episode_of_run(tr, cell)
    if not an or an.get("no_rows"):
        raise RuntimeError("the chosen run has no first contact / no rows: nothing to draw")
    x, y, t_ref = an["pushed"], an["partner"], tr.t_ref
    if ep is not None:
        tick, j, t_w = int(ep.tick), int(ep.src), float(ep.t_worst)
    else:  # no push episode: the tick of the largest violation, source = most enlarged other row
        R, T = tr.R, tr.T
        r = R[(R.i == x) & (R.j == y) & (R.t > t_ref - A.WINDOW_BEFORE) & (R.t <= t_ref + A.WINDOW_AFTER)]
        w = r.loc[r.viol_base.idxmax()]
        tick, t_w = int(w.tick), float(w.t)
        oth = tr.rows_of_tick(tick)
        oth = oth[oth.j != y]
        j = int(oth.loc[oth.rad.idxmax()].j) if len(oth) else -1
    rows = tr.rows_of_tick(tick)
    P = tr.pall[tick].astype(float)
    ds = tr.d_safe
    fig = plt.figure(figsize=(12.5, 8.4))
    gs = fig.add_gridspec(4, 2, width_ratios=[1.15, 1], height_ratios=[1, 1, 1, 0.85], hspace=0.42, wspace=0.18)
    ax = fig.add_subplot(gs[:3, 0])
    ax.set_aspect("equal")
    # trajectories (10 ms grid) from 3 s before to 1 s after the worst tick
    ts = np.arange(len(tr.states_ds)) * 0.01
    sel = (ts >= t_w - 3.0) & (ts <= t_w + 1.0)
    for rid, col, lab in ((x, BLUE, "pushed robot"), (y, RED, "hit robot")) + (((j, ORANGE, "silent robot"),) if j >= 0 else ()):
        ax.plot(tr.states_ds[sel, rid, 0], tr.states_ds[sel, rid, 1], "-", color=col, lw=1.4, alpha=0.8)
    near = [r_ for r_ in range(P.shape[0]) if r_ not in (x, y, j) and np.linalg.norm(P[r_] - P[x]) < 4.0]
    for r_ in near:
        ax.plot(*P[r_], "o", color="#bbbbbb", ms=7, zorder=2)
        ax.annotate(str(r_), P[r_], fontsize=7, ha="center", va="center", color="white", zorder=3)
    if j >= 0:
        rj = rows[rows.j == j].iloc[0]
        pb = np.array([rj.pbx, rj.pby], float)  # where the pushed robot believes the silent robot is
        ax.add_patch(Circle(pb, rj.rad, fc=ORANGE, ec=ORANGE, alpha=0.18, lw=1.5, zorder=1))
        ax.add_patch(Circle(pb, ds, fc="none", ec=ORANGE, ls="--", lw=1.0, zorder=1))
        ax.plot(*pb, "o", mfc="white", mec=ORANGE, ms=11, mew=2, zorder=4)
        ax.plot(*P[j], "o", color=ORANGE, ms=11, zorder=4)
        ax.plot([pb[0], P[j][0]], [pb[1], P[j][1]], ":", color=ORANGE, lw=1)
        ax.annotate(f"silent robot {j}\nradius asked {rj.rad:.2f} m (plain {ds:.2f} m)\nage of its data {rj.A:.2f} s",
                    pb + np.array([0.0, rj.rad + 0.15]), color="#8a5d00", fontsize=8.5, ha="center", va="bottom")
    ax.add_patch(Circle(P[y], ds, fc="none", ec=RED, ls="--", lw=1.0))
    ax.add_patch(Circle(P[y], 2.0 * tr.meta["r_body"], fc="none", ec=RED, ls=":", lw=1.3))
    ax.plot(*P[y], "o", color=RED, ms=11, zorder=4)
    ax.plot(*P[x], "o", color=BLUE, ms=11, zorder=5)
    r_x = tr.T.iloc[tick]
    k = 0.6
    ax.annotate("", P[x] + k * np.array([r_x.ux, r_x.uy]), P[x], arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=2.2), zorder=6)
    ax.annotate("", P[x] + k * np.array([r_x.unx, r_x.uny]), P[x], arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.4, ls="--"), zorder=6)
    ang = tr.angle(tick, x, j, y) if j >= 0 else float("nan")
    ax.set_title(f"seed {tr.seed}, M5, t = {t_w:.2f} s (first contact {t_ref:.2f} s)\n"
                 f"robot {x} pushed toward {y}; silent-to-hit angle seen from {x}: {ang:.0f} deg", fontsize=9.5)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.grid(alpha=0.2)
    pts = np.array([P[x], P[y]] + ([P[j], pb] if j >= 0 else []))
    c = pts.mean(axis=0)
    span = max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1])) / 2 + (rj.rad if j >= 0 else ds) + 0.6
    ax.set_xlim(c[0] - span, c[0] + span)
    ax.set_ylim(c[1] - span, c[1] + span)
    handles = [plt.Line2D([], [], marker="o", ls="", color=BLUE, label="pushed robot (blue arrow: command, grey: wanted)"),
               plt.Line2D([], [], marker="o", ls="", color=RED, label="hit robot (dashed: safety distance, dotted: body contact)"),
               plt.Line2D([], [], marker="o", ls="", color=ORANGE, label="silent robot (hollow: where the pushed robot believes it is)")]
    ax.legend(handles=handles, loc="lower left", fontsize=7.5, framealpha=0.9)
    # ------------------------------------------------------------------ time series (pushed robot's rows)
    lo, hi = t_ref - 3.0, t_ref + 0.5
    R = tr.R
    rx = R[(R.i == x) & (R.t >= lo) & (R.t <= hi)]
    ry, rjj = rx[rx.j == y], (rx[rx.j == j] if j >= 0 else rx.iloc[:0])
    tk = tr.T[(tr.T.i == x) & (tr.T.t >= lo) & (tr.T.t <= hi)]
    a1, a2, a3 = (fig.add_subplot(gs[r, 1]) for r in range(3))
    # representativeness: every M5 collision run of the batch (amplification of its source row, angle), the drawn run marked
    asc = fig.add_subplot(gs[3, :])
    if summary is not None and len(summary):
        sm = summary[summary.get("has_episode", True) == True]  # noqa: E712
        asc.scatter(sm.ep_src_excess, sm.ep_angle, s=18, color=GREY, alpha=0.7, label=f"all {len(sm)} M5 collision runs of the batch")
        asc.axvline(sm.ep_src_excess.median(), color=GREY, ls=":", lw=1)
        asc.axhline(sm.ep_angle.median(), color=GREY, ls=":", lw=1)
        asc.annotate(f"median amplification {sm.ep_src_excess.median():.2f} m, median angle {sm.ep_angle.median():.0f} deg",
                     (0.99, 0.04), xycoords="axes fraction", ha="right", fontsize=8.5)
        asc.plot([rows[rows.j == j].rad.iloc[0] - ds if j >= 0 else np.nan], [ang], "*", color=BLUE, ms=15, label="the run drawn above")
        asc.set_xlabel("amplification of the silent robot's row: radius asked - d_safe [m]")
        asc.set_ylabel("angle silent-hit,\nseen from pushed [deg]")
        asc.legend(fontsize=8, loc="upper left")
        asc.grid(alpha=0.2)
    else:
        asc.text(0.5, 0.5, "no batch summary given (not representative information)", ha="center", va="center", transform=asc.transAxes)
        asc.set_axis_off()
    for a in (a1, a2, a3):
        a.set_xlim(lo - t_ref, hi - t_ref)
        a.grid(alpha=0.2)
        if j >= 0:
            st, en = tr.out.get(j, (np.array([]), np.array([])))
            for s_, e_ in zip(st, en):
                if e_ >= lo and s_ <= hi:
                    a.axvspan(s_ - t_ref, e_ - t_ref, color=ORANGE, alpha=0.12, lw=0)
        a.axvline(0, color="k", lw=0.8)
    a1.plot(ry.t - t_ref, ry.rad, color=RED, label="around hit robot")
    if len(rjj):
        a1.plot(rjj.t - t_ref, rjj.rad, color=ORANGE, label=f"around silent robot {j}")
    a1.axhline(ds, color=GREY, ls="--", lw=1)
    a1.set_ylabel("radius asked [m]")
    a1.legend(fontsize=7.5, loc="upper left")
    a1.set_title("pushed robot's rows (orange band: silent robot sends nothing)", fontsize=9)
    a2.plot(ry.t - t_ref, ry.d_true, color=RED, label="true distance to hit robot")
    if len(rjj):
        a2.plot(rjj.t - t_ref, rjj.d_true, color=ORANGE, label="true distance to silent robot")
    a2.axhline(2.0 * tr.meta["r_body"], color="k", ls=":", lw=1)
    a2.axhline(ds, color=GREY, ls="--", lw=1)
    a2.set_ylabel("distance [m]")
    a2.legend(fontsize=7.5, loc="upper right")
    a3.plot(ry.t - t_ref, ry.viol_base, color=RED, label="violation of the plain safety row on the hit robot")
    inf = tk[tk.infeasible]
    a3.plot(inf.t - t_ref, np.full(len(inf), -0.25), "|", color=BLUE, ms=9, label="pushed robot has no feasible command")
    a3.set_ylabel("violation [barrier units]")
    a3.set_xlabel("time from first contact [s]")
    a3.legend(fontsize=7.5, loc="upper left")
    a1.tick_params(labelbottom=False)
    a2.tick_params(labelbottom=False)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.95, bottom=0.07)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"), dpi=170)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
    return dict(seed=tr.seed, pushed=x, hit=y, silent=j, t_worst=t_w, t_contact=t_ref, has_episode=ep is not None,
                src_excess=float(rows[rows.j == j].rad.iloc[0] - ds) if j >= 0 else float("nan"), angle=ang)


# ---------------------------------------------------------------------------------------------------------------
# Submission version (paper Fig. 3) and supplement version. Same run (same rule), same data, no new selection.
# Reader-facing wording only: no seeds, no internal codes. Designed at single-column width (3.5 in) with every
# text at least 7 pt, so it can be placed at 1:1 without shrinking.
# ---------------------------------------------------------------------------------------------------------------
FS = 7.0


def _pick_episode(tr: A.Trace, cell_key: str):
    cell = R10.CELLS[cell_key]
    an, ep = episode_of_run(tr, cell)
    if not an or an.get("no_rows"):
        raise RuntimeError("the chosen run has no first contact / no rows: nothing to draw")
    x, y, t_ref = an["pushed"], an["partner"], tr.t_ref
    if ep is not None:
        tick, j, t_w = int(ep.tick), int(ep.src), float(ep.t_worst)
    else:
        R = tr.R
        r = R[(R.i == x) & (R.j == y) & (R.t > t_ref - A.WINDOW_BEFORE) & (R.t <= t_ref + A.WINDOW_AFTER)]
        w = r.loc[r.viol_base.idxmax()]
        tick, t_w = int(w.tick), float(w.t)
        oth = tr.rows_of_tick(tick)
        oth = oth[oth.j != y]
        j = int(oth.loc[oth.rad.idxmax()].j) if len(oth) else -1
    return x, y, j, tick, t_w, t_ref, ep


def _style(plt):
    plt.rcParams.update({"font.size": FS, "axes.labelsize": FS, "xtick.labelsize": FS, "ytick.labelsize": FS,
                         "legend.fontsize": FS, "axes.titlesize": FS, "font.family": "DejaVu Sans",
                         "axes.linewidth": 0.6, "pdf.fonttype": 42})


def draw_paper(tr: A.Trace, out: Path, cell_key: str = "amr-rendezvous") -> dict:
    """Paper Fig. 3: (a) scene snapshot (left), (b) radius requested by the pushed robot over time (right).

    7.0 x 3.2 in (two-column-wide figure that fits in half a page). Roles are told apart by colour AND marker/line style so the
    figure survives grey-scale printing and colour-vision deficiency: pushed = blue circle, silent = orange triangle,
    hit = black square (dash-dot line in (b))."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    _style(plt)
    HIT = "#1a1a1a"
    x, y, j, tick, t_w, t_ref, ep = _pick_episode(tr, cell_key)
    rows, P, ds = tr.rows_of_tick(tick), tr.pall[tick].astype(float), tr.d_safe
    fig, (ax, a1) = plt.subplots(1, 2, figsize=(7.0, 3.2), gridspec_kw=dict(width_ratios=[1.0, 1.15], wspace=0.28))
    ax.set_aspect("equal")
    ts = np.arange(len(tr.states_ds)) * 0.01
    sel = (ts >= t_w - 3.0) & (ts <= t_w + 1.0)
    for rid, col in ((x, BLUE), (y, HIT)) + (((j, ORANGE),) if j >= 0 else ()):
        ax.plot(tr.states_ds[sel, rid, 0], tr.states_ds[sel, rid, 1], "-", color=col, lw=0.8, alpha=0.6)
    rj = rows[rows.j == j].iloc[0]
    pb = np.array([rj.pbx, rj.pby], float)
    ax.add_patch(Circle(pb, rj.rad, fc=ORANGE, ec=ORANGE, alpha=0.2, lw=1.0, zorder=1))
    ax.add_patch(Circle(pb, ds, fc="none", ec=GREY, ls="--", lw=0.8, zorder=1))
    ax.plot(*pb, "^", mfc="white", mec=ORANGE, ms=6.5, mew=1.3, zorder=4)
    ax.plot(*P[j], "^", color=ORANGE, mec="k", mew=0.4, ms=6.5, zorder=4)
    ax.plot([pb[0], P[j][0]], [pb[1], P[j][1]], ":", color=ORANGE, lw=0.8)
    ax.add_patch(Circle(P[y], ds, fc="none", ec=GREY, ls="--", lw=0.8))
    ax.plot(*P[y], "s", color=HIT, ms=5.5, zorder=4)
    ax.plot(*P[x], "o", color=BLUE, ms=6, zorder=5)
    r_x = tr.T.iloc[tick]
    k = 0.6
    ax.annotate("", P[x] + k * np.array([r_x.ux, r_x.uy]), P[x], arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.4, mutation_scale=7), zorder=6)
    ax.annotate("", P[x] + k * np.array([r_x.unx, r_x.uny]), P[x], arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.0, ls="--", mutation_scale=7), zorder=6)
    pts = np.array([P[x], P[y], P[j], pb])
    c = pts.mean(axis=0)
    span = max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1])) / 2 + rj.rad + 0.35
    ax.set_xlim(c[0] - span, c[0] + span)
    ax.set_ylim(c[1] - span, c[1] + span)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.grid(alpha=0.2, lw=0.4)
    ax.set_title(f"(a) Scene {abs(t_w - t_ref):.2f} s before first contact", loc="left", fontsize=FS, fontweight="bold")
    # (b) radius requested by the pushed robot, per constraint
    lo, hi = t_ref - 3.0, t_ref + 0.5
    rx = tr.R[(tr.R.i == x) & (tr.R.t >= lo) & (tr.R.t <= hi)]
    ry, rjj = rx[rx.j == y], rx[rx.j == j]
    st, en = tr.out.get(j, (np.array([]), np.array([])))
    for s_, e_ in zip(st, en):
        if e_ >= lo and s_ <= hi:
            a1.axvspan(s_ - t_ref, e_ - t_ref, color=ORANGE, alpha=0.12, lw=0)
    a1.axvline(0, color="k", lw=0.6)
    a1.plot(rjj.t - t_ref, rjj.rad, color=ORANGE, lw=1.4, label="around the silent robot")
    a1.plot(ry.t - t_ref, ry.rad, color=HIT, lw=1.3, ls="-.", label="around the hit robot")
    a1.axhline(ds, color=GREY, ls="--", lw=0.8)
    a1.set_xlim(lo - t_ref, hi - t_ref)
    a1.set_xlabel("time from first contact [s]")
    a1.set_ylabel("radius requested [m]")
    a1.grid(alpha=0.2, lw=0.4)
    a1.set_title("(b) Radius the pushed robot must keep", loc="left", fontsize=FS, fontweight="bold")
    a1.legend(loc="upper left", fontsize=FS, frameon=True, framealpha=0.9, edgecolor="none", handlelength=2.0, labelspacing=0.25)
    a1.text(0.02, 0.62, "shaded: silent robot sends nothing;\ngrey dashed: original safety distance", transform=a1.transAxes,
            fontsize=FS, color="#444444", va="center")
    # One legend row under both panels (never over data): marker legend for (a), line legend is inside (b).
    h = [plt.Line2D([], [], marker="o", ls="", color=BLUE, ms=5, label="pushed robot"),
         plt.Line2D([], [], marker="s", ls="", color=HIT, ms=5, label="hit robot"),
         plt.Line2D([], [], marker="^", ls="", color=ORANGE, mec="k", mew=0.4, ms=5.5, label="silent robot, true position"),
         plt.Line2D([], [], marker="^", ls="", mfc="white", mec=ORANGE, ms=5.5, label="silent robot, last heard"),
         plt.Line2D([], [], color=ORANGE, lw=5, alpha=0.3, label=f"radius requested ({rj.rad:.2f} m)"),
         plt.Line2D([], [], color=GREY, ls="--", lw=0.8, label=f"safety distance ({ds:.2f} m)"),
         plt.Line2D([], [], color=BLUE, lw=1.4, label="command"),
         plt.Line2D([], [], color=GREY, ls="--", lw=1.0, label="wanted command")]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, fontsize=FS, handletextpad=0.4, handlelength=1.6, columnspacing=1.2,
               labelspacing=0.3, bbox_to_anchor=(0.5, -0.02))
    fig.subplots_adjust(left=0.07, right=0.985, top=0.93, bottom=0.27)
    # actual values of the hit-robot radius line (the caption must follow these, not the other way round)
    probe = {}
    for dt in (-3.0, -1.0, -0.5, -0.3, -0.1, -0.03, 0.0, 0.1, 0.2, 0.3, 0.5):
        for nm, d in (("hit", ry), ("silent", rjj)):
            if len(d):
                k_ = int((d.t - t_ref - dt).abs().values.argmin())
                probe[f"{nm}@{dt:+.2f}s"] = (round(float(d.t.iloc[k_] - t_ref), 3), round(float(d.rad.iloc[k_]), 4))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"), dpi=400, pad_inches=0.03)
    fig.savefig(out.with_suffix(".pdf"), pad_inches=0.03)
    plt.close(fig)
    return dict(pushed=x, hit=y, silent=j, t_worst=t_w, t_contact=t_ref, radius=float(rj.rad), d_safe=float(ds), probe=probe)


def draw_supplement(tr: A.Trace, out: Path, cell_key: str = "amr-rendezvous", summary: pd.DataFrame | None = None) -> dict:
    """Supplement: distances, violation of the original safety constraint, and all collision runs of the batch."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _style(plt)
    x, y, j, tick, t_w, t_ref, ep = _pick_episode(tr, cell_key)
    ds, rows = tr.d_safe, tr.rows_of_tick(tick)
    lo, hi = t_ref - 3.0, t_ref + 0.5
    rx = tr.R[(tr.R.i == x) & (tr.R.t >= lo) & (tr.R.t <= hi)]
    ry, rjj = rx[rx.j == y], (rx[rx.j == j] if j >= 0 else rx.iloc[:0])
    tk = tr.T[(tr.T.i == x) & (tr.T.t >= lo) & (tr.T.t <= hi)]
    fig, axs = plt.subplots(4, 1, figsize=(3.5, 7.0), gridspec_kw=dict(height_ratios=[1, 1, 1, 1.1], hspace=0.55))
    a2, a3, a4, asc = axs
    for a in (a2, a3, a4):
        a.set_xlim(lo - t_ref, hi - t_ref)
        a.grid(alpha=0.2, lw=0.4)
        a.axvline(0, color="k", lw=0.6)
        if j >= 0:
            for s_, e_ in zip(*tr.out.get(j, (np.array([]), np.array([])))):
                if e_ >= lo and s_ <= hi:
                    a.axvspan(s_ - t_ref, e_ - t_ref, color=ORANGE, alpha=0.12, lw=0)
    a2.plot(ry.t - t_ref, ry.d_true, color=RED, lw=1.2, label="to the hit robot")
    if len(rjj):
        a2.plot(rjj.t - t_ref, rjj.d_true, color=ORANGE, lw=1.2, label="to the silent robot")
    a2.axhline(2.0 * tr.meta["r_body"], color="k", ls=":", lw=0.8)
    a2.axhline(ds, color=GREY, ls="--", lw=0.8)
    a2.set_ylabel("true distance [m]")
    a2.set_title("(a) Distances (dotted: body contact; dashed: safety distance)", loc="left", fontsize=FS, fontweight="bold")
    a2.legend(loc="upper right", frameon=False, labelspacing=0.2)
    a3.plot(ry.t - t_ref, ry.viol_base, color=RED, lw=1.2)
    a3.set_ylabel("violation [barrier units]")
    a3.set_title("(b) Violation of the original safety constraint\n      on the hit robot", loc="left", fontsize=FS, fontweight="bold")
    inf = tk[tk.infeasible]
    a4.plot(inf.t - t_ref, np.ones(len(inf)), "|", color=BLUE, ms=10)
    a4.set_yticks([])
    a4.set_ylim(0.5, 1.5)
    a4.set_xlabel("time from first contact [s]")
    a4.set_title("(c) Ticks where the pushed robot has no feasible command", loc="left", fontsize=FS, fontweight="bold")
    ang = tr.angle(tick, x, j, y) if j >= 0 else float("nan")
    if summary is not None and len(summary):
        sm = summary[summary.get("has_episode", True) == True]  # noqa: E712
        asc.scatter(sm.ep_src_excess, sm.ep_angle, s=9, color=GREY, alpha=0.7, lw=0, label=f"all {len(sm)} runs that ended in body contact")
        asc.axvline(sm.ep_src_excess.median(), color=GREY, ls=":", lw=0.8)
        asc.axhline(sm.ep_angle.median(), color=GREY, ls=":", lw=0.8)
        if j >= 0:
            asc.plot([rows[rows.j == j].rad.iloc[0] - ds], [ang], "*", color=BLUE, ms=9, label="run shown in Fig. 3")
        asc.set_xlabel("extra radius requested around the silent robot [m]")
        asc.set_ylabel("angle silent-to-hit,\nseen from pushed [deg]")
        asc.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=1, frameon=False, labelspacing=0.2)
        asc.grid(alpha=0.2, lw=0.4)
        asc.set_title("(d) Is the run in Fig. 3 typical? (dotted: medians)", loc="left", fontsize=FS, fontweight="bold")
    else:
        asc.set_axis_off()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    return dict(ok=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default=str(ROOT / "results" / "e10"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--paper", action="store_true", help="write the submission Fig. 3 and the supplement figure")
    ap.add_argument("--seed", type=int, default=None, help="try-out seeds only (smoke); the real figure follows the rule")
    a = ap.parse_args(argv)
    rd = Path(a.runs_dir)
    runs = pd.read_csv(rd / "runs.csv")
    seed = a.seed if a.seed is not None else pick_run(runs)
    if a.seed is not None:
        R10.check_seeds([a.seed], smoke=True)
    if seed is None:
        raise SystemExit("no M5 run of amr-rendezvous ended with body contact: nothing to draw (say so in the report)")
    tr = A.load_trace(rd / "trace", "amr-rendezvous", "M5", seed)
    summ = A.mechanism(runs, rd / "trace", "amr-rendezvous")["anatomy"]  # all M5 runs; the figure's scatter uses the collision runs
    if a.paper:
        print(draw_paper(tr, ROOT / "docs" / "writing" / "figures" / "fig3_v05"))
        print(draw_supplement(tr, ROOT / "docs" / "supplement" / "figures" / "fig_mechanism_full", summary=summ))
        return
    info = draw(tr, Path(a.out) if a.out else rd / "fig_mechanism", summary=summ)
    print(info)


if __name__ == "__main__":
    main()
