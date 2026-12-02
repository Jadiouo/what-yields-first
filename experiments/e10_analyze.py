"""E10 analysis: the tick-by-tick mechanism analysis of the original ROS 2 log analysis (not distributed), redone on SIMULATED traces
(experiments/e10_run.py), judged against the numbers written down in docs/e10-plan.md BEFORE the run.

Definitions are those of experiments/e7_mechanism.py (the original analysis of the lost ROS 2 logs); where the
simulator forces a difference it is listed in docs/e10-plan.md section 4 ("what differs from the original"). In words:

  tick row        one neighbour message that robot i used at one control tick (age A, radius asked, slack, ...)
  fresh           A <= A_MAX = 2 T_c (0.1 s for the warehouse robot)
  push episode    consecutive ticks (gaps <= 0.3 s) at which robot x, using a FRESH message of y, chose a command that
                  breaks the ORIGINAL d_safe row on y by more than PUSH_VIOL (the safety filter let x approach y faster
                  than the plain barrier allows). x = the PUSHED robot, y = the robot that gets hit (partner)
  source row      the most enlarged row of x at the episode's worst tick that is NOT the partner's; its robot is the
                  SILENT robot (the one whose data got old); amplification = radius - d_safe
  angle           angle at x between the direction to the silent robot and to the partner, true positions, worst tick
  collision seg.  an episode whose closest true approach to the partner is below body contact (2 r_body)
  pusher          of the two robots at first contact, the one whose chosen command violated the original d_safe row on
                  the other more, in the 1 s before contact (e7_mechanism.anatomy_of)

Everything is descriptive until judged: the criteria and their tolerances are the constants below, copied from the plan
(tests/test_e10.py checks that the constants and the plan table agree).

Usage:
  .venv/bin/python experiments/e10_analyze.py                       # results/e10, real seeds: validity check + verdict
  .venv/bin/python experiments/e10_analyze.py --smoke --runs-dir results/e10_smoke   # try-out seeds, NOT a judgement
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import e10_run as R10  # noqa: E402
import e8_analyze as e8a  # noqa: E402  (exact McNemar; read-only import, frozen file)

# ------------------------------------------------------------------------------------------ definitions
PUSH_VIOL_AMR = 0.5  # original PUSH_VIOL (barrier units, warehouse robot); other platforms are scaled, see push_viol()
EXCESS_BIG = 0.3  # m, warehouse robot: a row whose radius exceeds d_safe by more is "strongly enlarged"
GAP = 0.3  # s: ticks of one (pushed, partner) pair closer than this belong to one push episode
WINDOW_BEFORE, WINDOW_AFTER = 1.0, 0.06  # anatomy window around first contact (e7_mechanism.anatomy_of)
HI_DOSE = 0.6  # s: source max age counted as "high dose" (post hoc cut of the original, replicated here)
LO_DOSE = 0.5

# ---- criteria (docs/e10-plan.md section 5). "orig" = the number in e7-mechanism.md. C1 and C6 bands were written BEFORE the
# try-out look; C2-C5 and C7 bands cannot be shown to have been (plan section 11).
BANDS = dict(
    m5_rate_min=0.57,            # one-sided: L0 66.8 % (E6, n=1000) - 2 SE at n = 100, rounded down; MORE collisions is not a failure
    m0_rate_max=0.10,            # baseline sanity only (does not enter the verdict): E6 0.031, E9 0.06 (n=100)
    remedy_rate_max=0.02,        # M5A, M5C: 0/1000 in E6, 0/100 in E9 -> at most 2 of 100
    src_excess_median=(1.6, 2.6),  # orig 2.1 m (range 1.0-3.5, 20 runs); +-0.5 m
    src_excess_min_share=0.85,   # share of collision runs with amplification >= 1.0 m (orig 20/20)
    angle_median_min=135.0,      # deg; orig 163 (53 segments)
    angle_share_gt90_min=0.75,   # new, from geometry: more than three quarters on opposite sides
    pusher_infeasible_min=0.90,  # share of collision runs, pushed robot with >= 1 unsolvable tick in 0.5 s before contact (orig 20/20)
    same_event_inf_min=0.40,     # same-event unsolvable share of the pushed robot, M5 / M5A / M5C (orig 0.61 / 0.63 / 0.63)
    same_event_inf_diff_max=0.20,
    same_event_m0_max=0.10,      # orig 0
    dose_hi_min=0.10, dose_lo_max=0.03,  # collision share of segments with source max age >= 0.6 s / < 0.5 s (orig 0.17 / 0.006)
    silent_share_min=0.85,       # secondary: silent robot still silent or ended <= 0.1 s before contact (orig 52/53)
    u_close_pos_min=0.90, u_close_median=(0.8, 1.6),  # secondary (orig 20/20 positive, +1.05..+1.48, median +1.22)
    pusher_not_silent_min=0.85,  # secondary: pushed robot itself not in an outage (orig 0/53)
    push_episode_min=0.90,       # secondary: collision runs with a push episode on the colliding pair
    eliminate_margin=0.05,       # E9 plan 5.4 rule: eliminated if rate <= M0 + 0.05
    cap_inversion_max=0.05,      # allowed decrease of the collision rate when the cap is loosened
    min_collision_runs=30,       # fewer M5 collision runs: the mechanism items are "uninformative"
)
# predicted class of each variant against M0 / M5 of the same seeds: E = eliminated (rate <= M0 + 0.05), N = not eliminated
PREDICT = dict(weighted="E", M5A="E", M5C="E", cap03="E", cap06="E", cap09="E",
               rho1="N", norm="N", oneA="N", nodbl="N", sym="N", cap12="N", cap15="N")
# the six the paper's sentence rests on ("not an artefact of the slack weight, the units or the two-term rule; the relative weight
# of what gives way decides it"): ALL must match for "consistent". Of the other seven, MIN_OTHER_MATCH of 7 must match.
STRUCTURAL = ("weighted", "M5A", "rho1", "norm", "oneA", "nodbl")
MIN_OTHER_MATCH = 6
MIN_STRUCT_PARTLY = 4  # fewer than 4 of the 6 structural variants as predicted -> "inconsistent"


def push_viol(cell) -> float:
    """PUSH_VIOL of the original (0.5, warehouse robot), scaled to other platforms by d_safe * v_max (the unit of the
    constraint violation G u - b); identical to 0.5 for the warehouse robot."""
    a = R10.CELLS["amr-rendezvous"]
    return PUSH_VIOL_AMR * (cell.d_safe * cell.v_max) / (a.d_safe * a.v_max)


# ------------------------------------------------------------------------------------------------ traces
class Trace:
    """One traced run, as DataFrames: ``T`` one row per (robot, tick), ``R`` one row per neighbour message used."""

    def __init__(self, path: Path):
        z = np.load(path)
        self.path = Path(path)
        self.meta = dict(zip(R10.META_FIELDS, map(float, z["meta"])))
        self.d_safe, self.a_max = self.meta["d_safe"], self.meta["a_max"]
        self.d_col = 2.0 * self.meta["r_body"]
        T = pd.DataFrame({f: z[f"tk_{f}"] for f in R10.TICK_FIELDS})
        T["i"], T["k"] = z["tk_i"].astype(int), z["tk_k"].astype(int)
        T["infeasible"], T["out_i"] = z["tk_infeasible"], z["tk_out_i"]
        R = pd.DataFrame({f: z[f"rw_{f}"] for f in R10.ROW_FIELDS})
        R["tick"] = R["tick"].astype(int)
        R["j"] = R["j"].astype(int)
        for c in ("i", "k", "t"):
            R[c] = T[c].values[R["tick"].values]
        R["i"] = R["i"].astype(int)
        self.T, self.R = T, R
        self.pall = z["tk_pall"]
        self.states_ds = z["states_ds"]
        self.out = {}
        for r, s, e in zip(z["out_robot"], z["out_start"], z["out_end"]):
            st, en = self.out.get(int(r), (np.array([]), np.array([])))
            self.out[int(r)] = (np.append(st, s), np.append(en, e))
        self.starts = np.searchsorted(R["tick"].values, np.arange(len(T) + 1))
        self.seed, self.t_ref = int(self.meta["seed"]), self.meta["t_contact"]
        self.pair = (int(self.meta["pair_a"]), int(self.meta["pair_b"]))

    def rows_of_tick(self, tick: int) -> pd.DataFrame:
        return self.R.iloc[self.starts[tick]: self.starts[tick + 1]]

    def silence(self, j: int, t: float):
        """(in outage at t, length of the latest outage that started <= t, its end, since-end) of robot j."""
        st, en = self.out.get(j, (np.array([]), np.array([])))
        k = np.flatnonzero(st <= t)
        if not len(k):
            return False, float("nan"), float("nan")
        s, e = st[k[-1]], en[k[-1]]
        return bool(t < e), float(e - s), float(e)

    def angle(self, tick: int, x: int, j: int, y: int) -> float:
        """Angle [deg] at x between the directions to j (silent robot) and y (partner), true positions at that tick."""
        P = self.pall[tick].astype(float)
        u, v = P[j] - P[x], P[y] - P[x]
        return float(np.degrees(np.arccos(np.clip(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)), -1, 1))))

    def closing(self, tick: int, x: int, y: int):
        """Components of the command and of the nominal command toward y (true direction), m/s."""
        P = self.pall[tick].astype(float)
        d = P[y] - P[x]
        d = d / np.linalg.norm(d)
        r = self.T.iloc[tick]
        return float(np.array([r.ux, r.uy]) @ d), float(np.array([r.unx, r.uny]) @ d)


def load_trace(trace_dir: Path, cell: str, arm: str, seed: int) -> Trace:
    return Trace(Path(trace_dir) / f"{cell}_{arm}_s{seed}.npz")


# --------------------------------------------------------------------------------------------- episodes
def find_episodes(tr: Trace, pv: float, eb: float = EXCESS_BIG) -> pd.DataFrame:
    """Push episodes of one run (e7_mechanism.find_episodes). Columns: see the dict below."""
    R = tr.R
    ev = R[(R.A <= tr.a_max) & (R.viol_base > pv)]
    rows = []
    for (x, y), g in ev.groupby(["i", "j"]):
        g = g.sort_values("t")
        cut = np.flatnonzero(np.diff(g.t.values) > GAP) + 1
        for part in np.split(np.arange(len(g)), cut):
            e = g.iloc[part]
            w = e.loc[e.viol_base.idxmax()]
            tick = int(w.tick)
            allr = tr.rows_of_tick(tick)
            oth = allr[allr.j != y]
            src = oth.loc[oth.rad.idxmax()] if len(oth) else None
            j = int(src.j) if src is not None else -1
            dom = allr.loc[allr.slack.idxmax()]  # the row that cost the most slack (e7 "dom")
            if j >= 0:
                win = R[(R.i == x) & (R.j == j) & (R.t >= e.t.min() - 0.05) & (R.t <= e.t.max() + 0.05)]
                in_out, dur, end = tr.silence(j, float(w.t))
            else:
                win, in_out, dur, end = R.iloc[:0], False, float("nan"), float("nan")
            cl, cln = tr.closing(tick, int(x), int(y))
            hit = e[e.d_true < tr.d_col]
            rows.append(dict(
                seed=tr.seed, pushed=int(x), partner=int(y), t0=float(e.t.min()), t1=float(e.t.max()),
                max_viol_base=float(e.viol_base.max()), depth=float(e.d_true.min()), t_worst=float(w.t), tick=tick,
                t_contact=float(hit.t.min()) if len(hit) else float("nan"), collision=bool(len(hit)),
                src=j, src_A_max=float(win.A.max()) if len(win) else float("nan"),
                src_excess=float(src.rad - tr.d_safe) if src is not None else float("nan"),
                src_a_rep=float(src.a_rep) if src is not None else float("nan"),
                src_silent_now=bool(src.out_j) if src is not None else False, src_outage_dur=dur, src_end=end,
                src_still_silent=in_out, angle=tr.angle(tick, int(x), j, int(y)) if j >= 0 else float("nan"),
                n_strong_rows=int(((allr.rad - tr.d_safe) > eb).sum()), n_stale_rows=int((allr.A > tr.a_max).sum()),
                infeasible=bool(tr.T.infeasible.values[tick]), pushed_silent=bool(tr.T.out_i.values[tick]),
                u_close=cl, un_close=cln, dom=int(dom.j), dom_excess=float(dom.rad - tr.d_safe),
                dom_is_partner=bool(int(dom.j) == y)))
    return pd.DataFrame(rows)


def anatomy(tr: Trace, eps: pd.DataFrame) -> dict:
    """The colliding pair of one run (first contact): who pushed, the episode that holds the push, the last 0.5 s of the
    pushed robot. Returns {} if the run has no contact."""
    if not math.isfinite(tr.t_ref):
        return {}
    a, b, t_ref, R, T = *tr.pair, tr.t_ref, tr.R, tr.T
    best = None
    for x, y in ((a, b), (b, a)):
        r = R[(R.i == x) & (R.j == y) & (R.t > t_ref - WINDOW_BEFORE) & (R.t <= t_ref + WINDOW_AFTER)]
        if len(r):
            m = r.loc[r.viol_base.idxmax()]
            if best is None or m.viol_base > best[2].viol_base:
                best = (x, y, m)
    if best is None:
        return dict(seed=tr.seed, no_rows=True)
    x, y, m = best
    last = T[(T.i == x) & (T.t > t_ref - 0.5) & (T.t <= t_ref)]
    out = dict(seed=tr.seed, pushed=int(x), partner=int(y), t_ref=t_ref, t_push=float(m.t), push_viol=float(m.viol_base),
               infeasible_last05_any=bool(last.infeasible.any()), infeasible_last05_frac=float(last.infeasible.mean()) if len(last) else float("nan"),
               has_episode=False)
    ep = eps[(eps.pushed == x) & (eps.partner == y) & (eps.t0 <= t_ref + WINDOW_AFTER) & (eps.t1 >= t_ref - WINDOW_BEFORE)] if len(eps) else eps
    if len(ep):
        e = ep.loc[ep.max_viol_base.idxmax()]
        out.update(has_episode=True, **{f"ep_{k}": v for k, v in e.items() if k not in ("seed", "pushed", "partner")})
    return out


def windows(tr: Trace, an: dict, offsets=(-2.0, -1.0, -0.5, -0.25, -0.1, 0.0)) -> list[dict]:
    """The pair in the last 2 s before first contact (e7_mechanism.cmd_windows): p = pushed, q = partner."""
    if not an or an.get("no_rows"):
        return []
    R, T = tr.R, tr.T
    x, y = an["pushed"], an["partner"]
    out = []
    for o in offsets:
        t = an["t_ref"] + o
        row = dict(seed=tr.seed, offset=o)
        for tag, (u, v) in (("p", (x, y)), ("q", (y, x))):
            pv = R[(R.i == u) & (R.j == v)]
            if not len(pv):
                continue
            q = pv.iloc[(pv.t - t).abs().argmin()]
            tq = T.iloc[int(q.tick)]
            row.update({f"{tag}_A": q.A, f"{tag}_rad": q.rad, f"{tag}_infeasible": bool(tq.infeasible),
                        f"{tag}_speed": float(np.hypot(tq.ux, tq.uy)), f"{tag}_viol_base": q.viol_base})
            if tag == "p":
                row["d_true"] = q.d_true
        out.append(row)
    return out


def same_event(tr: Trace, e: pd.Series) -> dict:
    """What robot e.pushed did to partner e.partner in the window of M5's push episode, in ANOTHER arm's trace of the
    same seed (e7_mechanism.cmd_arms). Trajectories diverge once the arms differ, so this is descriptive."""
    w0, w1 = e.t0 - 0.5, e.t1 + 0.3
    x, y = int(e.pushed), int(e.partner)
    R, T = tr.R, tr.T
    ps = R[(R.i == x) & (R.j == y) & (R.t >= w0) & (R.t <= w1)]
    allx = R[(R.i == x) & (R.t >= w0) & (R.t <= w1)]
    tkx = T[(T.i == x) & (T.t >= w0) & (T.t <= w1)]
    stale = allx[allx.A > tr.a_max]
    return dict(depth=float(ps.d_true.min()) if len(ps) else float("nan"), max_A=float(allx.A.max()) if len(allx) else float("nan"),
                max_stale_excess=float((stale.rad - tr.d_safe).max()) if len(stale) else 0.0,
                infeasible_frac=float(tkx.infeasible.mean()) if len(tkx) else float("nan"),
                max_viol_base=float(ps.viol_base.max()) if len(ps) else float("nan"))


# ------------------------------------------------------------------------------------------ run level
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def rates_table(runs: pd.DataFrame, cell: str) -> pd.DataFrame:
    """Per arm: runs, collisions (body contact), Wilson interval, closest approach, unsolvable solves per run."""
    d = runs[runs.cell == cell]
    rows = []
    for arm, g in d.groupby("arm"):
        k, n = int(g.collided.sum()), len(g)
        lo, hi = wilson(k, n)
        rows.append(dict(arm=arm, n=n, collided=k, rate=k / n, ci_lo=lo, ci_hi=hi, below_083=float(g.below_083.mean()),
                         min_dist_min=float(g.min_dist.min()), min_dist_median=float(g.min_dist.median()),
                         n_infeasible_mean=float(g.n_infeasible.mean())))
    return pd.DataFrame(rows).set_index("arm")


def classify(rate: float, r0: float, r5: float, margin: float) -> str:
    """E9 plan 5.4: eliminated if rate <= M0 + margin; reduced if <= M0 + (M5 - M0)/2; otherwise not fixed."""
    if rate <= r0 + margin:
        return "eliminated"
    if rate <= r0 + 0.5 * (r5 - r0):
        return "reduced"
    return "not_fixed"


def paired_vs(runs: pd.DataFrame, cell: str, arm: str, ref: str) -> dict:
    d = runs[runs.cell == cell]
    a = d[d.arm == arm].set_index("seed").collided
    b = d[d.arm == ref].set_index("seed").collided.reindex(a.index)
    bb = int(((a) & (~b)).sum())
    cc = int(((~a) & (b)).sum())
    return dict(only_arm=bb, only_ref=cc, p_arm_worse=e8a.mcnemar_one_sided(bb, cc), p_ref_worse=e8a.mcnemar_one_sided(cc, bb))


def variant_table(runs: pd.DataFrame, cell: str = "amr-rendezvous") -> pd.DataFrame:
    rt = rates_table(runs, cell)
    r0, r5 = rt.loc["M0", "rate"], rt.loc["M5", "rate"]
    rt["class"] = [classify(r, r0, r5, BANDS["eliminate_margin"]) for r in rt["rate"]]
    rt["predicted"] = [PREDICT.get(a, "") for a in rt.index]
    rt["match"] = [("" if p == "" else (c == "eliminated") == (p == "E")) for c, p in zip(rt["class"], rt["predicted"])]
    return rt


# ---------------------------------------------------------------------------------------- the mechanism
def mechanism(runs: pd.DataFrame, trace_dir: Path, cell: str = "amr-rendezvous") -> dict:
    """All mechanism numbers of one cell from the traces of its M5 runs (and M0 / M5A / M5C for the same-event table)."""
    cc = R10.CELLS[cell]
    pv = push_viol(cc)
    m5 = runs[(runs.cell == cell) & (runs.arm == "M5")].sort_values("seed")
    eps_all, an_all, win_all = [], [], []
    for s in m5.seed:
        tr = load_trace(trace_dir, cell, "M5", int(s))
        eps = find_episodes(tr, pv)
        an = anatomy(tr, eps)
        eps_all.append(eps)
        if an and not an.get("no_rows"):
            an_all.append(an)
            win_all.extend(windows(tr, an))
    eps = pd.concat(eps_all, ignore_index=True) if eps_all else pd.DataFrame()
    an = pd.DataFrame(an_all)
    wn = pd.DataFrame(win_all)
    # same-event table: the worst episode of every M5 run that has one, looked up in the other arms of the same seed
    se = []
    if len(eps):
        worst = eps.loc[eps.groupby("seed").depth.idxmin()]
        for arm in ("M5", "M0", "M5A", "M5C"):
            for e in worst.itertuples():
                f = Path(trace_dir) / f"{cell}_{arm}_s{e.seed}.npz"
                if f.exists():
                    se.append(dict(arm=arm, seed=e.seed, **same_event(Trace(f), pd.Series(e._asdict()))))
    return dict(episodes=eps, anatomy=an, windows=wn, same_event=pd.DataFrame(se))


def summarize(mech: dict, n_m5_runs: int) -> dict:
    """The numbers the criteria need (see BANDS), plus descriptive extras. All from ``mechanism``'s tables."""
    eps, an, se = mech["episodes"], mech["anatomy"], mech["same_event"]
    out = dict(n_m5_runs=n_m5_runs)
    ca = an
    out["n_collision_runs"] = int(len(ca))
    if len(ca):
        out["push_episode_share"] = float(ca.has_episode.mean())
        out["pusher_infeasible_share"] = float(ca.infeasible_last05_any.mean())
        out["pusher_infeasible_frac_median"] = float(ca.infeasible_last05_frac.median())
        e = ca[ca.has_episode]
        out["n_with_episode"] = int(len(e))
        if len(e):
            ex = e.ep_src_excess.dropna()
            out["src_excess_median"] = float(ex.median()) if len(ex) else float("nan")
            out["src_excess_range"] = [float(ex.min()), float(ex.max())] if len(ex) else [float("nan")] * 2
            out["src_excess_ge1_share"] = float((ex >= 1.0).mean()) if len(ex) else float("nan")
            out["dom_excess_median"] = float(e.ep_dom_excess.median())
            out["u_close_median"] = float(e.ep_u_close.median())
            out["u_close_pos_share"] = float((e.ep_u_close > 0).mean())
            out["pushed_not_silent_share"] = float((~e.ep_pushed_silent.astype(bool)).mean())
            sil = e[e.ep_src >= 0]
            tc = sil.ep_t_contact.where(sil.ep_t_contact.notna(), sil.t_ref)
            gap = tc - sil.ep_src_end
            out["silent_share"] = float(((gap < 0.1)).mean()) if len(sil) else float("nan")  # ongoing (gap<0) or ended <= 0.1 s ago
            out["silent_ongoing_share"] = float((gap < 0).mean()) if len(sil) else float("nan")
            out["push_viol_median"] = float(e.push_viol.median())
    if len(eps):
        cs = eps[eps.collision]
        out["n_segments"] = int(len(eps))
        out["n_collision_segments"] = int(len(cs))
        ang = cs.angle.dropna()
        out["angle_median"] = float(ang.median()) if len(ang) else float("nan")
        out["angle_share_gt90"] = float((ang > 90).mean()) if len(ang) else float("nan")
        hi, lo = eps[eps.src_A_max >= HI_DOSE], eps[eps.src_A_max < LO_DOSE]
        out["dose"] = dict(n_hi=int(len(hi)), n_lo=int(len(lo)), share_hi=float(hi.collision.mean()) if len(hi) else float("nan"),
                           share_lo=float(lo.collision.mean()) if len(lo) else float("nan"))
        out["pushed_silent_collision_segments"] = int(cs.pushed_silent.sum())
    if len(se):
        g = se.groupby("arm")
        out["same_event"] = {a: dict(n=int(len(d)), infeasible_frac_median=float(d.infeasible_frac.median()),
                                     depth_median=float(d.depth.median()), depth_min=float(d.depth.min()),
                                     below_contact=int((d.depth < 1.08).sum()), max_A_median=float(d.max_A.median()),
                                     max_viol_base_median=float(d.max_viol_base.median())) for a, d in g}
    return out


# ------------------------------------------------------------------------------------------- the verdict
def _in(x, band):
    return bool(x is not None and not (isinstance(x, float) and math.isnan(x)) and band[0] <= x <= band[1])


def evaluate(rates: pd.DataFrame, variants: pd.DataFrame, s: dict, valid: bool = True) -> dict:
    """Criteria of docs/e10-plan.md section 5 and the verdict. ``rates`` and ``variants`` are the amr tables; ``s`` =
    summarize(...); ``valid`` = the validity check of the batch. Returns {"items", "groups", "verdict", ...}.

    Verdict labels (deliberately NOT "reproduced": this is a same-code, same-scenario, new-seed regression check against
    the numbers of the lost ROS 2 analysis, not an independent reproduction):
      invalid            the batch failed validity: no judgement at all
      inconsistent       C1 fails (the failure does not appear or a remedy collides) or fewer than MIN_STRUCT_PARTLY of
                         the six structural variants come out as predicted
      consistent         C1, C2, C3, C4 and C6 all pass
      partly_consistent  everything else
    Items with ``disc`` False are near-definitional (C2, C3, C4a): they can fail only through a bug or a changed
    model, and are descriptive, not evidence for the mechanism. Pure function of its inputs."""
    B = BANDS
    items = []

    def add(gid, name, observed, passed, expected, core=True, note="", disc=True):
        items.append(dict(group=gid, item=name, observed=observed, expected=expected, passed=bool(passed) if passed is not None else None,
                          core=core, note=note, discriminating=disc))

    nan = float("nan")
    r = rates["rate"]
    above = " (above the earlier two-sided band 0.57-0.77: reported, not a failure)" if float(r["M5"]) > 0.77 else ""
    add("C1", "M5 collision rate (one-sided: the failure appears)", float(r["M5"]), float(r["M5"]) >= B["m5_rate_min"],
        f">= {B['m5_rate_min']}", note=above.strip())
    add("C1", "M5A collision rate", float(r["M5A"]), float(r["M5A"]) <= B["remedy_rate_max"], f"<= {B['remedy_rate_max']}")
    add("C1", "M5C collision rate", float(r["M5C"]), float(r["M5C"]) <= B["remedy_rate_max"], f"<= {B['remedy_rate_max']}")
    add("S0", "baseline sanity: M0 collision rate (never changes the verdict)", float(r["M0"]), float(r["M0"]) <= B["m0_rate_max"],
        f"<= {B['m0_rate_max']}", core=False, disc=False)
    enough = s.get("n_with_episode", 0) >= B["min_collision_runs"]
    near_def = "near-definitional: descriptive, not evidence for the mechanism"
    if enough:
        add("C2", "source amplification, median over collision runs [m]", s["src_excess_median"], _in(s["src_excess_median"], B["src_excess_median"]),
            f"in {B['src_excess_median']} (orig 2.1)", note=near_def, disc=False)
        add("C2", "share of collision runs with amplification >= 1.0 m", s["src_excess_ge1_share"], s["src_excess_ge1_share"] >= B["src_excess_min_share"],
            f">= {B['src_excess_min_share']} (orig 20/20)", note=near_def, disc=False)
        add("C3", "angle silent-partner at the pushed robot, median over collision segments [deg]", s.get("angle_median", nan),
            s.get("angle_median", nan) >= B["angle_median_min"], f">= {B['angle_median_min']} (orig 163)", note=near_def, disc=False)
        add("C3", "share of collision segments with angle > 90 deg", s.get("angle_share_gt90", nan),
            s.get("angle_share_gt90", nan) >= B["angle_share_gt90_min"], f">= {B['angle_share_gt90_min']}", note=near_def, disc=False)
        add("C4", "pushed robot unsolvable in the 0.5 s before contact (share of collision runs)", s["pusher_infeasible_share"],
            s["pusher_infeasible_share"] >= B["pusher_infeasible_min"], f">= {B['pusher_infeasible_min']} (orig 20/20)",
            note="near-definitional: a violated d_safe row can only happen at an unsolvable tick", disc=False)
        se = s.get("same_event", {})
        f5, f0 = se.get("M5", {}).get("infeasible_frac_median", nan), se.get("M0", {}).get("infeasible_frac_median", nan)
        fa, fc = se.get("M5A", {}).get("infeasible_frac_median", nan), se.get("M5C", {}).get("infeasible_frac_median", nan)
        ok = (f5 >= B["same_event_inf_min"] and fa >= B["same_event_inf_min"] and fc >= B["same_event_inf_min"]
              and abs(fa - f5) <= B["same_event_inf_diff_max"] and abs(fc - f5) <= B["same_event_inf_diff_max"]
              and f0 <= B["same_event_m0_max"])
        add("C4", "same event, pushed robot unsolvable share: M5 / M5A / M5C / M0", [f5, fa, fc, f0], ok,
            f"M5, M5A, M5C >= {B['same_event_inf_min']} and within {B['same_event_inf_diff_max']} of M5; M0 <= {B['same_event_m0_max']} (orig 0.61/0.63/0.63/0)",
            note="the discriminating part: unsolvable but no collision under the remedies")
        d = s.get("dose", {})
        add("C5", "collision share of segments by source max age: >=0.6 s / <0.5 s", [d.get("share_hi", nan), d.get("share_lo", nan)],
            d.get("share_hi", nan) >= B["dose_hi_min"] and d.get("share_lo", nan) <= B["dose_lo_max"],
            f">= {B['dose_hi_min']} and <= {B['dose_lo_max']} (orig 0.17 / 0.006)", core=False, note="cut points were chosen post hoc in the original")
        add("C7", "silent robot still silent or ended <= 0.1 s before contact", s["silent_share"], s["silent_share"] >= B["silent_share_min"],
            f">= {B['silent_share_min']} (orig 52/53 segments)", core=False, disc=False)
        add("C7", "pushed robot itself not silent", s["pushed_not_silent_share"], s["pushed_not_silent_share"] >= B["pusher_not_silent_min"],
            f">= {B['pusher_not_silent_min']} (orig 0/53 segments silent; E10 counts runs)", core=False, disc=False)
        add("C7", "command toward the partner: share > 0 / median [m/s]", [s["u_close_pos_share"], s["u_close_median"]],
            s["u_close_pos_share"] >= B["u_close_pos_min"] and _in(s["u_close_median"], B["u_close_median"]),
            f">= {B['u_close_pos_min']} and median in {B['u_close_median']} (orig 20/20, +1.22)", core=False, disc=False)
        add("C7", "collision runs with a push episode on the colliding pair", s["push_episode_share"], s["push_episode_share"] >= B["push_episode_min"],
            f">= {B['push_episode_min']}", core=False, disc=False)
    else:
        add("C2-C4", "mechanism items", None, None, f"needs >= {B['min_collision_runs']} M5 collision runs with a push episode",
            note=f"uninformative: only {s.get('n_with_episode', 0)}")
    # C6: variants. Every mismatch is listed by name (it must be stated in the paper text, plan section 9).
    v = variants
    match = {a: bool(v.loc[a, "match"]) for a in PREDICT if a in v.index}
    others = [a for a in PREDICT if a not in STRUCTURAL and a in match]
    struct_ok = sum(match.get(a, False) for a in STRUCTURAL)
    other_ok = sum(match[a] for a in others)
    mismatched = [dict(variant=a, predicted=PREDICT[a], observed_class=str(v.loc[a, "class"]), rate=float(v.loc[a, "rate"]))
                  for a, m in match.items() if not m]
    caps = [a for a in R10.CAP_ARMS if a in v.index]
    inv = max([float(v.loc[caps[k], "rate"] - v.loc[caps[k + 1], "rate"]) for k in range(len(caps) - 1)] + [0.0])
    names = lambda lst: ", ".join(f"{m['variant']} (predicted {m['predicted']}, got {m['observed_class']}, rate {m['rate']:.2f})" for m in lst) or "none"  # noqa: E731
    add("C6", f"structural variants as predicted ({', '.join(STRUCTURAL)})", struct_ok, struct_ok == len(STRUCTURAL), f"{len(STRUCTURAL)} of {len(STRUCTURAL)}",
        note="mismatches: " + names([m for m in mismatched if m["variant"] in STRUCTURAL]))
    add("C6", "other variants as predicted", other_ok, other_ok >= MIN_OTHER_MATCH, f">= {MIN_OTHER_MATCH} of {len(others)}",
        note="mismatches: " + names([m for m in mismatched if m["variant"] not in STRUCTURAL]))
    add("C6", "cap ordering: largest decrease when the cap is loosened", inv, inv <= B["cap_inversion_max"], f"<= {B['cap_inversion_max']}")
    core = [it for it in items if it["core"]]
    grp = {}
    for it in core:
        grp[it["group"]] = grp.get(it["group"], True) and bool(it["passed"])
    c1 = grp.get("C1", False)
    mech_ok = enough and all(grp.get(g, False) for g in ("C2", "C3", "C4"))
    if not valid:
        verdict = "invalid"
    elif not c1 or struct_ok < MIN_STRUCT_PARTLY:
        verdict = "inconsistent"
    elif mech_ok and grp.get("C6", False):
        verdict = "consistent"
    else:
        verdict = "partly_consistent"
    failed_secondary = [f"{it['group']}: {it['item']}" for it in items if not it["core"] and it["passed"] is False]
    return dict(items=items, groups=grp, verdict=verdict, mechanism_informative=bool(enough), failed_secondary=failed_secondary,
                mismatched_variants=mismatched, discriminating_groups=["C1 (M5, M5A, M5C)", "C4 (same event)", "C6"])


# -------------------------------------------------------------------------------------------- validity
def validity(runs: pd.DataFrame, trace_dir: Path, smoke: bool) -> dict:
    """The batch is a judgement only if all of this holds (docs/e10-plan.md section 7)."""
    prob = []
    if not smoke:
        seeds = list(range(R10.SEED0, R10.SEED0 + R10.N_SEEDS))
        want = {(c, a, s) for s in seeds for c, ar in R10.CELL_ARMS.items() for a in ar}
        got = list(zip(runs.cell.astype(str), runs.arm.astype(str), runs.seed.astype(int)))
        if len(got) != len(set(got)):
            prob.append("duplicate (cell, arm, seed)")
        if set(got) != want:
            prob.append(f"run set differs from the plan: {len(want - set(got))} missing, {len(set(got) - want)} extra")
        for c in ("code_sha", "plan_sha", "analysis_sha", "python", "numpy", "scipy", "quadprog", "qpsolvers", "solver"):
            if c not in runs:
                prob.append(f"column {c} missing")
            elif runs[c].nunique() != 1:
                prob.append(f"column {c} has {runs[c].nunique()} values")
        if "solver" in runs and "quadprog" not in set(runs.solver):
            prob.append("solver is not quadprog")
        if "code_dirty" in runs and runs.code_dirty.astype(bool).any():
            prob.append("rows with code_dirty")
        for c, f in (("plan_sha", "docs/e10-plan.md"), ("analysis_sha", "experiments/e10_analyze.py")):
            if c in runs and runs[c].iloc[0] != R10._file_sha(f):
                prob.append(f"{f} changed after the run (hash differs from the rows)")
    for c in ("min_dist", "n_solves", "n_infeasible"):
        if not np.isfinite(runs[c]).all():
            prob.append(f"non-finite {c}")
    # the trace of every traced run must match its row: one tick per solve, unsolvable ticks = n_infeasible
    bad = 0
    for r in runs[runs.traced.astype(bool)].itertuples():
        f = Path(trace_dir) / f"{r.cell}_{r.arm}_s{r.seed}.npz"
        if not f.exists():
            prob.append(f"missing trace {f.name}")
            continue
        z = np.load(f)
        if len(z["tk_i"]) != r.n_solves or int(z["tk_infeasible"].sum()) != r.n_infeasible:
            bad += 1
    if bad:
        prob.append(f"{bad} traces disagree with their row (ticks vs n_solves, unsolvable ticks vs n_infeasible)")
    return dict(valid=not prob, problems=prob)


# ------------------------------------------------------------------------------------------------ report
def _md_table(df: pd.DataFrame, fmt: dict | None = None) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, [df.index.name or ""] + cols)) + " |", "|" + "---|" * (len(cols) + 1)]
    for idx, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append(f"{v:.3f}" if isinstance(v, (float, np.floating)) else str(v))
        out.append("| " + " | ".join([str(idx)] + cells) + " |")
    return "\n".join(out)


def report(res: dict, label: str) -> str:
    L = [f"# E10 analysis ({label})", ""]
    L.append(f"validity: {'ok' if res['validity']['valid'] else 'PROBLEMS'} {res['validity']['problems']}")
    if "evaluation" in res:
        ev = res["evaluation"]
        if ev["verdict"] == "invalid":
            L += ["", "## Verdict: INVALID. The batch failed validity; there is no judgement. The tables below are descriptive only.", ""]
        else:
            L += ["", f"## Verdict: {ev['verdict']}  (mechanism informative: {ev['mechanism_informative']})",
                  "", "This is a same-code, same-scenario, new-seed consistency check against the lost ROS 2 analysis, not an independent "
                  "reproduction and not a new prediction test. Only C1 (M5, M5A, M5C), C4 (same event) and C6 discriminate; "
                  "C2, C3 and the unsolvable share of C4 are near-definitional (descriptive).", ""]
            L.append("| group | item | observed | expected | pass |")
            L.append("|---|---|---|---|---|")
            for it in ev["items"]:
                o = it["observed"]
                o = ("[" + ", ".join(f"{x:.3f}" for x in o) + "]") if isinstance(o, list) else (f"{o:.3f}" if isinstance(o, float) else str(o))
                tag = ("" if it["core"] else " (secondary)") + ("" if it["discriminating"] else " [near-definitional]")
                L.append(f"| {it['group']}{tag} | {it['item']} | {o} | {it['expected']} | {it['passed']} {it['note']} |")
            if ev["mismatched_variants"]:
                L.append("\nVariants NOT as predicted (each must be stated, and the matching sentence of the paper removed or changed to "
                         "'does not hold in simulation'): " + "; ".join(
                             f"{m['variant']} predicted {m['predicted']}, got {m['observed_class']} (rate {m['rate']:.2f})" for m in ev["mismatched_variants"]))
            if ev["failed_secondary"]:
                L.append("\nSecondary items that failed (must be stated in the text): " + "; ".join(ev["failed_secondary"]))
    for name, t in res["tables"].items():
        L += ["", f"## {name}", "", _md_table(t) if isinstance(t, pd.DataFrame) else str(t)]
    L += ["", "## summary numbers", "", "```", json.dumps(res["summary"], indent=1, default=float), "```"]
    return "\n".join(L) + "\n"


def run_analysis(runs_dir: Path, smoke: bool = False) -> dict:
    runs_dir = Path(runs_dir)
    runs = pd.read_csv(runs_dir / "runs.csv")
    trace_dir = runs_dir / "trace"
    res = dict(validity=validity(runs, trace_dir, smoke), tables={}, smoke=smoke)
    amr = "amr-rendezvous"
    vt = variant_table(runs, amr)
    res["tables"]["collision rate by arm (amr-rendezvous, body contact)"] = vt
    mech = mechanism(runs, trace_dir, amr)
    n_m5 = int(((runs.cell == amr) & (runs.arm == "M5")).sum())
    s = summarize(mech, n_m5)
    res["summary"], res["mech"] = s, mech
    res["evaluation"] = evaluate(rates_table(runs, amr), vt, s, valid=res["validity"]["valid"])
    if len(mech["same_event"]):
        res["tables"]["same pair, same window, other arms (worst push episode of each M5 run)"] = mech["same_event"].groupby("arm").agg(
            n=("seed", "size"), depth_median=("depth", "median"), depth_min=("depth", "min"), max_A_median=("max_A", "median"),
            infeasible_frac_median=("infeasible_frac", "median"), max_viol_base_median=("max_viol_base", "median"))
    if len(mech["windows"]):
        w = mech["windows"].merge(mech["anatomy"][["seed", "pushed"]], on="seed")
        res["tables"]["last 2 s before first contact, pushed (p) and hit (q) robot, median over M5 collision runs"] = w.drop(columns=["seed", "pushed"]).groupby("offset").median()
    # drone: the same tables, descriptive only (no criteria; thresholds scaled by d_safe and v_max)
    dr = "drone-rendezvous"
    if (runs.cell == dr).any():
        res["tables"]["collision rate by arm (drone-rendezvous; 'collided' = body contact 0.14 m)"] = rates_table(runs, dr)
        res["tables"]["below 0.83 d_safe by arm (drone-rendezvous)"] = runs[runs.cell == dr].groupby("arm").below_083.agg(["mean", "size"])
        if all(((runs.cell == dr) & (runs.arm == a)).any() for a in ("M5",)) and (trace_dir.exists()):
            try:
                md = mechanism(runs, trace_dir, dr)
                res["drone_summary"] = summarize(md, int(((runs.cell == dr) & (runs.arm == "M5")).sum()))
                res["drone_summary"]["note"] = ("descriptive only; push threshold scaled by d_safe*v_max, dose bins 0.5/0.6 s NOT converted "
                                                "to the drone's T_c (a_max 0.04 s): do not quote against the warehouse numbers")
            except FileNotFoundError:
                res["drone_summary"] = {}
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default=str(ROOT / "results" / "e10"))
    ap.add_argument("--smoke", action="store_true", help="try-out seeds: not a judgement, no plan / seed validity")
    a = ap.parse_args(argv)
    out = Path(a.runs_dir)
    res = run_analysis(out, a.smoke)
    label = "SMOKE on try-out seeds: not a judgement" if a.smoke else "real seeds"
    txt = report(res, label)
    (out / ("analysis_smoke.md" if a.smoke else "analysis.md")).write_text(txt)
    res["mech"]["episodes"].to_csv(out / "episodes_M5.csv", index=False)
    res["mech"]["anatomy"].to_csv(out / "anatomy_M5.csv", index=False)
    (out / ("analysis_smoke.json" if a.smoke else "analysis.json")).write_text(json.dumps(
        dict(validity=res["validity"], verdict=res["evaluation"]["verdict"], evaluation=res["evaluation"], summary=res["summary"],
             drone_summary=res.get("drone_summary", {})), indent=1, default=float))
    print(txt)
    return 0 if res["validity"]["valid"] else 2


if __name__ == "__main__":
    sys.exit(main())
