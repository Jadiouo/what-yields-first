"""E7 / E7b mechanism analysis (EXPLORATORY, post hoc): why does M5 collide when the outage injection is ON
(20/30) but not when it is OFF (0/30), and why does M0 not collide when it is ON (0/30)?

Nothing here is a registered test. Every number is descriptive, from the 30 seeds 95000-95029 of E7/E7b.

Where the data come from
------------------------
The L2 runs of E7 / E7b keep, per robot, ``state`` (true position + held command at every tick), ``tick``
(command, time), ``use`` (one row per neighbour message the controller USED at a tick: sender, seq, stamp)
and ``recv``/``pub``. They do NOT keep: the QP rows, the margins, the slack, or whether the hard QP was
infeasible at a given tick (only the run total ``solver_infeasible``), nor the a_ji_rep numbers on the wire.

All of these can be REBUILT, because the controller is a deterministic function of its inputs and the inputs
are in the log:
  * neighbour j's position/command in the message of stamp s = j's own ``state`` row at time s
    (the node publishes and computes at the same ``actual``);
  * the age report a_ji_rep inside j's message with seq n = ages that j used at ITS compute n-1, i.e. j's
    ``tick`` n-1 time minus the stamps in j's ``use`` rows of tick n-1 (None when j did not use i then);
  * the outage table is a pure function of (seed, mean, frac) (mrdc_ros.common.outage_table).
``replay`` feeds those inputs to a fresh controller (same factory as the node) and checks that the recomputed
command equals the logged one (``err_u`` in the output; if it is not ~1e-9 the reconstruction is wrong).

Subcommands (run on the second machine, single process; the exact commands are in the original, undistributed ROS 2 log analysis)
  replay   --runs DIR [--arms ...] --out DIR   per-run tick / pair tables  (npz)
  analyze  --tables DIR  --out DIR             collision pairs, windows, per-arm comparison (CSV + text)
  cf       --out DIR                           counterfactual re-runs in the L0 simulator (opt-in)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "ros2_ws" / "src" / "mrdc_ros"))

NS = 1e9
R_BODY = 0.54  # collision <=> centre distance < 2 r_body = 1.08 m (E6 definition)
D_COL = 2 * R_BODY


# --------------------------------------------------------------------------------------------- loading
class RunLog:
    """One L2 run: config, per-robot logs, outage table and the true trajectories."""

    def __init__(self, path: Path, outage_frac_for_table: float | None = None):
        import e0_analyze as e0
        from mrdc_ros.common import Config, outage_table

        self.path = Path(path)
        run = e0.load_run(self.path)
        self.cfg = Config.load(self.path / "config.json")
        self.robots = run["robots"]
        self.ids = sorted(self.robots)
        self.t0 = float(self.cfg.t0_ns)
        # The outage table depends only on (seed, n, mean, frac). For a run with injection OFF we still build
        # the table the ON run of the same seed used (frac 0.02), to ask "where would the outages have been?".
        c = self.cfg
        if outage_frac_for_table is not None and c.outage_frac <= 0:
            from dataclasses import replace

            c = replace(c, outage_frac=outage_frac_for_table)
        self.outage = outage_table(c)
        self.injected = self.cfg.outage_frac > 0

    def state(self, i):
        return self.robots[i]["state"]

    def true_pos(self, j: int, t_ns) -> np.ndarray:
        """True position of robot j at time(s) t_ns (ZOH, piecewise linear), shape (..., 2)."""
        S = self.state(j)
        t_ns = np.asarray(t_ns, float)
        k = np.clip(np.searchsorted(S[:, 0], t_ns, side="right") - 1, 0, None)
        return S[k, 1:3] + S[k, 3:5] * ((t_ns - S[k, 0]) / NS)[..., None]

    def in_outage(self, i: int, t_s) -> np.ndarray:
        """Robot i is in an outage at time(s) t_s [s since t0] (table; independent of the injection flag)."""
        st, en = self.outage[i]
        t_s = np.asarray(t_s, float)
        k = np.searchsorted(st, t_s, side="right") - 1
        ok = k >= 0
        return ok & (t_s < en[np.clip(k, 0, None)]) if len(st) else np.zeros(t_s.shape, bool)

    def fine_positions(self, dt: float = 0.001):
        """(times_ns (S,), pos (S, N, 2)) on a 1 ms grid, same convention as e7_ros_run.fine_states."""
        H = self.cfg.duration
        times = self.t0 + np.arange(int(round(H / dt)) + 1) * (dt * NS)
        pos = np.stack([self.true_pos(i, times) for i in self.ids], 1)
        return times, pos


# ------------------------------------------------------------------------------------------------ replay
PAIR_COLS = ("i", "k", "j", "t", "A", "a_rep", "rad", "d_bel", "d_true", "h_infl", "viol_infl", "viol_base",
             "out_i", "out_j", "seq")
TICK_COLS = ("i", "k", "t", "ulx", "uly", "unx", "uny", "urx", "ury", "infeasible", "n_nbr", "out_i")


class Rebuild:
    """Controller inputs of every (robot, tick) of one L2 run, rebuilt from the logs (see the module docstring)."""

    def __init__(self, L: RunLog):
        from mrdc_ros.common import build_controller, build_scenario

        self.L = L
        cfg = L.cfg
        sc = build_scenario(cfg)
        self.ctrls = {i: build_controller(cfg, sc, i) for i in L.ids}
        self.reports = cfg.mitigation == "M5"
        # stamps used at (robot, tick); state row index by time
        self.used = {}
        for i in L.ids:
            U = L.robots[i]["use"]
            d = {}
            for k, j, seq, stamp in zip(U[:, 0].astype(int), U[:, 1].astype(int), U[:, 2].astype(int), U[:, 3]):
                d.setdefault(k, []).append((j, seq, stamp))
            self.used[i] = d
        self.row_of = {j: {float(t): r for r, t in enumerate(L.state(j)[:, 0])} for j in L.ids}

    def report_of(self, j: int, seq: int):
        """(t_rep_ns, {r: age}) that robot j put into its message number seq (None = a plain 8-field message)."""
        if not self.reports or seq <= 0:
            return None
        kk = seq - 1  # the compute before the publish of seq
        T = self.L.robots[j]["tick"]
        if kk >= len(T):
            return None
        act, t0 = T[kk, 2], self.L.t0
        t = (act - t0) / NS
        return act, {r: t - (st - t0) / NS for r, _, st in self.used[j].get(kk, [])}

    def inputs(self, i: int, k: int):
        """-> (t, pos, msgs, seqs) of robot i's compute number k: exactly what the node passed to the controller."""
        from mrdc.messages import NeighborMsg

        L, t0 = self.L, self.L.t0
        act = L.robots[i]["tick"][k, 2]
        t = (act - t0) / NS
        pos = L.state(i)[k + 1, 1:3].copy()
        msgs, seqs = [], []
        for j, seq, stamp in self.used[i].get(k, []):
            rj = self.row_of[j].get(float(stamp))
            Sj = L.state(j)
            if rj is None:  # start-up hello (stamp before t0): the initial state, at rest
                pj, uj = Sj[0, 1:3], np.zeros(2)
            else:
                pj, uj = Sj[rj, 1:3], (Sj[rj - 1, 3:5] if rj >= 1 else np.zeros(2))
            rep = self.report_of(j, seq)
            kw = {}
            if rep is not None:
                kw = dict(t_rep=(rep[0] - t0) / NS, a_ji_rep=rep[1].get(i))
            msgs.append(NeighborMsg(j, np.array(pj, float), np.array(uj, float), (stamp - t0) / NS, **kw))
            seqs.append(seq)
        return t, pos, msgs, seqs


def replay_run(path: Path, outage_frac_for_table: float | None = 0.02):
    """Rebuild every controller call of one run -> (tick table, pair table, summary dict)."""
    from mrdc.controllers.cbf import Prepared

    L = RunLog(path, outage_frac_for_table)
    RB = Rebuild(L)
    ticks, pairs = [], []
    maxerr = 0.0
    for i in L.ids:
        ctrl, S, T = RB.ctrls[i], L.state(i), L.robots[i]["tick"]
        for k in range(len(T)):
            act = T[k, 2]
            t, pos, msgs, meta = RB.inputs(i, k)
            before = ctrl.stats.n_infeasible
            u_nom = np.asarray(ctrl.nominal.compute(i, pos, msgs, t), float)
            prep = ctrl.mitigation.prepare(pos, msgs, t, ctrl.d_safe)
            G, b = ctrl._constraints(pos, prep)
            base = Prepared(prep.positions, np.full(len(msgs), ctrl.d_safe))
            Gb, bb = ctrl._constraints(pos, base)
            u_re = np.asarray(ctrl.compute(i, pos, msgs, t), float)
            infeas = ctrl.stats.n_infeasible - before
            u_log = T[k, 7:9]
            maxerr = max(maxerr, float(np.abs(u_re - u_log).max()))
            vi = np.maximum(G @ u_log - b, 0.0) if len(b) else np.zeros(0)
            vb = np.maximum(Gb @ u_log - bb, 0.0) if len(bb) else np.zeros(0)
            out_i = bool(L.in_outage(i, t))
            ticks.append((i, k, t, *u_log, *u_nom, *u_re, infeas, len(msgs), out_i))
            for m_idx, m in enumerate(msgs):
                d_bel = float(np.linalg.norm(pos - m.state))
                pt = L.true_pos(m.id, act)
                pairs.append((i, k, m.id, t, t - m.stamp, np.nan if m.a_ji_rep is None else m.a_ji_rep,
                              prep.d_safe[m_idx], d_bel, float(np.linalg.norm(S[k + 1, 1:3] - pt)),
                              d_bel**2 - prep.d_safe[m_idx] ** 2, vi[m_idx], vb[m_idx],
                              out_i, bool(L.in_outage(m.id, t)), meta[m_idx]))
    tk = np.array(ticks, float)
    pr = np.array(pairs, float)
    summ = dict(max_err_u=maxerr, n_ticks=len(tk), n_infeasible_rebuilt=int(tk[:, TICK_COLS.index("infeasible")].sum()),
                n_infeasible_logged=int(sum(L.robots[i]["solver_infeasible"][0] for i in L.ids)))
    return tk, pr, summ


def cmd_replay(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    root = Path(a.runs)
    names = sorted(p.name for p in root.iterdir() if p.is_dir() and not p.name.endswith(tuple(f"__bad{k}" for k in range(9))))
    arms = a.arms.split(",") if a.arms else None
    seeds = set(map(int, a.seeds.split(","))) if a.seeds else None
    for nm in names:
        seed, arm = int(nm[1:6]), nm[7:]
        if (arms and arm not in arms) or (seeds and seed not in seeds):
            continue
        f = out / f"{a.tag}_{nm}.npz"
        if f.exists():
            continue
        t = time.time()
        tk, pr, summ = replay_run(root / nm)
        np.savez_compressed(f, ticks=tk, pairs=pr, summary=json.dumps(summ))
        print(f"{a.tag} {nm} {time.time() - t:.0f}s err_u={summ['max_err_u']:.2e} "
              f"infeasible rebuilt/logged={summ['n_infeasible_rebuilt']}/{summ['n_infeasible_logged']}", flush=True)



# ---------------------------------------------------------------------------------------------- analysis
A_MAX = 0.1  # M5's A_max = 2 T_c: a message older than this is "stale" (rule 2 of M5, a_eff = a_rep + A)
W_RECENT = 1.0  # "recently in an outage" = in one, or one ended at most this many seconds ago


def flagged(L: RunLog, i: int, tgrid, w: float = W_RECENT) -> np.ndarray:
    """True where robot i is in an outage or one ended <= w s ago (table times, seconds since t0)."""
    st, en = L.outage[i]
    f = np.zeros(len(tgrid), bool)
    for s, e in zip(st, en):
        f |= (tgrid >= s) & (tgrid < e + w)
    return f


def since_last_end(L: RunLog, i: int, t: float):
    """(in_outage, seconds since the last outage END of robot i before t; nan if none)."""
    st, en = L.outage[i]
    inside = bool(((st <= t) & (t < en)).any())
    done = en[en <= t]
    return inside, (t - done.max() if len(done) else np.nan)


def pair_series(L: RunLog):
    """times_s (S,), pair index lists, distances (S, P) on the 1 ms grid."""
    times, pos = L.fine_positions(0.001)
    iu, ju = np.triu_indices(pos.shape[1], 1)
    D = np.linalg.norm(pos[:, iu] - pos[:, ju], axis=-1)
    return (times - L.t0) / NS, iu, ju, D


def run_row(L: RunLog, arm: str, tag: str, seed: int, tk, pr) -> dict:
    """One row of runs.csv: outcome, colliding pair, outage context of the pair, infeasibility accounting."""
    ts, iu, ju, D = pair_series(L)
    dmin_t = D.min(axis=1)
    coll = bool(dmin_t.min() < D_COL - 1e-9)
    s_ref = int(np.flatnonzero(dmin_t < D_COL - 1e-9)[0]) if coll else int(dmin_t.argmin())
    p = int(D[s_ref].argmin())
    a, b, t_ref = int(iu[p]), int(ju[p]), float(ts[s_ref])
    grid = np.arange(0.0, L.cfg.duration, 0.01)
    fa, fb = flagged(L, a, grid), flagged(L, b, grid)
    ina, ea = since_last_end(L, a, t_ref)
    inb, eb = since_last_end(L, b, t_ref)
    fall = np.any([flagged(L, i, grid) for i in L.ids], axis=0)
    infe = tk[:, TICK_COLS.index("infeasible")] > 0
    # ticks where the chosen command violates the ORIGINAL d_safe row (believed positions) by more than 1e-9
    vb = pr[:, PAIR_COLS.index("viol_base")]
    keyt = pr[:, PAIR_COLS.index("i")] * 100000 + pr[:, PAIR_COLS.index("k")]
    stale = pr[:, PAIR_COLS.index("A")] > A_MAX
    tick_key = tk[:, 0] * 100000 + tk[:, 1]
    bad_keys = np.unique(keyt[vb > 1e-9])
    stale_keys = np.unique(keyt[stale])
    strong_keys = np.unique(keyt[(pr[:, PAIR_COLS.index("rad")] - 1.3) > EXCESS_BIG])
    fresh = pr[:, PAIR_COLS.index("A")] <= A_MAX
    push_keys = np.unique(keyt[fresh & (vb > PUSH_VIOL)])
    return dict(cond=tag, seed=seed, arm=arm, collided=coll, min_dist=float(dmin_t.min()), t_ref=t_ref, a=a, b=b,
                d_ref=float(D[s_ref, p]), in_a=ina, in_b=inb, since_end_a=ea, since_end_b=eb,
                recent_pair=bool(ina or inb or (ea <= W_RECENT) or (eb <= W_RECENT)),
                recent_any_at_ref=bool(fall[min(int(t_ref / 0.01), len(grid) - 1)]),
                null_pair=float((fa | fb).mean()), null_any=float(fall.mean()),
                n_ticks=len(tk), n_infeasible=int(infe.sum()),
                n_stale_ticks=len(stale_keys),
                n_infeasible_stale=int(np.isin(tick_key[infe], stale_keys).sum()),
                n_infeasible_fresh=int((~np.isin(tick_key[infe], stale_keys)).sum()),
                n_basebad_ticks=len(bad_keys), n_basebad_stale=int(np.isin(bad_keys, stale_keys).sum()),
                n_strong_ticks=len(strong_keys), n_push_ticks=len(push_keys),
                n_push_with_strong=int(np.isin(push_keys, strong_keys).sum()),
                n_push_without_strong=int((~np.isin(push_keys, strong_keys)).sum()),
                max_viol_base=float(vb.max()) if len(vb) else 0.0)


def iter_tables(tdir: Path, runs_dirs: dict):
    for f in sorted(Path(tdir).glob("*.npz")):
        tag, nm = f.stem.split("_", 1)
        seed, arm = int(nm[1:6]), nm[7:]
        z = np.load(f)
        yield tag, seed, arm, z["ticks"], z["pairs"], runs_dirs[tag] / nm


def cmd_runs(a):
    import pandas as pd

    runs_dirs = {"on": Path(a.on), "off": Path(a.off), "on2": Path(a.on2)}
    rows = []
    for tag, seed, arm, tk, pr, d in iter_tables(Path(a.tables), runs_dirs):
        L = RunLog(d, 0.02)
        rows.append(run_row(L, arm, tag, seed, tk, pr))
    df = pd.DataFrame(rows)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    df.to_csv(Path(a.out) / "runs.csv", index=False)
    c = df[(df.cond == "on") & (df.arm == "M5") & df.collided]
    print(f"\nE7 M5-on collided runs ({len(c)}): at first contact, was the colliding PAIR in/just out of an outage "
          f"(<= {W_RECENT} s)? observed {int(c.recent_pair.sum())}, expected by chance (share of run time) "
          f"{c.null_pair.sum():.1f}; was ANY robot? observed {int(c.recent_any_at_ref.sum())}, expected {c.null_any.sum():.1f}; "
          f"pair member itself in an outage at contact: {int((c.in_a | c.in_b).sum())}")
    print(df.groupby(["cond", "arm"]).agg(n=("seed", "size"), coll=("collided", "sum"),
                                          inf=("n_infeasible", "mean"), stale=("n_stale_ticks", "mean"),
                                          inf_stale=("n_infeasible_stale", "mean"),
                                          basebad=("n_basebad_ticks", "mean"),
                                          strong=("n_strong_ticks", "mean"), push=("n_push_ticks", "mean"),
                                          push_strong=("n_push_with_strong", "sum"),
                                          push_nostrong=("n_push_without_strong", "sum")).round(1).to_string())



# ------------------------------------------------------------------------------------------ anatomy
PUSH_VIOL = 0.5  # base-row violation (in barrier units) that counts as "pushed into the partner"
EXCESS_BIG = 0.3  # a row whose radius exceeds d_safe by more than this (m) is "strongly inflated"


def load_tables(tdir: Path, tag: str, seed: int, arm: str):
    import pandas as pd

    z = np.load(Path(tdir) / f"{tag}_s{seed}_{arm}.npz")
    return pd.DataFrame(z["ticks"], columns=TICK_COLS), pd.DataFrame(z["pairs"], columns=PAIR_COLS)


def anatomy_of(L: RunLog, tk, pr, t_ref: float, a: int, b: int, window: float = 1.0) -> dict:
    """What happened to robots a and b in the last ``window`` s before t_ref (first contact, or closest approach).

    The 'pusher' is whichever of the two had the larger base-row violation on the other one (the chosen command
    broke the ORIGINAL d_safe barrier of that pair by more). For that tick we list the row that dominated the
    slack solution: the neighbour with the largest violation of its (inflated) row."""
    best = None
    for x, y in ((a, b), (b, a)):
        rows = pr[(pr.i == x) & (pr.j == y) & (pr.t > t_ref - window) & (pr.t <= t_ref + 0.06)]
        if not len(rows):
            continue
        r = rows.loc[rows.viol_base.idxmax()]
        if best is None or r.viol_base > best[2].viol_base:
            best = (x, y, r)
    x, y, r = best
    k = int(r.k)
    tick = tk[(tk.i == x) & (tk.k == k)].iloc[0]
    allrows = pr[(pr.i == x) & (pr.k == k)].copy()
    allrows["excess"] = allrows.rad - 1.3
    dom = allrows.loc[allrows.viol_infl.idxmax()]
    # closing direction: true unit vector from x to y at that tick
    t_ns = L.t0 + r.t * NS
    dvec = L.true_pos(y, t_ns) - L.true_pos(x, t_ns)
    dhat = dvec / np.linalg.norm(dvec)
    ul, un = np.array([tick.ulx, tick.uly]), np.array([tick.unx, tick.uny])
    far = pr[(pr.i == x) & (pr.k == k)]
    win = pr[(pr.i == x) & (pr.t > t_ref - window) & (pr.t <= t_ref + 0.06)]
    wt = tk[(tk.i == x) & (tk.t > t_ref - window) & (tk.t <= t_ref + 0.06)]
    return dict(pusher=x, partner=y, t_push=float(r.t), lag_to_ref=float(t_ref - r.t), infeasible=bool(tick.infeasible),
                frac_infeasible_win=float(wt.infeasible.mean()), partner_A=float(r.A), partner_rad=float(r.rad),
                partner_d_true=float(r.d_true), partner_viol_base=float(r.viol_base), partner_viol_infl=float(r.viol_infl),
                dom_j=int(dom.j), dom_is_partner=bool(int(dom.j) == y), dom_A=float(dom.A), dom_a_rep=float(dom.a_rep),
                dom_excess=float(dom.excess), dom_viol=float(dom.viol_infl), dom_out_j=bool(dom.out_j),
                n_strong_rows=int((allrows.excess > EXCESS_BIG).sum()), n_stale_rows=int((allrows.A > A_MAX).sum()),
                n_rows=len(allrows), u_close=float(ul @ dhat), un_close=float(un @ dhat),
                du_norm=float(np.linalg.norm(ul - un)), partner_asym=float(
                    r.rad - pr[(pr.i == y) & (pr.j == x)].iloc[(pr[(pr.i == y) & (pr.j == x)].t - r.t).abs().argmin()].rad))


def cmd_anatomy(a):
    import pandas as pd

    runs = pd.read_csv(Path(a.out) / "runs.csv")
    runs_dirs = {"on": Path(a.on), "off": Path(a.off), "on2": Path(a.on2)}
    rows = []
    for r in runs.itertuples():
        if r.arm != a.arm or r.cond != a.cond:
            continue
        nm = f"s{r.seed}_{r.arm}"
        L = RunLog(runs_dirs[r.cond] / nm, 0.02)
        tk, pr = load_tables(a.tables, r.cond, r.seed, r.arm)
        d = anatomy_of(L, tk, pr, r.t_ref, r.a, r.b)
        # culprit's outage context at the push tick
        j = d["dom_j"]
        ins, since = since_last_end(L, j, d["t_push"])
        st, en = L.outage[j]
        k = np.flatnonzero(st <= d["t_push"])
        dur = float(en[k[-1]] - st[k[-1]]) if len(k) else np.nan
        d.update(cond=r.cond, seed=r.seed, arm=r.arm, collided=r.collided, t_ref=r.t_ref, min_dist=r.min_dist,
                 dom_in_outage=bool(ins), dom_since_end=since, dom_outage_dur=dur)
        rows.append(d)
    df = pd.DataFrame(rows)
    df.to_csv(Path(a.out) / f"anatomy_{a.arm}.csv", index=False)
    pd.set_option("display.width", 250)
    print(df.drop(columns=["arm"]).round(3).to_string())



# ---------------------------------------------------------------------- one-step counterfactuals
class Capped:
    """Mitigation wrapper: the inflation of every row is capped, d_i <= d_safe + cap (cap = 2 v_max A_max would
    be 'M5 as if no message were ever stale')."""

    def __init__(self, inner, cap: float):
        self.inner, self.cap = inner, cap
        self.needs_report = inner.needs_report
        self.name = inner.name + "+cap"

    def prepare(self, self_state, msgs, t, d_safe):
        from mrdc.controllers.cbf import Prepared

        p = self.inner.prepare(self_state, msgs, t, d_safe)
        return Prepared(p.positions, np.minimum(p.d_safe, d_safe + self.cap), p.one_sided, p.n_rep_missing,
                        p.n_never_heard)


def variant_filters(ctrl):
    """The same nominal / parameters with one ingredient of M5-on changed (one-step what-ifs)."""
    from mrdc.controllers.cbf import M0, SafetyFilter
    from mrdc.controllers.cbf_e6 import SafetyFilterE6

    def mk(mit=None, cls=SafetyFilter, **kw):
        return cls(ctrl.nominal, ctrl.d_safe, ctrl.v_max, gamma=ctrl.gamma, mitigation=mit or ctrl.mitigation, **kw)

    cap = 2.0 * ctrl.mitigation.v_max * ctrl.mitigation.a_max if hasattr(ctrl.mitigation, "v_max") else 0.3
    return {
        "actual (M5 slack)": mk(),
        "cap margin at normal size": mk(Capped(ctrl.mitigation, cap)),
        "M0 margin (d_safe only)": mk(M0()),
        "layered (M5A)": mk(cls=SafetyFilterE6, fallback="layered"),
        "stop (M5C)": mk(cls=SafetyFilterE6, fallback="stop"),
    }


def cmd_onestep(a):
    """At each run's worst push tick (from anatomy_M5.csv), re-solve the same QP with one ingredient changed."""
    import pandas as pd
    from mrdc.controllers.cbf import Prepared

    an = pd.read_csv(Path(a.out) / "anatomy_M5.csv")
    runs_dirs = {"on": Path(a.on), "off": Path(a.off), "on2": Path(a.on2)}
    rows = []
    for r in an.itertuples():
        L = RunLog(runs_dirs[r.cond] / f"s{r.seed}_M5", 0.02)
        RB = Rebuild(L)
        x, y = int(r.pusher), int(r.partner)
        T = L.robots[x]["tick"]
        k = int(np.argmin(np.abs((T[:, 2] - L.t0) / NS - r.t_push)))
        t, pos, msgs, _ = RB.inputs(x, k)
        pj = next(m.state for m in msgs if m.id == y)
        dhat = (L.true_pos(y, T[k, 2]) - pos)
        dhat = dhat / np.linalg.norm(dhat)
        base = RB.ctrls[x]
        out = dict(cond=r.cond, seed=r.seed, collided=r.collided, t_push=t, min_dist=r.min_dist)
        for name, f in variant_filters(base).items():
            u = f.compute(x, pos, msgs, t)
            prep = f.mitigation.prepare(pos, msgs, t, f.d_safe)
            Gb, bb = f._constraints(pos, Prepared(prep.positions, np.full(len(msgs), f.d_safe)))
            iy = [m.id for m in msgs].index(y)
            out[f"{name}|close"] = float(u @ dhat)
            out[f"{name}|viol_partner"] = float(max(Gb[iy] @ u - bb[iy], 0.0))
            out[f"{name}|infeasible"] = bool(f.stats.n_infeasible)
        # also: drop the stale rows altogether (is the QP then feasible, and where does it push?)
        fresh = [m for m in msgs if t - m.stamp <= A_MAX]
        f = variant_filters(base)["actual (M5 slack)"]
        u = f.compute(x, pos, fresh, t)
        out["no stale rows|close"] = float(u @ dhat)
        out["no stale rows|infeasible"] = bool(f.stats.n_infeasible)
        rows.append(out)
    df = pd.DataFrame(rows)
    df.to_csv(Path(a.out) / "onestep.csv", index=False)
    names = sorted({c.split("|")[0] for c in df.columns if "|" in c}, key=lambda n: list(df.columns).index(
        next(c for c in df.columns if c.startswith(n + "|"))))
    print(f"one-step what-ifs at the worst push tick of {len(df)} M5-on runs "
          f"({int(df.collided.sum())} collided); closing = command component toward the partner [m/s]")
    for n in names:
        g = df[df.collided]
        line = f"{n:28s}"
        for lab, d in (("collided", df[df.collided]), ("not", df[~df.collided])):
            line += (f"  {lab}: close median {d[n + '|close'].median():6.2f}  (range {d[n + '|close'].min():5.2f}.."
                     f"{d[n + '|close'].max():5.2f})")
            if n + "|viol_partner" in df:
                line += f"  viol_partner median {d[n + '|viol_partner'].median():5.2f}"
            line += f"  infeasible {int(d[n + '|infeasible'].sum())}/{len(d)}"
        print(line)



# ------------------------------------------------------------------------------------------- episodes
GAP = 0.3  # ticks of one (pusher, partner) pair closer together than this belong to one push episode


def _d_near(pr, x: int, y: int, t: float) -> float:
    """True distance x-y at the logged tick of x nearest to t."""
    a = pr[(pr.i == x) & (pr.j == y)]
    return float(a.iloc[(a.t - t).abs().argmin()].d_true) if len(a) else np.nan


def _angle(L: RunLog, x: int, j: int, y: int, t: float) -> float:
    """Angle [deg] at robot x between the direction to j (the stale source) and to y (the partner), true positions."""
    t_ns = L.t0 + t * NS
    px, pj, py = L.true_pos(x, t_ns), L.true_pos(j, t_ns), L.true_pos(y, t_ns)
    u, v = pj - px, py - px
    return float(np.degrees(np.arccos(np.clip(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)), -1, 1))))


def _auc(score: np.ndarray, label: np.ndarray) -> float:
    """P(score of a random positive > score of a random negative), ties count 1/2."""
    pos, neg = score[label], score[~label]
    return float(((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg)))


def _sym_gap(pr, x: int, j: int, t: float) -> float:
    """rad(x about j) - rad(j about x) at the tick of j nearest to t: the margin the two ends of a row disagree by."""
    a = pr[(pr.i == x) & (pr.j == j)]
    b = pr[(pr.i == j) & (pr.j == x)]
    if not len(a) or not len(b):
        return np.nan
    ra = a.iloc[(a.t - t).abs().argmin()].rad
    rb = b.iloc[(b.t - t).abs().argmin()].rad
    return float(ra - rb)


def find_episodes(L: RunLog, tk, pr, tag: str, seed: int, arm: str) -> list[dict]:
    """A push episode = consecutive ticks at which robot x, using a FRESH message of y (A_y <= A_max), chose a command
    that broke the ORIGINAL d_safe row on y by more than PUSH_VIOL (the safety filter let x approach y faster
    than the plain barrier allows). The episode's depth is the closest TRUE approach to y during it
    (collision <=> < 1.08 m). The row that dominated the slack solution is reported as the 'culprit'."""
    ev = pr[(pr.A <= A_MAX) & (pr.viol_base > PUSH_VIOL)]
    rows = []
    for (x, y), g in ev.groupby(["i", "j"]):
        g = g.sort_values("t")
        cut = np.flatnonzero(np.diff(g.t.values) > GAP) + 1
        for part in np.split(np.arange(len(g)), cut):
            e = g.iloc[part]
            worst = e.loc[e.viol_base.idxmax()]
            allr = pr[(pr.i == x) & (pr.k == worst.k)]
            oth = allr[allr.j != y]
            # the most inflated row that is NOT the partner = the stale source that pushed x (if any)
            src = oth.loc[oth.rad.idxmax()] if len(oth) else None
            j = int(src.j) if src is not None else -1
            st, en = L.outage[j] if j >= 0 else (np.array([]), np.array([]))
            ks = np.flatnonzero(st <= worst.t)
            rows.append(dict(cond=tag, seed=seed, arm=arm, pusher=int(x), partner=int(y), t0=float(e.t.min()),
                             t1=float(e.t.max()), dur=float(e.t.max() - e.t.min() + 0.05), max_viol_base=float(e.viol_base.max()),
                             depth=float(e.d_true.min()), d_bel_at_worst=float(worst.d_bel), d_true_at_worst=float(worst.d_true),
                             src=j, src_A_max=float(pr[(pr.i == x) & (pr.j == j) & (
                                 pr.t >= e.t.min() - 0.05) & (pr.t <= e.t.max() + 0.05)].A.max()) if j >= 0 else np.nan,
                             src_excess=float(src.rad - 1.3) if src is not None else np.nan,
                             src_a_rep=float(src.a_rep) if src is not None else np.nan,
                             src_outage_dur=float(en[ks[-1]] - st[ks[-1]]) if len(ks) else np.nan,
                             n_strong_rows=int(((allr.rad - 1.3) > EXCESS_BIG).sum()),
                             t_contact=float(e[e.d_true < D_COL].t.min()) if (e.d_true < D_COL).any() else np.nan,
                             t_depth=float(e.loc[e.d_true.idxmin()].t),
                             src_end=float(en[ks[-1]]) if len(ks) else np.nan,
                             src_sym_gap=_sym_gap(pr, int(x), j, worst.t) if j >= 0 else np.nan,
                             pusher_out=bool(L.in_outage(int(x), worst.t)),
                             d_at_src_end=_d_near(pr, int(x), int(y), en[ks[-1]]) if len(ks) else np.nan,
                             angle_src_partner=_angle(L, int(x), j, int(y), worst.t) if j >= 0 else np.nan,
                             collision=bool(e.d_true.min() < D_COL)))
    return rows


def cmd_episodes(a):
    import pandas as pd

    runs_dirs = {"on": Path(a.on), "off": Path(a.off), "on2": Path(a.on2)}
    rows = []
    for tag, seed, arm, tk_, pr_, d in iter_tables(Path(a.tables), runs_dirs):
        if arm != a.arm:
            continue
        L = RunLog(d, 0.02)
        tk, pr = load_tables(a.tables, tag, seed, arm)
        rows += find_episodes(L, tk, pr, tag, seed, arm)
    df = pd.DataFrame(rows)
    df.to_csv(Path(a.out) / f"episodes_{a.arm}.csv", index=False)
    pd.set_option("display.width", 250)
    for tag in sorted(set(f.stem.split("_")[0] for f in Path(a.tables).glob(f"*_{a.arm}.npz")) - set(df.cond)):
        print(f"[{tag}] {a.arm}: 0 push episodes (no tick where a fresh partner row was violated by > {PUSH_VIOL})")
    for tag, g in df.groupby("cond"):
        print(f"[{tag}] {a.arm}: {len(g)} push episodes in {g.seed.nunique()} runs; "
              f"collision episodes {int(g.collision.sum())}; runs with >=1 collision episode "
              f"{g[g.collision].seed.nunique()}")
        print("  episodes with no strongly inflated row at the worst tick:", int((g.n_strong_rows == 0).sum()),
              "| median |d_bel - d_true| at worst tick (m):", round(float((g.d_bel_at_worst - g.d_true_at_worst).abs().median()), 3))
        bins = [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 9.0]
        g = g.assign(bin=pd.cut(g.src_A_max, bins))
        print(g.groupby("bin", observed=True).agg(n=("seed", "size"), collisions=("collision", "sum"),
                                                   depth_median=("depth", "median"), depth_min=("depth", "min"),
                                                   viol_median=("max_viol_base", "median")).round(3).to_string())
        print("  episode duration vs depth: Spearman", round(float(g[["dur", "depth"]].corr("spearman").iloc[0, 1]), 3),
              "| src_A_max vs depth:", round(float(g[["src_A_max", "depth"]].corr("spearman").iloc[0, 1]), 3),
              "| src_outage_dur vs depth:", round(float(g[["src_outage_dur", "depth"]].corr("spearman").iloc[0, 1]), 3))
        c = g[g.collision]
        print(f"  collision episodes ({len(c)}): pusher itself in outage {int(c.pusher_out.sum())}; "
              f"source row = most inflated non-partner row; source outage still running at first contact "
              f"{int((c.t_contact < c.src_end).sum())}, ended 0-0.1 s before contact "
              f"{int(((c.t_contact - c.src_end) >= 0).mul((c.t_contact - c.src_end) < 0.1).sum())}, "
              f"ended >= 0.1 s before {int(((c.t_contact - c.src_end) >= 0.1).sum())}, no source {int(c.src_end.isna().sum())}")
        d13 = c[(c.t_contact - c.src_end >= 0) & (c.t_contact - c.src_end < 0.1)]
        print(f"  (d) of the {len(d13)} collision episodes with contact in the 0.1 s after the source's outage ended: "
              f"true distance at the end of that outage median {d13.d_at_src_end.median():.3f} m (contact threshold 1.08), "
              f"share already < 1.2 m: {(d13.d_at_src_end < 1.2).mean():.2f}")
        print(f"  geometry: angle at the pusher between the stale source and the partner, degrees: median "
              f"{g.angle_src_partner.median():.0f}; collision episodes {c.angle_src_partner.median():.0f}; "
              f"share > 90 deg: all {(g.angle_src_partner > 90).mean():.2f}, collision {(c.angle_src_partner > 90).mean():.2f}")
        print(f"  (c) margin disagreement of the source row, rad(x->src) - rad(src->x): median |gap| over all episodes "
              f"{g.src_sym_gap.abs().median():.3f} m, share of episodes with |gap| > 0.3 m: {(g.src_sym_gap.abs() > 0.3).mean():.2f}; "
              f"a_rep share of the source excess (1.5*a_rep/excess) median {(1.5 * g.src_a_rep / g.src_excess).median():.3f}")
        runs = pd.read_csv(Path(a.out) / "runs.csv")
        runs = runs[(runs.cond == tag) & (runs.arm == a.arm)].set_index("seed")
        per = g.groupby("seed").agg(n_ep=("depth", "size"), n_high=("src_A_max", lambda x: int((x >= 0.6).sum())),
                                    max_src_A=("src_A_max", "max"), n_coll_ep=("collision", "sum"))
        per = per.reindex(runs.index).fillna(0).assign(collided=runs.collided)
        print("  per run (collided vs not): episodes, high-dose episodes (src_A>=0.6), max src_A")
        print(per.groupby("collided").agg(runs=("n_ep", "size"), ep_mean=("n_ep", "mean"), high_mean=("n_high", "mean"),
                                         high_min=("n_high", "min"), maxA_median=("max_src_A", "median"),
                                         maxA_min=("max_src_A", "min")).round(2).to_string())
        per.to_csv(Path(a.out) / f"episodes_per_run_{tag}.csv")
        w = g.loc[g.groupby("seed").depth.idxmin()].set_index("seed")
        tab = w.join(runs[["collided", "min_dist"]], rsuffix="_run").join(per[["n_ep", "n_high"]])
        lines = ["| seed | 撞 | min_dist | 被推者→對方 | 來源 | 來源最大年齡 A | 來源斷線長度 | 最近點時來源斷線 | 高劑量段數 |",
                 "|---|---|---|---|---|---|---|---|---|"]
        for sd, r_ in tab.sort_values("min_dist").iterrows():
            ongoing = "進行中" if (r_.t_depth <= r_.src_end) else f"已結束 {r_.t_depth - r_.src_end:.2f}s"
            lines.append(f"| {sd} | {'是' if r_.collided else '否'} | {r_.min_dist:.3f} | {int(r_.pusher)}→{int(r_.partner)} | "
                         f"{int(r_.src)} | {r_.src_A_max:.2f} | {r_.src_outage_dur:.2f} | {ongoing} | {int(r_.n_high)} |")
        (Path(a.out) / f"per_run_{tag}.md").write_text("\n".join(lines) + "\n")
        for col in ("max_src_A", "n_high", "n_ep"):
            print(f"  run-level AUC of {col} for 'collided' (Mann-Whitney, n={int(per.collided.sum())}/"
                  f"{int((~per.collided.astype(bool)).sum())}): {_auc(per[col].values, per.collided.values.astype(bool)):.2f}")


# ------------------------------------------------------------------------- same event in other arms
def cmd_arms(a):
    """For every M5-on push episode (pusher x, partner y, time window), what did the OTHER arms do to the same
    pair in the same window? (Same seed => same initial state, same outage table; trajectories drift apart only
    once the controllers differ.)"""
    import pandas as pd

    ep = pd.read_csv(Path(a.out) / "episodes_M5.csv")
    ep = ep[ep.cond == "on"]
    # one row per collided M5-on run: its worst episode
    ep = ep.loc[ep.groupby("seed").depth.idxmin()]
    cols = []
    for tag, arm in (("on", "M5"), ("on", "M0"), ("on", "M5A"), ("on", "M5C"), ("off", "M5"), ("off", "M0")):
        rows = []
        for e in ep.itertuples():
            f = Path(a.tables) / f"{tag}_s{e.seed}_{arm}.npz"
            if not f.exists():
                continue
            tk, pr = load_tables(a.tables, tag, e.seed, arm)
            w0, w1 = e.t0 - 0.5, e.t1 + 0.3
            ps = pr[(pr.i == e.pusher) & (pr.j == e.partner) & (pr.t >= w0) & (pr.t <= w1)]
            allx = pr[(pr.i == e.pusher) & (pr.t >= w0) & (pr.t <= w1)]
            tkx = tk[(tk.i == e.pusher) & (tk.t >= w0) & (tk.t <= w1)]
            # the partner too: it may be the one who ran into the pusher
            py = pr[(pr.i == e.partner) & (pr.j == e.pusher) & (pr.t >= w0) & (pr.t <= w1)]
            tky = tk[(tk.i == e.partner) & (tk.t >= w0) & (tk.t <= w1)]
            rows.append(dict(cond=tag, arm=arm, seed=e.seed, depth=float(ps.d_true.min()),
                             max_A_pusher=float(allx.A.max()),
                             max_stale_excess=float((allx[allx.A > A_MAX].rad - 1.3).max()) if (allx.A > A_MAX).any() else 0.0,
                             infeasible_frac_pusher=float(tkx.infeasible.mean()),
                             infeasible_frac_partner=float(tky.infeasible.mean()),
                             max_viol_base_partner_row=float(ps.viol_base.max()),
                             max_u_close=np.nan))
        cols.append(pd.DataFrame(rows))
    df = pd.concat(cols)
    df.to_csv(Path(a.out) / "arms_same_event.csv", index=False)
    g = df.groupby(["cond", "arm"]).agg(n=("seed", "size"), depth_median=("depth", "median"), depth_min=("depth", "min"),
                                        maxA_median=("max_A_pusher", "median"),
                                        below_108=("depth", lambda x: int((x < D_COL).sum())),
                                        stale_excess_median=("max_stale_excess", "median"),
                                        inf_pusher=("infeasible_frac_pusher", "median"),
                                        inf_partner=("infeasible_frac_partner", "median"),
                                        viol_base_median=("max_viol_base_partner_row", "median")).round(3)
    print(f"same pair, same window, {ep.seed.nunique()} M5-on collided/near-collided runs (worst episode each)")
    print(g.to_string())



# ------------------------------------------------------------------------ trajectory counterfactuals (L0)
def m5_variants(v_max: float, a_max: float, a_cap: float):
    """Mitigation factories for the L0 what-ifs; each returns a FRESH object per robot.

    cap     inflation capped at the size M5 has with no stale message: d_i <= d_safe + 2 v_max A_max
    nodbl   M5 without rule 2 (a_eff = a_rep also for stale messages): drops the 'age counted twice' part
    sym     M5 without the age report: a_eff = A_ij always (rule 3): symmetric 2x margin, no a_ji_rep at all
    """
    from mrdc.controllers.cbf import M5, Prepared

    class NoDouble(M5):
        name = "M5-nodbl"

        def prepare(self, self_state, msgs, t, d_safe):
            base = super().prepare(self_state, msgs, t, d_safe)
            rad = base.d_safe.copy()
            for k, m in enumerate(msgs):
                a_ij = m.age(t)
                a_rep = self.a_cap if (m.t_rep is not None and m.a_ji_rep is None) else m.a_ji_rep
                rad[k] = d_safe + self.v_max * (a_ij + (a_ij if m.t_rep is None else a_rep))
            return Prepared(base.positions, rad, base.one_sided, base.n_rep_missing, base.n_never_heard)

    class Sym(M5):
        name = "M5-sym"
        needs_report = False

        def prepare(self, self_state, msgs, t, d_safe):
            pos = np.array([m.state[:2] for m in msgs], dtype=float).reshape(-1, 2)
            rad = np.array([d_safe + 2.0 * self.v_max * m.age(t) for m in msgs])
            return Prepared(pos, rad)

    return {
        "M5 (as run)": lambda: M5(v_max, a_max, a_cap),
        "cap": lambda: Capped(M5(v_max, a_max, a_cap), 2.0 * v_max * a_max),
        "nodbl": lambda: NoDouble(v_max, a_max, a_cap),
        "sym": lambda: Sym(v_max, a_max, a_cap),
    }


def cmd_cf(a):
    """L0 (simulator) re-runs of M5 on the 30 E7 seeds with one ingredient of the margin changed. The simulator's
    M5 collides 20/30 on these seeds (E7 l0_runs.csv), so it is a usable stand-in for L2 here."""
    import pandas as pd
    import e5_run as r5
    import e6_run as r6
    from mrdc.metrics import safety_report

    cell = {c.key: c for c in r5.s2_cells()}["amr-rendezvous"]
    seeds = range(95000, 95000 + a.n_seeds)
    facs = m5_variants(cell.v_max, cell.a_max, cell.a_cap)
    names = a.variants.split(",") if a.variants else list(facs)
    f = Path(a.out) / "cf_runs.csv"
    done = set()
    if f.exists():
        d = pd.read_csv(f)
        done = set(zip(d.seed, d.variant))
    for seed in seeds:
        for name in names:
            if (seed, name) in done:
                continue
            t = time.time()
            sim, sc, meters, s2 = r6.build_arm(cell, "M5", seed, "main", r5.sc_duration(cell, seed) + 10.0)
            for m in meters:
                m.inner.mitigation = facs[name]()
            states = r5.run_fixed(sim, sc.duration)
            rep = safety_report(states, cell.d_safe)
            st = [m.inner.stats for m in meters]
            row = dict(seed=seed, variant=name, collided=bool(rep["min_distance"] < 2 * cell.r_body - 1e-9),
                       min_dist=rep["min_distance"], n_infeasible=sum(s.n_infeasible for s in st),
                       n_solves=sum(s.n_solves for s in st), wall_s=time.time() - t)
            pd.DataFrame([row]).to_csv(f, mode="a", header=not f.exists(), index=False)
            print(row, flush=True)



def cmd_flips(a):
    """Seeds whose M5 collided flag differs between the E7 on-batch and the E7b on-batch (same seeds, 10 days apart)."""
    import pandas as pd

    A = pd.read_csv(Path(a.l2_a)).query("arm == 'M5'").set_index("seed")
    B = pd.read_csv(Path(a.l2_b)).query("arm == 'M5'").set_index("seed")
    both = A.join(B, lsuffix="_E7", rsuffix="_E7b")
    agree = int((both.collided_E7 == both.collided_E7b).sum())
    print(f"M5-on collided flag E7 vs E7b: agree {agree}/{len(both)}")
    out = both[both.collided_E7 != both.collided_E7b][["collided_E7", "min_dist_E7", "collided_E7b", "min_dist_E7b"]]
    print(out.round(4).to_string())
    near = both[(both.min_dist_E7 - 1.08).abs() < 0.05][["collided_E7", "min_dist_E7", "collided_E7b", "min_dist_E7b"]]
    print(f"seeds with min_dist within 5 cm of the 1.08 m threshold in E7: {len(near)}")
    print(near.round(4).to_string())
    print("abs(min_dist E7 - E7b): median %.4f  max %.4f" % ((both.min_dist_E7 - both.min_dist_E7b).abs().median(),
                                                          (both.min_dist_E7 - both.min_dist_E7b).abs().max()))
    # how sharp is the collision flag? count seeds below several distance thresholds, per arm and condition
    on = pd.read_csv(Path(a.l2_a))
    off = pd.read_csv(Path(a.l2_off))
    print("runs (of 30) with min_dist below a threshold [m]; 1.08 is the collision threshold, 1.30 = d_safe")
    ths = (1.30, 1.25, 1.20, 1.15, 1.08, 1.00, 0.90)
    print("cond arm   " + "  ".join(f"<{t:.2f}" for t in ths))
    for name, df in (("on ", on), ("off", off)):
        for arm, g in df.groupby("arm"):
            print(f"{name}  {arm:4s} " + "  ".join(f"{int((g.min_dist < t).sum()):5d}" for t in ths))



def cmd_windows(a):
    """The last 2 s before first contact of every collided M5-on run, at fixed offsets, for the colliding pair."""
    import pandas as pd

    an = pd.read_csv(Path(a.out) / "anatomy_M5.csv")
    an = an[an.cond == "on"]
    offs = (-2.0, -1.0, -0.5, -0.25, -0.1, 0.0)
    rows = []
    for r in an.itertuples():
        tk, pr = load_tables(a.tables, "on", r.seed, "M5")
        x, y = int(r.pusher), int(r.partner)
        for o in offs:
            t = r.t_ref + o
            row = dict(seed=r.seed, collided=r.collided, offset=o)
            for tag, (u, v) in (("p", (x, y)), ("q", (y, x))):  # p = pusher, q = partner
                pv = pr[(pr.i == u) & (pr.j == v)]
                q = pv.iloc[(pv.t - t).abs().argmin()]
                tq = tk[(tk.i == u) & (tk.k == q.k)].iloc[0]
                row.update({f"{tag}_A": q.A, f"{tag}_rad": q.rad, f"{tag}_infeasible": tq.infeasible,
                            f"{tag}_out": tq.out_i, f"{tag}_speed": np.hypot(tq.ulx, tq.uly),
                            f"{tag}_du": np.hypot(tq.ulx - tq.unx, tq.uly - tq.uny),
                            f"{tag}_viol_base": q.viol_base})
                if tag == "p":
                    row["d_true"] = q.d_true
                    row["n_stale_rows_p"] = int(((pr[(pr.i == u) & (pr.k == q.k)].rad - 1.3) > EXCESS_BIG).sum())
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(Path(a.out) / "windows.csv", index=False)
    pd.set_option("display.width", 250)
    for coll in (True, False):
        g = df[df.collided == coll]
        print(f"--- {'collided' if coll else 'not collided'} M5-on runs (n={g.seed.nunique()}), median over runs "
              f"(closest approach used as time 0 for the not-collided)")
        print(g.groupby("offset").agg(d_true=("d_true", "median"), p_A=("p_A", "median"), q_A=("q_A", "median"),
                                      p_rad=("p_rad", "median"), q_rad=("q_rad", "median"),
                                      p_inf=("p_infeasible", "mean"), q_inf=("q_infeasible", "mean"),
                                      p_out=("p_out", "mean"), q_out=("q_out", "mean"),
                                      p_speed=("p_speed", "median"), q_speed=("q_speed", "median"),
                                      p_du=("p_du", "median"), q_du=("q_du", "median"),
                                      strong_rows=("n_stale_rows_p", "median")).round(3).to_string())


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("replay")
    p.add_argument("--runs", required=True)
    p.add_argument("--tag", required=True, help="prefix of the output files, e.g. on / off")
    p.add_argument("--out", required=True)
    p.add_argument("--arms", default="")
    p.add_argument("--seeds", default="")
    p = sub.add_parser("runs")
    p.add_argument("--tables", required=True)
    p.add_argument("--on", required=True, help="E7 runs dir (on)")
    p.add_argument("--off", required=True, help="E7b off runs dir")
    p.add_argument("--on2", required=True, help="E7b on runs dir")
    p.add_argument("--out", required=True)
    p = sub.add_parser("anatomy")
    p.add_argument("--tables", required=True)
    p.add_argument("--on", required=True)
    p.add_argument("--off", required=True)
    p.add_argument("--on2", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--arm", default="M5")
    p.add_argument("--cond", default="on", help="on = E7 (outage injected); off / on2 = E7b")
    p = sub.add_parser("onestep")
    for nm in ("on", "off", "on2", "out"):
        p.add_argument("--" + nm, required=True)
    p = sub.add_parser("episodes")
    for nm in ("tables", "on", "off", "on2", "out"):
        p.add_argument("--" + nm, required=True)
    p.add_argument("--arm", default="M5")
    p = sub.add_parser("arms")
    for nm in ("tables", "out"):
        p.add_argument("--" + nm, required=True)
    p = sub.add_parser("windows")
    for nm in ("tables", "out"):
        p.add_argument("--" + nm, required=True)
    p = sub.add_parser("flips")
    p.add_argument("--l2-a", required=True)
    p.add_argument("--l2-b", required=True)
    p.add_argument("--l2-off", required=True)
    p = sub.add_parser("cf")
    p.add_argument("--out", required=True)
    p.add_argument("--n-seeds", type=int, default=30)
    p.add_argument("--variants", default="")
    a = ap.parse_args(argv)
    {"replay": cmd_replay, "runs": cmd_runs, "anatomy": cmd_anatomy, "onestep": cmd_onestep,
     "episodes": cmd_episodes, "arms": cmd_arms, "cf": cmd_cf, "flips": cmd_flips, "windows": cmd_windows}[a.cmd](a)


if __name__ == "__main__":
    main()
