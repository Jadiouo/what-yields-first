"""E0 offline analysis of one L2 (ROS 2) run: information age, its decomposition (overall and per
sender-receiver pair), phase and grid alignment, loss, and ground-truth safety rebuilt from the
robots' own state logs.

  .venv/bin/python experiments/e0_analyze.py results/ros2/<run_id> [--overlay]

Input: the files written by ``mrdc_ros.run`` (format in docs/trace-format.md, "L2 run
directory"). Needs no rclpy. Everything is computed from monotonic-ns logs. There is no world
process: every robot integrates its own state, so a robot's own age is 0 (as in L1) and the
age below is purely the NEIGHBOUR message age.

Definitions (the experiment plan section 0):
  A      taken age   = tick_start - stamp of the message the controller used
                       (stamp = the sender's state sampling time = the sender's tick start)
  A_qp   = qp_end - stamp: the same age when the QP is finished (A + solve time)
  a0     phase age   = tick_start - stamp of the newest message the sender had SENT by the tick
                       (what the receiver would have used if transport were instantaneous)
  extra  = A - a0    >= 0  (late delivery, loss, scheduling), from the 4 time stamps
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

NS = 1e9


# ------------------------------------------------------------------------------ loading
def load_run(path) -> dict:
    p = Path(path)
    cfg = json.loads((p / "config.json").read_text())
    meta = json.loads((p / "meta.json").read_text()) if (p / "meta.json").exists() else {}
    robots = {}
    for f in sorted(p.glob("robots_p*.npz")):
        z = np.load(f)
        for k in z.files:
            name, i = k.rsplit("_", 1)
            robots.setdefault(int(i), {})[name] = z[k]
    return dict(cfg=cfg, meta=meta, robots=robots)


# ----------------------------------------------------------------------------- statistics
def q(x, ps=(50, 95, 99)) -> dict:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return {f"p{p}": float("nan") for p in ps} | {"n": 0}
    return {f"p{p}": float(np.percentile(x, p)) for p in ps} | {"n": int(len(x))}


# ---------------------------------------------------------------------- age decomposition
EXTRA_EPS = 1e-6  # s: "extra > 0" means the taken message is not the newest one sent (1 us > float noise)


def age_table(use: np.ndarray, pub_of: dict, receiver: int) -> dict:
    """Per used message: A, A_qp, a0, extra, transport (all seconds), plus the 4 time stamps.

    use:    receiver's ``use`` log, columns k, j, seq, stamp, send, recv, tick_start, qp_end
    pub_of: sender j -> that sender's ``pub`` log, columns seq, planned, actual, stamp, send
    """
    if len(use) == 0:
        z = np.zeros(0)
        return dict(i=z, j=z, k=z, tick=z, A=z, A_qp=z, a0=z, extra=z, transport=z, ordered=np.zeros(0, bool))
    k, j, seq, stamp, send, recv, tick, qp_end = (use[:, c] for c in range(8))
    a0 = np.full(len(use), np.nan)
    for sender in np.unique(j).astype(int):
        sel = j == sender
        pub = pub_of[sender]
        order = np.argsort(pub[:, 4])
        sends, stamps = pub[order, 4], pub[order, 3]
        idx = np.searchsorted(sends, tick[sel], side="right") - 1  # newest message sent by the tick
        ok = idx >= 0
        a = np.full(sel.sum(), np.nan)
        a[ok] = tick[sel][ok] - stamps[idx[ok]]
        a0[sel] = a
    A = (tick - stamp) / NS
    a0 = a0 / NS
    return dict(i=np.full(len(use), receiver), j=j, k=k, tick=tick, A=A, A_qp=(qp_end - stamp) / NS, a0=a0,
                extra=A - a0, transport=(recv - send) / NS,
                ordered=(stamp <= send) & (send <= recv) & (recv <= tick) & (tick <= qp_end))


def per_pair(tab: dict, n: int) -> dict:
    """Age statistics per ordered pair (receiver i, sender j): the pooled numbers hide that some
    pairs are always old (unlucky phase) and others never. Returns arrays over the pairs that
    have data: i, j, count, A_mean, A_p99, a0_mean, extra_mean, extra_pos (fraction extra>0)."""
    key = (tab["i"] * n + tab["j"]).astype(int)
    cnt = np.bincount(key, minlength=n * n)
    have = np.flatnonzero(cnt)

    def mean(v):
        return np.bincount(key, weights=np.nan_to_num(v), minlength=n * n)[have] / cnt[have]

    order = np.argsort(key, kind="stable")
    groups = np.split(tab["A"][order], np.cumsum(cnt[have])[:-1])
    return dict(i=have // n, j=have % n, count=cnt[have], A_mean=mean(tab["A"]),
                A_p99=np.array([np.percentile(g, 99) for g in groups]), a0_mean=mean(tab["a0"]),
                extra_mean=mean(tab["extra"]), extra_pos=mean((tab["extra"] > EXTRA_EPS).astype(float)))


def concat_tables(tabs: list) -> dict:
    return {key: np.concatenate([t[key] for t in tabs]) for key in tabs[0]}


def pair_phase_sums(tick_log_of: dict, tab: dict, t_c: float) -> np.ndarray:
    """a0_ij + a0_ji for every tick of i, paired with the first tick of j at or after it.

    With stable periodic timers the two directions are complementary: a0_ij + a0_ji = T_c
    (F1 of the experiment plan). Pairs further apart than T_c are dropped.
    Returns the sums [s].
    """
    out = []
    ids = sorted(tick_log_of)
    for i in ids:
        for j in ids:
            if j <= i:
                continue
            ti = tick_log_of[i][:, 2]  # actual tick times (ns)
            tj = tick_log_of[j][:, 2]
            sel_ij = (tab["i"] == i) & (tab["j"] == j)
            sel_ji = (tab["i"] == j) & (tab["j"] == i)
            if not sel_ij.any() or not sel_ji.any():
                continue
            a_ij = dict(zip(tab["k"][sel_ij].astype(int), tab["a0"][sel_ij]))
            a_ji = dict(zip(tab["k"][sel_ji].astype(int), tab["a0"][sel_ji]))
            ki = tick_log_of[i][:, 0].astype(int)
            kj = tick_log_of[j][:, 0].astype(int)
            pos = np.searchsorted(tj, ti, side="left")
            for n_, (k_i, p_) in enumerate(zip(ki, pos)):
                if p_ >= len(tj) or (tj[p_] - ti[n_]) > t_c * NS:
                    continue
                if k_i in a_ij and int(kj[p_]) in a_ji:
                    out.append(a_ij[k_i] + a_ji[int(kj[p_])])
    return np.array(out)


def link_loss(robots: dict, lo_ns: float, hi_ns: float) -> dict:
    """Delivery per directed link (sender j -> receiver i) for messages j published (send time in
    [lo, hi], seq >= 0): missing = published but never received by i. A link with zero deliveries
    is a DEAD link (e.g. endpoints that never matched in DDS discovery); its ages cannot appear in
    the age tables at all, so a run with dead links must not be read as 'low age'."""
    exp = miss = dead = lossy = links = 0
    for j, rj in robots.items():
        p = rj["pub"]
        p = p[(p[:, 0] >= 0) & (p[:, 4] >= lo_ns) & (p[:, 4] <= hi_ns)]
        sent = set(p[:, 0].astype(int))
        for i, ri in robots.items():
            if i == j:
                continue
            rc = ri["recv"]
            got = set(rc[(rc[:, 0] == j) & (rc[:, 1] >= 0)][:, 1].astype(int))
            m = len(sent - got)
            links += 1
            exp += len(sent)
            miss += m
            dead += int(len(got & sent) == 0 and len(sent) > 0)
            lossy += int(m > 0)
    return dict(missing=miss, expected=exp, frac=miss / max(exp, 1), links=links, dead_links=dead, lossy_links=lossy)


# ------------------------------------------------------------------------ phase and grid
def phase_offsets(tick: np.ndarray) -> np.ndarray:
    """actual - planned tick time [s] per tick (planned = nominal periodic grid / aligned grid)."""
    return (tick[:, 2] - tick[:, 1]) / NS


def phase_drift(tick: np.ndarray, t_c: float, ref_s: float = 5.0) -> dict:
    """How far one robot's tick phase moved: offset(t) - median offset of the first ``ref_s`` s.
    Also the tick-interval jitter (interval - T_c)."""
    off = phase_offsets(tick)
    t = (tick[:, 2] - tick[0, 2]) / NS
    base = np.median(off[t < ref_s])
    d = off - base
    iv = np.diff(tick[:, 2]) / NS - t_c
    return dict(max_abs_drift=float(np.abs(d).max()), p50_abs_drift=float(np.median(np.abs(d))),
                interval_jitter=q(np.abs(iv)))


def grid_spread(pub_of: dict, t0_ns: float, t_c: float, lo_ns: float, hi_ns: float) -> np.ndarray:
    """Per grid index g: max - min over robots of (actual - planned) publish time [s]
    (how far apart robots really fire for the 'same' grid point)."""
    per_g = {}
    for i, pub in pub_of.items():
        for seq, planned, actual, *_ in pub:
            if seq < 0 or planned < lo_ns or planned > hi_ns:
                continue
            g = int(round((planned - t0_ns) / (t_c * NS)))
            per_g.setdefault(g, {})[i] = (actual - planned) / NS
    return np.array([max(v.values()) - min(v.values()) for v in per_g.values() if len(v) == len(pub_of)])


# ------------------------------------------------------------ ground truth from robot logs
def reconstruct_positions(states: dict, t0_ns: float, t_end_ns: float):
    """Rebuild the true trajectories from each robot's ``state`` log (t, x, y, ux, uy).

    Between two logged rows a robot moves at the constant velocity it held (ZOH), so its path is
    piecewise linear with break points at ITS tick times. On the union of all robots' break
    points every robot is linear between consecutive times, which is exactly what
    ``mrdc.metrics.safety_report`` assumes (straight segments, closest approach inside a segment).
    The robot holds its last command until ``t_end_ns``. Returns (times_ns (T,), pos (T, N, 2)).
    """
    ids = sorted(states)
    times = np.unique(np.concatenate([states[i][:, 0] for i in ids] + [np.array([t0_ns, t_end_ns])]))
    times = times[(times >= t0_ns) & (times <= t_end_ns)]
    pos = np.empty((len(times), len(ids), 2))
    for c, i in enumerate(ids):
        S = states[i]
        idx = np.clip(np.searchsorted(S[:, 0], times, side="right") - 1, 0, None)
        dt = (times - S[idx, 0]) / NS
        pos[:, c, :] = S[idx, 1:3] + S[idx, 3:5] * dt[:, None]
    return times, pos


def scenario_params(cfg: dict):
    from mrdc.scenarios import make_scenario

    sc = make_scenario(cfg["scenario"], cfg["n"], cfg["seed"], d_safe=cfg.get("d_safe"), v_max=cfg.get("v_max"))
    return sc


def safety(robots: dict, cfg: dict) -> dict:
    from mrdc.metrics import safety_report

    sc = scenario_params(cfg)
    t_end = cfg["t0_ns"] + cfg["duration"] * NS
    _, pos = reconstruct_positions({i: r["state"] for i, r in robots.items()}, cfg["t0_ns"], t_end)
    r = safety_report(pos, sc.d_safe)
    return dict(d_safe=sc.d_safe, min_distance=r["min_distance"], penetration_max=r["penetration_max"],
                substantive_violation=bool(r["substantive_violation"]), n_breakpoints=int(len(pos)))


def expected_ticks(cfg: dict) -> int:
    """Ticks the schedule should produce in [t0, t0 + duration): random: per robot
    ceil((D - phase_i)/T_c); aligned: one per grid point ceil(D/T_c) per robot."""
    d, tc = cfg["duration"], cfg["t_c"]
    if cfg["phase_mode"] == "aligned":
        return int(cfg["n"] * np.ceil(d / tc))
    return int(sum(np.ceil((d - ph) / tc) for ph in cfg["phases"]))


# --------------------------------------------------------------------------------- run
def analyze(run: dict) -> dict:
    cfg, robots = run["cfg"], run["robots"]
    n, t_c, t0 = cfg["n"], cfg["t_c"], cfg["t0_ns"]
    lo, hi = t0 + cfg["warmup"] * NS, t0 + (cfg["duration"] - 1.0) * NS
    pub_of = {i: r["pub"] for i, r in robots.items()}
    tabs = []
    for i, r in robots.items():
        u = r["use"]
        u = u[(u[:, 6] >= lo) & (u[:, 6] <= hi)]
        tabs.append(age_table(u, pub_of, i))
    tab = concat_tables(tabs)
    aligned = cfg["phase_mode"] == "aligned"
    out = dict(run_id=run["meta"].get("run_id"), phase_mode=cfg["phase_mode"], n=n, t_c=t_c,
               delta=cfg["delta"] if aligned else None, qos=cfg["qos"], m=cfg["m"], scenario=cfg["scenario"])
    # --- the 4 time stamps are complete and ordered
    n_ticks = int(sum(len(r["tick"]) for r in robots.values()))
    exp = expected_ticks(cfg)
    out["timestamps"] = dict(
        n_used=int(len(tab["A"])), all_finite=bool(np.isfinite(tab["A"]).all() and np.isfinite(tab["transport"]).all()),
        frac_ordered=float(tab["ordered"].mean()), n_ticks=n_ticks, expected_ticks=exp,
        tick_completion=n_ticks / max(exp, 1))
    # --- age (neighbour messages only; own age is 0 by construction)
    out["A"] = q(tab["A"]) | {"mean": float(tab["A"].mean())}
    out["A_qp"] = q(tab["A_qp"]) | {"mean": float(tab["A_qp"].mean())}
    out["a0"] = q(tab["a0"]) | {"mean": float(np.nanmean(tab["a0"]))}
    pos_ = tab["extra"] > EXTRA_EPS
    out["extra"] = q(tab["extra"]) | {"mean": float(np.nanmean(tab["extra"])), "min": float(np.nanmin(tab["extra"])),
                                      "frac_gt_0": float(pos_.mean()), "frac_gt_half_tc": float(np.mean(tab["extra"] > t_c / 2)),
                                      "frac_ge_tc": float(np.mean(tab["extra"] >= t_c * 0.99))}
    # --- transport over ALL received messages (not only the used ones, which are biased to the newest)
    tr = []
    for r in robots.values():
        rc = r["recv"]
        rc = rc[(rc[:, 4] >= lo) & (rc[:, 4] <= hi) & (rc[:, 1] >= 0)]
        tr.append((rc[:, 4] - rc[:, 3]) / NS)
    tr = np.concatenate(tr)
    out["transport"] = q(tr, (50, 95, 99)) | {"max": float(tr.max()), "mean": float(tr.mean())}
    out["transport_used"] = q(tab["transport"], (50, 99))
    # --- per ordered pair (receiver i, sender j)
    pp = per_pair(tab, n)
    out["per_pair"] = {
        "n_pairs": int(len(pp["i"])),
        "A_mean": q(pp["A_mean"], (0, 50, 100)), "A_p99": q(pp["A_p99"], (0, 50, 100)),
        "extra_mean": q(pp["extra_mean"], (0, 50, 100)), "extra_pos": q(pp["extra_pos"], (0, 50, 100)),
        "worst_extra_pos_pair": [int(pp["i"][np.argmax(pp["extra_pos"])]), int(pp["j"][np.argmax(pp["extra_pos"])])],
        "frac_pairs_with_any_extra": float(np.mean(pp["extra_pos"] > 0))}
    if n <= 20:
        out["per_pair"]["table"] = [[int(a), int(b), int(c), float(d), float(e), float(f), float(g), float(h)]
                                    for a, b, c, d, e, f, g, h in zip(pp["i"], pp["j"], pp["count"], pp["A_mean"],
                                                                      pp["A_p99"], pp["a0_mean"], pp["extra_mean"], pp["extra_pos"])]
        out["per_pair"]["table_columns"] = ["i(receiver)", "j(sender)", "count", "A_mean", "A_p99", "a0_mean", "extra_mean", "extra_pos"]
    # --- a0_ij + a0_ji: random periodic timers -> T_c (F1); aligned -> about 2*delta
    ps = pair_phase_sums({i: r["tick"][(r["tick"][:, 2] >= lo) & (r["tick"][:, 2] <= hi)] for i, r in robots.items()}, tab, t_c)
    ref = 2 * cfg["delta"] if aligned else t_c
    out["a0_pair_sum"] = q(ps, (1, 5, 50, 95, 99)) | {
        "mean": float(ps.mean()) if len(ps) else float("nan"), "std": float(ps.std()) if len(ps) else float("nan"),
        "reference": ref, "frac_off_gt_0.1Tc": float(np.mean(np.abs(ps - ref) > 0.1 * t_c)) if len(ps) else float("nan")}
    # --- loss per directed link, against what the SENDER published (a link that never delivered
    # a single message has no gaps in the receive log, so gaps alone would call it loss-free)
    out["loss"] = link_loss(robots, lo, hi)
    # --- phase / grid
    ticks = {i: r["tick"] for i, r in robots.items()}
    out["phase_drift"] = {i: phase_drift(t, t_c) for i, t in ticks.items()}
    drift = np.array([d["max_abs_drift"] for d in out["phase_drift"].values()])
    out["phase_drift_summary"] = dict(max_abs_drift_max=float(drift.max()), max_abs_drift_median=float(np.median(drift)),
                                      p50_abs_drift_median=float(np.median([d["p50_abs_drift"] for d in out["phase_drift"].values()])))
    iv = np.concatenate([np.diff(t[:, 2]) / NS for t in ticks.values()])
    out["tick_interval"] = q(iv, (50, 99)) | {"max": float(iv.max()), "frac_gt_1.5Tc": float(np.mean(iv > 1.5 * t_c))}
    if aligned:
        pe = np.concatenate([r["pub"][r["pub"][:, 0] >= 0][:, 2] - r["pub"][r["pub"][:, 0] >= 0][:, 1] for r in robots.values()]) / NS
        ce = np.concatenate([r["tick"][:, 2] - r["tick"][:, 1] for r in robots.values()]) / NS
        out["grid_publish_lateness"] = q(pe)
        out["grid_compute_lateness"] = q(ce)
        out["grid_publish_spread"] = q(grid_spread(pub_of, t0, t_c, lo, hi))  # the alignment error
    else:
        rel = [phase_offsets(t)[(t[:, 2] >= lo) & (t[:, 2] <= hi)] for t in ticks.values()]
        out["tick_lateness"] = q(np.concatenate(rel))
    # --- robot-side timing
    solve = np.concatenate([r["tick"][:, 5] for r in robots.values()]) / NS
    out["solve_time"] = q(solve, (50, 99)) | {"max": float(solve.max())}
    out["solver"] = dict(infeasible=int(sum(r["solver_infeasible"][0] for r in robots.values() if "solver_infeasible" in r)),
                         solves=int(sum(r["solver_infeasible"][1] for r in robots.values() if "solver_infeasible" in r)))
    # --- ground truth rebuilt from the robots' own state logs
    out["safety"] = safety(robots, cfg)
    out["meta"] = {k: run["meta"].get(k) for k in ("wall_clock_s", "load1_start", "load1_end", "cpu_busy_frac",
                                                   "robots_cpu_cores_avg")}
    return out


def flat_summary(res: dict) -> dict:
    """One flat row per run for tables (used by experiments/e0_stress.py)."""
    ms = 1e3
    g = res.get
    row = dict(run_id=res["run_id"], n=res["n"], m=res["m"], qos=res["qos"], phase=res["phase_mode"],
               delta_ms=(res["delta"] or 0) * ms, wall_s=res["meta"]["wall_clock_s"],
               cpu_busy=res["meta"]["cpu_busy_frac"], robots_cores=res["meta"]["robots_cpu_cores_avg"],
               load1_start=res["meta"]["load1_start"], tick_completion=res["timestamps"]["tick_completion"],
               ordered=res["timestamps"]["frac_ordered"],
               A_mean_ms=res["A"]["mean"] * ms, A_p99_ms=res["A"]["p99"] * ms,
               a0_mean_ms=res["a0"]["mean"] * ms, extra_mean_ms=res["extra"]["mean"] * ms,
               extra_pos=res["extra"]["frac_gt_0"], extra_ge_tc=res["extra"]["frac_ge_tc"],
               pair_extra_pos_max=res["per_pair"]["extra_pos"]["p100"], pair_A_mean_max_ms=res["per_pair"]["A_mean"]["p100"] * ms,
               pair_A_mean_min_ms=res["per_pair"]["A_mean"]["p0"] * ms,
               a0sum_mean_ms=res["a0_pair_sum"]["mean"] * ms, a0sum_std_ms=res["a0_pair_sum"]["std"] * ms,
               transport_p50_ms=res["transport"]["p50"] * ms, transport_p99_ms=res["transport"]["p99"] * ms,
               transport_max_ms=res["transport"]["max"] * ms, loss=res["loss"]["frac"],
               dead_links=res["loss"]["dead_links"], lossy_links=res["loss"]["lossy_links"],
               drift_max_ms=res["phase_drift_summary"]["max_abs_drift_max"] * ms,
               drift_median_ms=res["phase_drift_summary"]["max_abs_drift_median"] * ms,
               iv_gt_1p5tc=res["tick_interval"]["frac_gt_1.5Tc"], solve_p99_ms=res["solve_time"]["p99"] * ms,
               min_dist=res["safety"]["min_distance"], pen_max_mm=res["safety"]["penetration_max"] * 1e3)
    if "grid_publish_spread" in res:
        row.update(align_spread_p95_ms=res["grid_publish_spread"]["p95"] * ms,
                   align_late_p95_ms=res["grid_publish_lateness"]["p95"] * ms,
                   compute_late_p95_ms=res["grid_compute_lateness"]["p95"] * ms)
    return row


# ------------------------------------------------------------------------------ overlay
def simulate_l0(cfg: dict, duration: float):
    """L0 reference: same scenario, same controller factory, ideal channel, synchronous clocks."""
    from mrdc.comm import IdealChannel
    from mrdc.graph import disk_graph
    from mrdc.sim import Simulation

    sc = scenario_params(cfg)
    if cfg.get("comm_radius") is not None:
        sc.comm_radius = float(cfg["comm_radius"])
    sim = Simulation(sc.x0, lambda i: sc.controller(i, cfg["gamma"]), lambda p: disk_graph(p, sc.comm_radius),
                     channel=IdealChannel(), dt_sim=0.001, control_period=cfg["t_c"], v_max=sc.v_max, seed=cfg["seed"])
    return sc, sim.run(duration=duration)


def overlay(run: dict, path, t_max: float = 15.0) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from mrdc.metrics import safety_report

    cfg = run["cfg"]
    n = cfg["n"]
    sc, tr = simulate_l0(cfg, min(cfg["duration"], t_max))
    t_sim_end = tr.times[-1]
    t_ros, pos = reconstruct_positions({i: r["state"] for i, r in run["robots"].items()}, cfg["t0_ns"],
                                       cfg["t0_ns"] + cfg["duration"] * NS)
    t_ros = (t_ros - cfg["t0_ns"]) / NS
    sel = (t_ros >= 0) & (t_ros <= t_sim_end)
    t_ros, pos = t_ros[sel], pos[sel]
    t_sim = tr.times
    ros_on_sim = np.stack([np.stack([np.interp(t_sim, t_ros, pos[:, i, c]) for c in range(2)], -1) for i in range(n)], 1)
    dev = np.linalg.norm(ros_on_sim - tr.states, axis=-1)  # (T, N)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    cols = plt.cm.tab10(np.arange(n) % 10)
    for i in range(n):
        ax[0].plot(*tr.states[:, i].T, "--", color=cols[i], lw=1.4)
        ax[0].plot(*pos[:, i].T, "-", color=cols[i], lw=0.9, alpha=0.9)
        ax[0].plot(*sc.x0[i], "o", color=cols[i])
    ax[0].set_aspect("equal"); ax[0].set_title("paths: L0 sim (dashed) vs L2 ground truth (solid)")
    ij = np.triu_indices(n, 1)

    def mind(P):
        return np.linalg.norm(P[:, ij[0]] - P[:, ij[1]], axis=-1).min(1)

    ax[1].plot(t_sim, mind(tr.states), "--", label="L0"); ax[1].plot(t_ros, mind(pos), label="L2")
    ax[1].axhline(sc.d_safe, color="r", lw=0.8); ax[1].set_xlabel("t [s]"); ax[1].set_ylabel("min pair distance [m]")
    ax[1].legend(); ax[1].set_title("min pairwise distance")
    ax[2].plot(t_sim, dev.max(1), label="max over robots"); ax[2].plot(t_sim, dev.mean(1), label="mean")
    ax[2].set_xlabel("t [s]"); ax[2].set_ylabel("|x_L2 - x_L0| [m]"); ax[2].legend(); ax[2].set_title("deviation")
    fig.suptitle(f"{cfg['scenario']} N={n} T_c={cfg['t_c']*1000:.0f} ms gamma={cfg['gamma']} phase={cfg['phase_mode']}")
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)
    return dict(max_dev=float(dev.max()), mean_dev=float(dev.mean()),
                min_dist_l0=float(mind(tr.states).min()), min_dist_l2=float(mind(pos).min()),
                pen_l0=float(safety_report(tr.states, sc.d_safe)["penetration_max"]))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--overlay", action="store_true")
    a = ap.parse_args(argv)
    run = load_run(a.run_dir)
    res = analyze(run)
    if a.overlay:
        res["overlay"] = overlay(run, Path(a.run_dir) / "overlay.png")
    (Path(a.run_dir) / "analysis.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
