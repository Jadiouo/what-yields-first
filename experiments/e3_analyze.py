"""E3 analysis: age decomposition per cell, F1 verdict, figures.

Two stages (the raw runs live on the second machine, the report is made on any machine):

  # on the second machine (needs the venv + mrdc; reads results/e3/<run>/, writes <run>/e3_arrays.npz + e3_runs.csv)
  .venv/bin/python experiments/e3_analyze.py runs results/e3
  # anywhere (reads the copied e3_arrays.npz / e3_summary.json, writes csv, figures, tables.md)
  .venv/bin/python experiments/e3_analyze.py report results/e3

Definitions (the experiment plan section 0 and E3; same measurement as experiments/e0_analyze.py):
  A      taken age  = tick_start - sampling stamp of the message the controller used
  a0     phase age  = tick_start - stamp of the newest message the sender had SENT by the tick
  extra  = A - a0 >= 0. For every used message with extra > 0 the cause is read off the newest SENT
         message (the one that should have been used), using the receiver's receive log:
           lost   never received by this receiver
           late   received, but after tick_start (transport / delivery too slow)
           sched  received before tick_start yet not used (callback / executor ordering)
         ``late`` is split in ``late`` (extra < 0.99 T_c) and ``tail`` (extra >= 0.99 T_c: the taken
         message is a whole period or more older than the newest sent one).
  So  mean A = mean a0 + mean(extra of late) + mean(extra of tail) + mean(extra of lost) + mean(extra of sched)
  exactly (each term is a sum over the cause's messages divided by all used messages).

F1 (fixed in the experiment plan before the data; nothing here is tuned after the fact):
  for each pair of robots (i<j), tick k of i is paired with the first tick of j at or after it
  (at most T_c later); s = a0_ij + a0_ji. A pair-tick is "off" when |s - T_c| > 0.1 T_c.
  Primary statistic = fraction of "off" pair-ticks, pooled over the runs of a cell.
  Complementarity is judged NOT to hold in a cell when this fraction > 20 %. Only a0 is used, never A.
  Secondary (descriptive, not the verdict): per robot pair, the median of s; the fraction of robot
  pairs whose median is off by > 0.1 T_c.
Aggregation over cells (chosen when the script was written; one baseline run had been looked at
before): a verdict per cell; the headline F1 is "holds / does not hold in k of K cells", with the
baseline cell named separately.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NS = 1e9
TAIL_FRAC = 0.99  # extra >= TAIL_FRAC * T_c counts as "a whole period late"
F1_BAND = 0.1     # |a0_ij + a0_ji - T_c| > F1_BAND * T_c
F1_LIMIT = 0.20   # fraction of off pairs above which complementarity is judged not to hold
CAT = {0: "none", 1: "late", 2: "lost", 3: "sched", 4: "tail"}


def _load_e0():
    spec = importlib.util.spec_from_file_location("e0_analyze", ROOT / "experiments" / "e0_analyze.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ============================================================================= stage 1: runs
def run_arrays(run: dict, e0) -> dict:
    """Per-run arrays: A, a0, extra, cause per used message; pair sums with pair ids; drift series."""
    cfg, robots = run["cfg"], run["robots"]
    t_c, t0 = cfg["t_c"], cfg["t0_ns"]
    lo, hi = t0 + cfg["warmup"] * NS, t0 + (cfg["duration"] - 1.0) * NS
    pub_of = {i: r["pub"] for i, r in robots.items()}
    A, a0, ex, cat, recv_i, send_j = [], [], [], [], [], []
    tabs = []
    for i, r in robots.items():
        u = r["use"]
        u = u[(u[:, 6] >= lo) & (u[:, 6] <= hi)]
        tab = e0.age_table(u, pub_of, i)
        tabs.append(tab)
        c = np.zeros(len(u), np.int8)
        if len(u):
            rc = r["recv"]
            tick = u[:, 6]
            for sender in np.unique(u[:, 1]).astype(int):
                sel = u[:, 1] == sender
                pub = pub_of[sender]
                order = np.argsort(pub[:, 4])
                sends, seqs = pub[order, 4], pub[order, 0]
                idx = np.searchsorted(sends, tick[sel], side="right") - 1
                ok = idx >= 0
                newest_seq = np.where(ok, seqs[np.clip(idx, 0, None)], -99).astype(int)
                rs = rc[rc[:, 0] == sender]
                rs = rs[rs[:, 1] >= 0]
                tab_r = np.full(max(int(seqs.max()), int(rs[:, 1].max()) if len(rs) else 0) + 2, np.nan)
                tab_r[rs[:, 1].astype(int)] = rs[:, 4]
                rt = np.where(newest_seq >= 0, tab_r[np.clip(newest_seq, 0, len(tab_r) - 1)], np.nan)
                cc = np.zeros(sel.sum(), np.int8)
                pos = tab["extra"][sel] > e0.EXTRA_EPS
                lost = pos & np.isnan(rt)
                late = pos & ~np.isnan(rt) & (rt > tick[sel])
                sched = pos & ~np.isnan(rt) & (rt <= tick[sel])
                cc[late] = 1
                cc[lost] = 2
                cc[sched] = 3
                cc[late & (tab["extra"][sel] >= TAIL_FRAC * t_c)] = 4
                c[sel] = cc
        cat.append(c)
        recv_i.append(np.full(len(u), i, np.int16))
        send_j.append(u[:, 1].astype(np.int16) if len(u) else np.zeros(0, np.int16))
    tab = e0.concat_tables(tabs)
    out = dict(A=tab["A"].astype(np.float32), a0=tab["a0"].astype(np.float32), extra=tab["extra"].astype(np.float32),
               cat=np.concatenate(cat), recv_i=np.concatenate(recv_i), send_j=np.concatenate(send_j),
               transport=tab["transport"].astype(np.float32))
    # pair sums with ids
    ticks = {i: r["tick"][(r["tick"][:, 2] >= lo) & (r["tick"][:, 2] <= hi)] for i, r in robots.items()}
    ps, pi, pj = [], [], []
    ids = sorted(ticks)
    for i in ids:
        for j in ids:
            if j <= i:
                continue
            sel_ij = (tab["i"] == i) & (tab["j"] == j)
            sel_ji = (tab["i"] == j) & (tab["j"] == i)
            if not sel_ij.any() or not sel_ji.any():
                continue
            a_ij = dict(zip(tab["k"][sel_ij].astype(int), tab["a0"][sel_ij]))
            a_ji = dict(zip(tab["k"][sel_ji].astype(int), tab["a0"][sel_ji]))
            ti, tj = ticks[i][:, 2], ticks[j][:, 2]
            ki, kj = ticks[i][:, 0].astype(int), ticks[j][:, 0].astype(int)
            pos = np.searchsorted(tj, ti, side="left")
            for n_, (k_i, p_) in enumerate(zip(ki, pos)):
                if p_ >= len(tj) or (tj[p_] - ti[n_]) > t_c * NS:
                    continue
                if k_i in a_ij and int(kj[p_]) in a_ji:
                    ps.append(a_ij[k_i] + a_ji[int(kj[p_])])
                    pi.append(i)
                    pj.append(j)
    out.update(pair_sum=np.array(ps, np.float32),  # seconds (age_table already divides by NS)
                pair_i=np.array(pi, np.int16), pair_j=np.array(pj, np.int16))
    # phase drift series, decimated to about one point per 0.5 s
    stride = max(1, int(round(0.5 / t_c)))
    dt, dv, dr = [], [], []
    for i, tk in robots.items():
        tk = tk["tick"]
        off = e0.phase_offsets(tk)
        t = (tk[:, 2] - tk[0, 2]) / NS
        d = off - np.median(off[t < 5.0])
        dt.append(((tk[:, 2] - t0) / NS)[::stride])
        dv.append(d[::stride])
        dr.append(np.full(len(dt[-1]), i))
    out.update(drift_t=np.concatenate(dt).astype(np.float32), drift_v=np.concatenate(dv).astype(np.float32),
               drift_robot=np.concatenate(dr).astype(np.int16))
    return out


def stage_runs(root: Path):
    e0 = _load_e0()
    rows = []
    for rd in sorted(root.iterdir()):
        if not (rd / "analysis.json").exists() or "__bad" in rd.name:
            continue
        run = e0.load_run(rd)
        res = json.loads((rd / "analysis.json").read_text())
        info = json.loads((rd / "e3_info.json").read_text()) if (rd / "e3_info.json").exists() else {}
        if not (rd / "e3_arrays.npz").exists():  # cache: arrays of a finished run never change
            np.savez_compressed(rd / "e3_arrays.npz", **run_arrays(run, e0))
        meta = run["meta"]
        fl = res["phase_drift"]
        rows.append(dict(
            run=rd.name, cell=info.get("cell", rd.name.rsplit("_s", 1)[0]), seed=int(rd.name.rsplit("_s", 1)[1]),
            n=res["n"], t_c=res["t_c"], m=res["m"], qos=res["qos"], load="_load_" in rd.name,
            dead_links=res["loss"]["dead_links"], loss_frac=res["loss"]["frac"], lossy_links=res["loss"]["lossy_links"],
            tick_completion=res["timestamps"]["tick_completion"], frac_ordered=res["timestamps"]["frac_ordered"],
            attempts=meta.get("attempts"), handshake_failed=len(meta.get("handshake_failed", [])),
            redo=info.get("redo", 0), wall_s=meta.get("wall_clock_s"), cpu_busy=meta.get("cpu_busy_frac"),
            robots_cores=meta.get("robots_cpu_cores_avg"), returncodes=meta.get("returncodes"),
            drift_p50_ms=res["phase_drift_summary"]["p50_abs_drift_median"] * 1e3,
            drift_robotmax_median_ms=res["phase_drift_summary"]["max_abs_drift_median"] * 1e3,
            drift_max_ms=res["phase_drift_summary"]["max_abs_drift_max"] * 1e3,
            transport_p99_ms=res["transport"]["p99"] * 1e3, pen_max_mm=res["safety"]["penetration_max"] * 1e3))
        print(rd.name, flush=True)
    import csv

    with open(root / "e3_runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    redo = root / "redo.jsonl"
    (root / "e3_redo_summary.json").write_text(json.dumps(
        dict(n_redo=sum(1 for _ in open(redo)) if redo.exists() else 0,
             bad_dirs=sorted(p.name for p in root.glob("*__bad*"))), indent=1))


# ========================================================================== stage 2: report
def cstats(arrs: list, t_c: float) -> dict:
    """Pool the arrays of the runs of one cell."""
    A = np.concatenate([a["A"] for a in arrs]).astype(float)
    a0 = np.concatenate([a["a0"] for a in arrs]).astype(float)
    ex = np.concatenate([a["extra"] for a in arrs]).astype(float)
    cat = np.concatenate([a["cat"] for a in arrs])
    ok = np.isfinite(a0)
    A, a0, ex, cat = A[ok], a0[ok], ex[ok], cat[ok]
    n = len(A)
    comp = {nm: float(ex[cat == c].sum() / n) for c, nm in CAT.items() if c != 0}
    p99 = np.percentile(A, 99)
    top = A >= p99
    comp99 = dict(a0=float(a0[top].mean()), **{nm: float(ex[top & (cat == c)].sum() / top.sum()) for c, nm in CAT.items() if c != 0})
    ps = np.concatenate([a["pair_sum"] for a in arrs]).astype(float)
    off = np.abs(ps - t_c) > F1_BAND * t_c
    per_run_off = [float(np.mean(np.abs(a["pair_sum"].astype(float) - t_c) > F1_BAND * t_c)) for a in arrs]
    # secondary: per robot pair median of s (pooled over runs separately: pairs are run-specific phases)
    pair_off = []
    for a in arrs:
        key = a["pair_i"].astype(int) * 1000 + a["pair_j"].astype(int)
        for kk in np.unique(key):
            pair_off.append(abs(float(np.median(a["pair_sum"][key == kk])) - t_c) > F1_BAND * t_c)
    return dict(
        n_used=n, A_mean=A.mean(), A_p50=np.percentile(A, 50), A_p99=p99, a0_mean=a0.mean(), a0_p99=np.percentile(a0, 99),
        extra_mean=ex.mean(), extra_p99=np.percentile(ex, 99), frac_nonlatest=float((cat != 0).mean()),
        frac_tail=float((cat == 4).mean()), comp=comp, comp99=comp99, cat_frac={nm: float((cat == c).mean()) for c, nm in CAT.items() if c},
        pair_sum_mean=float(ps.mean()), pair_sum_std=float(ps.std()), n_pair_ticks=len(ps),
        f1_off=float(off.mean()), f1_off_runs=per_run_off, f1_pair_off=float(np.mean(pair_off)) if pair_off else float("nan"),
        n_robot_pairs=len(pair_off),
        run_A_mean=[float(a["A"][np.isfinite(a["a0"])].mean()) for a in arrs])


def stage_report(root: Path, out: Path):
    import csv

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = list(csv.DictReader(open(root / "e3_runs.csv")))
    cells = {}
    for r in runs:
        cells.setdefault(r["cell"], []).append(r)
    out.mkdir(parents=True, exist_ok=True)
    stats, arrs = {}, {}
    for cell, rs in cells.items():
        arrs[cell] = [dict(np.load(root / r["run"] / "e3_arrays.npz")) for r in rs]
        stats[cell] = cstats(arrs[cell], float(rs[0]["t_c"]))
        stats[cell]["rs"] = rs
    order = ["n10_tc20_mN_RE_idle", "n5_tc20_mN_RE_idle", "n20_tc20_mN_RE_idle", "n10_tc50_mN_RE_idle",
             "n10_tc100_mN_RE_idle", "n10_tc20_mN_BE_idle", "n5_tc20_m1_RE_idle", "n10_tc20_m1_RE_idle",
             "n10_tc20_mN_RE_load", "n5_tc20_mN_RE_load", "n20_tc20_mN_RE_load", "n20_tc50_mN_RE_idle", "n20_tc50_mN_RE_load"]
    order = [c for c in order if c in stats]
    ms = 1e3

    def f(c, k):
        return [float(r[k]) for r in stats[c]["rs"]]

    def lab(c):  # cells whose schedule could not keep up are flagged in every table (min tick completion < 0.99)
        return c + (" **[OVERLOAD]**" if min(f(c, "tick_completion")) < 0.99 else "")

    # ---- per-cell csv + markdown tables
    lines = []
    with open(out / "e3_cells.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["cell", "runs", "n_used", "A_mean_ms", "A_p50_ms", "A_p99_ms", "a0_mean_ms", "extra_mean_ms", "late_ms", "tail_ms",
                    "lost_ms", "sched_ms", "frac_nonlatest", "frac_tail", "drift_p50_ms", "drift_robotmax_median_ms", "drift_max_ms",
                    "f1_off_pairticks", "f1_off_robotpairs", "pair_sum_mean_ms", "pair_sum_std_ms", "f1_verdict"])
        for c in order:
            s = stats[c]
            w.writerow([c, len(s["rs"]), s["n_used"], s["A_mean"] * ms, s["A_p50"] * ms, s["A_p99"] * ms, s["a0_mean"] * ms,
                        s["extra_mean"] * ms, *(s["comp"][k] * ms for k in ("late", "tail", "lost", "sched")),
                        s["frac_nonlatest"], s["frac_tail"], np.median(f(c, "drift_p50_ms")), np.median(f(c, "drift_robotmax_median_ms")),
                        max(f(c, "drift_max_ms")), s["f1_off"], s["f1_pair_off"], s["pair_sum_mean"] * ms, s["pair_sum_std"] * ms,
                        "complementarity FAILS" if s["f1_off"] > F1_LIMIT else "holds"])
    lines.append("### Age decomposition per cell (ms; pooled over the runs of the cell)\n")
    lines.append("| cell | runs | A mean | A p50 | A p99 | a0 mean | extra mean | late | tail(>=T_c) | lost | sched | non-newest | A mean per run (min-max) |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for c in order:
        s = stats[c]
        lo_, hi_ = min(s["run_A_mean"]) * ms, max(s["run_A_mean"]) * ms
        lines.append(f"| {lab(c)} | {len(s['rs'])} | {s['A_mean']*ms:.2f} | {s['A_p50']*ms:.2f} | {s['A_p99']*ms:.2f} | {s['a0_mean']*ms:.2f} | "
                     f"{s['extra_mean']*ms:.2f} | {s['comp']['late']*ms:.2f} | {s['comp']['tail']*ms:.2f} | {s['comp']['lost']*ms:.2f} | "
                     f"{s['comp']['sched']*ms:.2f} | {s['frac_nonlatest']*100:.1f}% | {lo_:.2f}-{hi_:.2f} |")
    lines.append("\n### Oldest 1 % (messages with A >= pooled p99): mean composition (ms)\n")
    lines.append("| cell | A p99 | a0 | late | tail | lost | sched |")
    lines.append("|---|---|---|---|---|---|---|")
    for c in order:
        s = stats[c]
        k = s["comp99"]
        lines.append(f"| {lab(c)} | {s['A_p99']*ms:.2f} | {k['a0']*ms:.2f} | {k['late']*ms:.2f} | {k['tail']*ms:.2f} | {k['lost']*ms:.2f} | {k['sched']*ms:.2f} |")
    lines.append("\n### Phase drift (tick actual - planned, relative to the first 5 s) and health\n")
    lines.append("| cell | abs drift median per run (ms) | worst robot's max, median of runs (ms) | max over all runs (ms) | tick completion (min) | transport p99 (ms, median of runs) | loss | dead_links (sum) | handshake restarts (sum) | redo (sum) |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for c in order:
        s = stats[c]
        lines.append(f"| {lab(c)} | {np.median(f(c,'drift_p50_ms')):.2f} | {np.median(f(c,'drift_robotmax_median_ms')):.2f} | {max(f(c,'drift_max_ms')):.1f} | "
                     f"{min(f(c,'tick_completion')):.4f} | {np.median(f(c,'transport_p99_ms')):.2f} | {max(f(c,'loss_frac')):.2g} | "
                     f"{int(sum(f(c,'dead_links')))} | {int(sum(f(c,'handshake_failed')))} | {int(sum(f(c,'redo')))} |")
    lines.append("\n### F1: fraction of pair-ticks with |a0_ij + a0_ji - T_c| > 0.1 T_c (verdict: > 20 % = complementarity fails)\n")
    lines.append("| cell | pair-ticks | off fraction | per-run range | a0 sum mean (ms) | a0 sum SD (ms) | robot pairs off (secondary) | verdict |")
    lines.append("|---|---|---|---|---|---|---|---|")
    nfail = 0
    for c in order:
        s = stats[c]
        fail = s["f1_off"] > F1_LIMIT
        nfail += fail
        lines.append(f"| {lab(c)} | {s['n_pair_ticks']} | {s['f1_off']*100:.2f}% | {min(s['f1_off_runs'])*100:.1f}-{max(s['f1_off_runs'])*100:.1f}% | "
                     f"{s['pair_sum_mean']*ms:.2f} | {s['pair_sum_std']*ms:.2f} | {s['f1_pair_off']*100:.1f}% (of {s['n_robot_pairs']}) | "
                     f"{'FAILS' if fail else 'holds'} |")
    lines.append(f"\nF1 summary: complementarity fails in {nfail} of {len(order)} cells; baseline cell "
                 f"{'FAILS' if stats[order[0]]['f1_off'] > F1_LIMIT else 'holds'} ({stats[order[0]]['f1_off']*100:.2f}%).")
    (out / "e3_tables.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    # ---- figures
    short = {c: c.replace("_RE", "").replace("_idle", "").replace("_mN", "") for c in order}
    groups = {"N": ["n5_tc20_mN_RE_idle", "n10_tc20_mN_RE_idle", "n20_tc20_mN_RE_idle"],
              "T_c": ["n10_tc20_mN_RE_idle", "n10_tc50_mN_RE_idle", "n10_tc100_mN_RE_idle"],
              "QoS": ["n10_tc20_mN_RE_idle", "n10_tc20_mN_BE_idle"],
              "M": ["n5_tc20_mN_RE_idle", "n5_tc20_m1_RE_idle", "n10_tc20_mN_RE_idle", "n10_tc20_m1_RE_idle"],
              "load (and N x load)": ["n5_tc20_mN_RE_idle", "n5_tc20_mN_RE_load", "n10_tc20_mN_RE_idle", "n10_tc20_mN_RE_load",
                                      "n20_tc20_mN_RE_idle", "n20_tc20_mN_RE_load"]}
    for tail in (False, True):
        fig, axs = plt.subplots(1, len(groups), figsize=(20, 4), sharey=True)
        for ax, (g, cs) in zip(axs, groups.items()):
            for c in cs:
                if c not in stats:
                    continue
                A = np.sort(np.concatenate([a["A"] for a in arrs[c]]).astype(float)) * ms
                p = (np.arange(len(A)) + 1) / len(A)
                ax.plot(A, (1 - p) if tail else p, label=short[c], lw=1.1)
            ax.set_title(g); ax.set_xlabel("taken age A [ms]"); ax.legend(fontsize=7)
            if tail:
                ax.set_yscale("log"); ax.set_ylim(1e-4, 1)
        axs[0].set_ylabel("1 - CDF" if tail else "CDF")
        fig.tight_layout(); fig.savefig(out / ("e3_age_ccdf.png" if tail else "e3_age_cdf.png"), dpi=110); plt.close(fig)

    names = ["a0", "late", "tail", "lost", "sched"]
    colors = ["#9ecae1", "#fdae6b", "#d94801", "#6a3d9a", "#74c476"]
    fig, axs = plt.subplots(1, 2, figsize=(15, 5))
    for ax, key, ttl in ((axs[0], "mean", "mean taken age = a0 + extra by cause"),
                         (axs[1], "p99", "oldest 1 % (A >= p99): mean composition")):
        bottom = np.zeros(len(order))
        for nm, col in zip(names, colors):
            v = np.array([(stats[c]["a0_mean"] if key == "mean" else stats[c]["comp99"]["a0"]) if nm == "a0"
                          else (stats[c]["comp"][nm] if key == "mean" else stats[c]["comp99"][nm]) for c in order]) * ms
            ax.bar(range(len(order)), v, bottom=bottom, label=nm, color=col)
            bottom += v
        ax.set_xticks(range(len(order))); ax.set_xticklabels([short[c] for c in order], rotation=60, ha="right", fontsize=8)
        ax.set_ylabel("ms"); ax.set_title(ttl); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "e3_decomposition.png", dpi=110); plt.close(fig)

    fig, axs = plt.subplots(4, 4, figsize=(20, 13), sharey=False)
    for ax, c in zip(axs.flat, order):
        for a in arrs[c]:
            t, v, rb = a["drift_t"], a["drift_v"].astype(float) * ms, a["drift_robot"]
            ts = np.unique(np.round(t, 1))
            ids = np.unique(rb)
            M = np.full((len(ids), len(ts)), np.nan)
            for r_i, rid in enumerate(ids):
                sel = rb == rid
                M[r_i, np.clip(np.searchsorted(ts, np.round(t[sel], 1)), 0, len(ts) - 1)] = v[sel]
            ax.plot(ts, np.nanmedian(np.abs(M), 0), lw=0.8, color="C0", alpha=0.6)
            ax.plot(ts, np.nanmax(np.abs(M), 0), lw=0.8, color="C3", alpha=0.4)
        ax.set_title(short[c], fontsize=9); ax.set_xlabel("t [s]"); ax.set_ylabel("|drift| [ms]")
    axs.flat[0].legend(handles=[plt.Line2D([], [], color="C0"), plt.Line2D([], [], color="C3")], labels=["median over robots", "max over robots"], fontsize=7)
    for ax in list(axs.flat)[len(order):]:
        ax.axis("off")
    fig.tight_layout(); fig.savefig(out / "e3_phase_drift.png", dpi=100); plt.close(fig)

    fig, axs = plt.subplots(4, 4, figsize=(20, 13))
    for ax, c in zip(axs.flat, order):
        t_c = float(stats[c]["rs"][0]["t_c"])
        ps = np.concatenate([a["pair_sum"] for a in arrs[c]]).astype(float) / t_c
        ax.hist(ps, bins=np.linspace(0, 2.5, 126), density=True, color="C0")
        ax.axvline(1, color="k", lw=0.8); ax.axvspan(1 - F1_BAND, 1 + F1_BAND, color="g", alpha=0.15)
        ax.set_title(f"{short[c]}  off={stats[c]['f1_off']*100:.1f}%", fontsize=9); ax.set_xlabel("(a0_ij + a0_ji) / T_c")
        ax.set_yscale("log")
    for ax in list(axs.flat)[len(order):]:
        ax.axis("off")
    fig.tight_layout(); fig.savefig(out / "e3_a0_pair_sum.png", dpi=100); plt.close(fig)
    (out / "e3_summary.json").write_text(json.dumps({c: {k: v for k, v in stats[c].items() if k != "rs"} for c in order}, indent=1, default=float))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["runs", "report"])
    ap.add_argument("root")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    root = Path(a.root)
    if a.stage == "runs":
        stage_runs(root)
    else:
        stage_report(root, Path(a.out) if a.out else root)


if __name__ == "__main__":
    main()
