"""E8 formal judgement, written to follow docs/e8-plan.md (commit c2facfe) literally.

Nothing here is tuned after seeing the data: every threshold, denominator and test below is copied from the plan.
Where the plan says nothing, the code records "not covered by the plan" instead of inventing a rule.

Only numpy, pandas and the standard library (the exact binomial uses math.comb; scipy is not needed). Does not import the project's
runner code.

  .venv/bin/python experiments/e8_analyze.py            # writes results/e8/judgement.json and prints a summary
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
E8_DIR = ROOT / "results" / "e8"
ALPHA = 0.05
KEY = ["part", "cell", "D", "arm", "seed"]
D_CELL = "amr-rendezvous"
D_VALUES = (0.5, 0.6, 0.8)
D_ARMS = ("M0", "M5", "M5cap09", "M5cap12", "M5A")
S_ARMS = ("M0", "M5", "M5A", "M5C")
S_CELLS = ("amr-swap", "amr-crossing", "drone-rendezvous")
OVERLOAD_CELL_FRAC = 0.20  # plan: a cell with more than 20% overload runs is description only
SEEDS = list(range(99000, 99030))


# ------------------------------------------------------------------------------------------ statistics
def mcnemar_one_sided(b: int, c: int) -> float:
    """Exact one-sided McNemar p for 'condition A collides more than B'.

    b = pairs where A collided and B did not, c = the reverse. Under H0 each discordant pair is a fair coin, so
    p = P(X >= b), X ~ Binomial(b + c, 1/2). No discordant pair -> p = 1 (nothing to reject with)."""
    n = b + c
    if n == 0:
        return 1.0
    return sum(math.comb(n, k) for k in range(b, n + 1)) / 2.0 ** n


def holm(pvals: list[float], alpha: float = ALPHA) -> tuple[list[float], list[bool]]:
    """Holm step-down. Returns (adjusted p in input order, reject flags in input order).

    Adjusted p_(k) = min(1, max_{j<=k} (m - j + 1) * p_(j)); reject iff adjusted <= alpha. This is the same
    decision as 'compare the k-th smallest p with alpha / (m - k + 1), stop at the first failure'."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: (pvals[i], i))
    adj = [0.0] * m
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * pvals[i])
        adj[i] = min(1.0, run)
    return adj, [a <= alpha for a in adj]


def discordant(a: np.ndarray, b: np.ndarray) -> dict:
    """2x2 of paired booleans (a = first condition, b = second). b_cnt = a only, c_cnt = b only."""
    a = np.asarray(a, bool)
    b = np.asarray(b, bool)
    return dict(both=int((a & b).sum()), a_only=int((a & ~b).sum()), b_only=int((~a & b).sum()),
                neither=int((~a & ~b).sum()))


def mcnemar_test(a: np.ndarray, b: np.ndarray) -> dict:
    t = discordant(a, b)
    return dict(table=t, b=t["a_only"], c=t["b_only"], p_raw=mcnemar_one_sided(t["a_only"], t["b_only"]))


# ---------------------------------------------------------------------------------------------- data
def sha256(f: Path) -> str:
    return hashlib.sha256(f.read_bytes()).hexdigest()


def sel(df: pd.DataFrame, cell: str, d: float, arm: str) -> pd.DataFrame:
    s = df[(df.cell == cell) & (np.isclose(df.D, d)) & (df.arm == arm)]
    return s.sort_values("seed").reset_index(drop=True)


def paired(df: pd.DataFrame, col: str, x: tuple, y: tuple) -> tuple[np.ndarray, np.ndarray]:
    """Same-seed pairing of `col` between two (cell, D, arm) conditions."""
    sx, sy = sel(df, *x), sel(df, *y)
    if list(sx.seed) != SEEDS or list(sy.seed) != SEEDS:
        raise ValueError(f"seeds not 99000..99029 for {x} / {y}")
    return sx[col].to_numpy(bool), sy[col].to_numpy(bool)


# ------------------------------------------------------------------------------------------ validity
def validity(l2: pd.DataFrame) -> dict:
    g = l2.groupby(["part", "cell", "D", "arm"])
    cells = []
    for (part, cell, d, arm), s in g:
        ov = int(s.overload.astype(bool).sum())
        low = int((s.tick_completion < 0.99).sum())
        cells.append(dict(part=part, cell=cell, D=float(d), arm=arm, n=int(len(s)), overload_runs=ov,
                          overload_frac=ov / len(s), tick_lt_099_runs=low,
                          tick_completion_min=float(s.tick_completion.min()),
                          descriptive_only=bool(ov / len(s) > OVERLOAD_CELL_FRAC)))
    d_rows = l2[l2.part == "D"]
    # Part D audit from the summary columns only (raw per-run logs are not on this machine): the cut robot must
    # have dropped something and nobody else may have dropped anything.
    audit_bad = d_rows[(d_rows.other_drops_tx != 0) | (d_rows.other_drops_rx != 0)
                       | ((d_rows.out_drops_tx + d_rows.out_drops_rx) <= 0)]
    return dict(
        n_rows=int(len(l2)),
        duplicate_keys=int(l2.duplicated(KEY).sum()),
        cells_n30=int((g.size() == 30).sum()), n_cells=int(g.ngroups),
        seeds_ok=bool(sorted(l2.seed.unique()) == SEEDS),
        dead_links_nonzero_rows=int((l2.dead_links != 0).sum()),
        overload_true_rows=int(l2.overload.astype(bool).sum()),
        tick_completion_min=float(l2.tick_completion.min()),
        tick_lt_099_rows=int((l2.tick_completion < 0.99).sum()),
        cells_over_20pct_overload=[c for c in cells if c["descriptive_only"]],
        attempts_counts={int(k): int(v) for k, v in l2.attempts.value_counts().sort_index().items()},
        redo_counts={int(k): int(v) for k, v in l2.redo.value_counts().sort_index().items()},
        git_values=sorted(map(str, l2.git.unique())),
        part_d_drop_audit=dict(
            rows=int(len(d_rows)),
            rows_violating=int(len(audit_bad)),
            other_drops_tx_max=int(d_rows.other_drops_tx.max()), other_drops_rx_max=int(d_rows.other_drops_rx.max()),
            out_drops_total_min=int((d_rows.out_drops_tx + d_rows.out_drops_rx).min()),
            out_robot_equals_seed_mod_10=bool((d_rows.out_robot == d_rows.seed % 10).all()),
            note="from CSV summary columns (out_robot, out_drops_*, other_drops_*), not from raw per-run logs"),
        cells=cells,
    )


# ------------------------------------------------------------------------------------------- Part D
def part_d(l2: pd.DataFrame) -> dict:
    hyp = [
        ("H1", "D=0.8: M5 collides more than M0", (D_CELL, 0.8, "M5"), (D_CELL, 0.8, "M0")),
        ("H2", "D=0.8: M5 collides more than M5cap09", (D_CELL, 0.8, "M5"), (D_CELL, 0.8, "M5cap09")),
        ("H3", "D=0.8: M5 collides more than M5A", (D_CELL, 0.8, "M5"), (D_CELL, 0.8, "M5A")),
        ("H4", "M5: D=0.8 collides more than D=0.5", (D_CELL, 0.8, "M5"), (D_CELL, 0.5, "M5")),
    ]
    res = []
    for name, text, x, y in hyp:
        a, b = paired(l2, "collided", x, y)
        r = mcnemar_test(a, b)
        r.update(name=name, text=text, a=list(x), b_cond=list(y), n_a=int(a.sum()), n_b=int(b.sum()))
        res.append(r)
    adj, rej = holm([r["p_raw"] for r in res])
    for r, ad, rj in zip(res, adj, rej):
        r["p_holm"] = ad
        r["pass"] = bool(rj)

    # descriptive checks, thresholds exactly as in the plan
    coll = {arm: {d: int(sel(l2, D_CELL, d, arm).collided.sum()) for d in D_VALUES} for arm in D_ARMS}
    md = {d: float(np.median(sel(l2, D_CELL, d, "M5").min_dist)) for d in D_VALUES}
    m5c = [coll["M5"][d] for d in D_VALUES]
    m5md = [md[d] for d in D_VALUES]
    chk_a = dict(
        m5_collisions_by_D=m5c, m5_min_dist_median_by_D=m5md,
        collisions_nondecreasing=bool(all(m5c[i] <= m5c[i + 1] for i in range(2))),
        min_dist_median_nonincreasing=bool(all(m5md[i] >= m5md[i + 1] for i in range(2))))
    chk_a["holds"] = chk_a["collisions_nondecreasing"] and chk_a["min_dist_median_nonincreasing"]
    c9, c12, c5 = coll["M5cap09"][0.8], coll["M5cap12"][0.8], coll["M5"][0.8]
    chk_b = dict(D08_cap09=c9, D08_cap12=c12, D08_M5=c5, cap09_le_cap12=bool(c9 <= c12),
                 cap12_le_M5=bool(c12 <= c5))
    chk_b["holds"] = chk_b["cap09_le_cap12"] and chk_b["cap12_le_M5"]
    chk_c = dict(M0_by_D=[coll["M0"][d] for d in D_VALUES], M5A_by_D=[coll["M5A"][d] for d in D_VALUES],
                 M0_all_le_3=bool(all(coll["M0"][d] <= 3 for d in D_VALUES)),
                 M5A_all_le_3=bool(all(coll["M5A"][d] <= 3 for d in D_VALUES)))
    chk_c["holds"] = chk_c["M0_all_le_3"] and chk_c["M5A_all_le_3"]

    holm_all = all(r["pass"] for r in res)
    desc_all = chk_a["holds"] and chk_b["holds"] and chk_c["holds"]
    h = {r["name"]: r["pass"] for r in res}
    rules = dict(
        # plan: "全部通過才寫「L2 的資料支持這個機制」，而且要加上下面的描述性檢查"
        all_four_holm_pass=holm_all,
        support_sentence_literal_condition_met=holm_all,
        descriptive_checks_all_hold=desc_all,
        support_sentence_with_all_descriptive_checks=bool(holm_all and desc_all),
        # plan: "H2 不通過，就不能寫「放大量是主因」"
        may_write_margin_is_main_cause=h["H2"],
        # plan: "H1 或 H3 不通過，要回頭檢查機制報告"
        must_recheck_mechanism_report=bool((not h["H1"]) or (not h["H3"])),
        not_covered_by_plan=[
            "whether a failed descriptive check (a) or (c) blocks the support sentence: the plan says the checks must be "
            "added to the sentence; only the cap12 position in (b) is explicitly 'report honestly if it does not hold'",
            "what a failed Part D drop audit does to the judgement",
        ])
    return dict(hypotheses=res, collisions_by_arm_D=coll, min_dist_median_M5_by_D=md,
                check_a=chk_a, check_b=chk_b, check_c=chk_c, rules=rules)


# ------------------------------------------------------------------------------------------- Part S
def part_s(l2: pd.DataFrame) -> dict:
    def n_col(cell, arm):
        return int(sel(l2, cell, 0.0, arm).collided.sum())

    def n_b83(cell, arm):
        return int(sel(l2, cell, 0.0, arm).below_083.sum())

    s1 = {c: dict(M0=n_col(c, "M0"), M5=n_col(c, "M5")) for c in ("amr-swap", "amr-crossing")}
    for v in s1.values():
        v["diff_M0_minus_M5"] = v["M0"] - v["M5"]
        v["holds"] = bool(v["diff_M0_minus_M5"] >= 5)
    s2 = {c: dict(M5A=n_col(c, "M5A"), M5C=n_col(c, "M5C")) for c in ("amr-swap", "amr-crossing")}
    for v in s2.values():
        v["holds"] = bool(v["M5A"] <= 3 and v["M5C"] <= 3)
    c = "drone-rendezvous"
    b83 = {a: n_b83(c, a) for a in S_ARMS}
    col = {a: n_col(c, a) for a in S_ARMS}
    s3 = dict(below_083=b83, collided=col,
              M5_ge_20=bool(b83["M5"] >= 20), M5A_le_3=bool(b83["M5A"] <= 3), M5C_le_3=bool(b83["M5C"] <= 3),
              M0_le_15=bool(b83["M0"] <= 15), collided_all_le_8=bool(all(v <= 8 for v in col.values())))
    s3["holds"] = all(s3[k] for k in ("M5_ge_20", "M5A_le_3", "M5C_le_3", "M0_le_15", "collided_all_le_8"))
    return dict(S1=dict(by_cell=s1, holds=all(v["holds"] for v in s1.values())),
                S2=dict(by_cell=s2, holds=all(v["holds"] for v in s2.values())),
                S3=s3, S_all_hold=bool(all(v["holds"] for v in s1.values()) and all(v["holds"] for v in s2.values())
                                       and s3["holds"]))


# ------------------------------------------------------------------------------------- L2 vs L0 and tables
def agreement(l2: pd.DataFrame, l0: pd.DataFrame) -> dict:
    """Per-seed equality of `collided`, L2 vs L0, denominators = the non-trivial arms M5 and M5cap12 (plan).
    Descriptive only."""
    m = l2[KEY + ["collided"]].merge(l0[KEY + ["collided"]], on=KEY, suffixes=("_l2", "_l0"), validate="1:1")
    if len(m) != len(l2):
        raise ValueError("L2 and L0 keys do not match 1:1")
    sub = m[m.arm.isin(["M5", "M5cap12"])]
    out = dict(denominator_arms=["M5", "M5cap12"], n=int(len(sub)),
               agree=int((sub.collided_l2 == sub.collided_l0).sum()))
    out["rate"] = out["agree"] / out["n"]
    out["l2_only"] = int((sub.collided_l2 & ~sub.collided_l0).sum())
    out["l0_only"] = int((~sub.collided_l2 & sub.collided_l0).sum())
    out["both"] = int((sub.collided_l2 & sub.collided_l0).sum())
    out["neither"] = int((~sub.collided_l2 & ~sub.collided_l0).sum())
    rows = []
    for (part, cell, d, arm), s in sub.groupby(["part", "cell", "D", "arm"]):
        rows.append(dict(part=part, cell=cell, D=float(d), arm=arm, n=int(len(s)),
                         agree=int((s.collided_l2 == s.collided_l0).sum()),
                         l2_collided=int(s.collided_l2.sum()), l0_collided=int(s.collided_l0.sum()),
                         l2_only=int((s.collided_l2 & ~s.collided_l0).sum()),
                         l0_only=int((~s.collided_l2 & s.collided_l0).sum())))
    out["by_cell_arm"] = rows
    return out


def cell_table(l2: pd.DataFrame, l0: pd.DataFrame) -> list[dict]:
    rows = []
    for (part, cell, d, arm), s2 in l2.groupby(["part", "cell", "D", "arm"]):
        s0 = sel(l0, cell, d, arm)
        s2 = sel(l2, cell, d, arm)
        rows.append(dict(
            part=part, cell=cell, D=float(d), arm=arm, n=int(len(s2)),
            l2_collided=int(s2.collided.sum()), l0_collided=int(s0.collided.sum()),
            l2_below_083=int(s2.below_083.sum()), l0_below_083=int(s0.below_083.sum()),
            l2_min_dist_over_dsafe_median=float(np.median(s2.min_dist_over_dsafe)),
            l0_min_dist_over_dsafe_median=float(np.median(s0.min_dist_over_dsafe)),
            l2_P_median=float(np.median(s2.P)), l0_P_median=float(np.median(s0.P))))
    return rows


# --------------------------------------------------------------------------------------------- driver
def analyze(e8_dir: Path = E8_DIR) -> dict:
    f2, f0, fr = e8_dir / "l2_runs.csv", e8_dir / "l0_runs.csv", e8_dir / "redo.jsonl"
    l2, l0 = pd.read_csv(f2), pd.read_csv(f0)
    redo = [json.loads(x) for x in fr.read_text().splitlines() if x.strip()] if fr.exists() else []
    out = dict(
        inputs=dict(l2_runs_sha256=sha256(f2), l0_runs_sha256=sha256(f0), l2_rows=int(len(l2)), l0_rows=int(len(l0)),
                    redo_jsonl=redo),
        validity=validity(l2),
        part_d=part_d(l2),
        part_s=part_s(l2),
        l2_vs_l0_agreement=agreement(l2, l0),
        cell_table=cell_table(l2, l0))
    return out


def summary(j: dict) -> str:
    v, d, s, a = j["validity"], j["part_d"], j["part_s"], j["l2_vs_l0_agreement"]
    L = []
    L.append(f"inputs: L2 {j['inputs']['l2_rows']} rows sha256 {j['inputs']['l2_runs_sha256'][:16]}..., "
             f"L0 {j['inputs']['l0_rows']} rows")
    L.append(f"validity: dead_link!=0 rows {v['dead_links_nonzero_rows']}, overload rows {v['overload_true_rows']}, "
             f"cells over 20% overload {len(v['cells_over_20pct_overload'])}, tick_completion min "
             f"{v['tick_completion_min']:.5f}, Part D drop audit violating rows "
             f"{v['part_d_drop_audit']['rows_violating']}/{v['part_d_drop_audit']['rows']}")
    L.append("Part D (one-sided exact McNemar, Holm over 4, alpha 0.05)")
    for r in d["hypotheses"]:
        L.append(f"  {r['name']} b={r['b']} c={r['c']} (both={r['table']['both']} neither={r['table']['neither']}) "
                 f"p_raw={r['p_raw']:.3e} p_holm={r['p_holm']:.3e} pass={r['pass']}")
    for k in ("check_a", "check_b", "check_c"):
        L.append(f"  {k}: holds={d[k]['holds']}  {json.dumps({x: y for x, y in d[k].items() if x != 'holds'})}")
    L.append(f"  rules: {json.dumps({k: x for k, x in d['rules'].items() if k != 'not_covered_by_plan'})}")
    L.append("Part S")
    L.append(f"  S1 holds={s['S1']['holds']} {json.dumps(s['S1']['by_cell'])}")
    L.append(f"  S2 holds={s['S2']['holds']} {json.dumps(s['S2']['by_cell'])}")
    L.append(f"  S3 holds={s['S3']['holds']} {json.dumps({k: x for k, x in s['S3'].items() if k != 'holds'})}")
    L.append(f"L2 vs L0 collided agreement (M5, M5cap12): {a['agree']}/{a['n']} = {a['rate']:.3f} "
             f"(L2 only {a['l2_only']}, L0 only {a['l0_only']}, both {a['both']}, neither {a['neither']})")
    return "\n".join(L)


def main(argv=None) -> None:
    e8_dir = Path(argv[0]) if argv else E8_DIR
    j = analyze(e8_dir)
    (e8_dir / "judgement.json").write_text(json.dumps(j, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    print(summary(j))


if __name__ == "__main__":
    main(sys.argv[1:])
