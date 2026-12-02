"""E11 analysis: does the relative weight of the age-made extra decide the M5 failure, in cells where the sweep never ran?
Plan with every criterion (written before any E11 data): docs/e11-plan.md. Input: results/e11/runs.csv (3500 rows).

Arms in order of DECREASING weight w of the age-made extra in the relaxation: M5 (w = 1, equal weight), w030, w010, w003,
weighted (w = 0.01), plus M0 and M5A (margin-first). For each of the 5 cells, on the cell's PRIMARY ruler (amr: body contact;
drone: min distance below 0.83 d_safe):
  guard 1  the failure is present: rate(M5) - rate(M0) >= 0.30                           (else: cannot be judged)
  guard 2  the comparator works:   M5A is at least "reduces" relative to M0 (E9's rule)   (else: cannot be judged)
  trend    exact one-sided permutation test (Page type) over the 5 ordered arms, paired by seed: events concentrate at high
           w. Holm over a FIXED family of 5 (an undecidable cell enters with p = 1)
  monotone no step to a lower w raises the rate by more than 0.10
  same     weighted (w = 0.01) is at M5A's level: exact unconditional test (every b + c) rejects "paired difference
           >= 0.10" at one-sided 5 % (0.04 + 0.01 for the nuisance bound)
  far      weighted <= M0 + 0.5 (M5 - M0)
  label    supports (trend, monotone, same, far) / partial (trend, monotone, not both same and far) /
           does_not_support (any other informative cell: no trend, or a reversal) / undecidable (a guard fails)
Overall (W-A .. W-U) from the cell labels. The progress block, the transition description, the secondary ruler and the
M5A n_layer_slack share are DESCRIPTIONS and never change a label. Every number in CRITERIA is mirrored in the plan; a test
(tests/test_e11.py) checks the copy.

Usage:  .venv/bin/python experiments/e11_analyze.py [results_dir]     exit 0 = valid, 2 = the set is not a judgement
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import e8_analyze as A8  # noqa: E402  (mcnemar_test, holm, sha256: unchanged E8 code)
import e9_analyze as A9  # noqa: E402  (wilson, paired_interval, repair_status, _git: unchanged E9 code)

E11_DIR = ROOT / "results" / "e11"
PLAN = ROOT / "docs" / "e11-plan.md"
FROZEN = ROOT / "docs" / "e9-frozen.json"  # the lattice spacing is E9's
MANIFEST = ROOT / "docs" / "e11-manifest.json"
FREEZE_TAG = "e11-frozen"
TAG_FILES = ("docs/e11-plan.md", "experiments/e11_analyze.py", "experiments/e9_analyze.py", "experiments/e8_analyze.py")
CODE_PATHS = ("src", "experiments", "pyproject.toml", "docs/e11-plan.md", "docs/e9-frozen.json", "tests/test_e11.py")

SEEDS = list(range(102000, 102100))
WEIGHTS = {"M5": 1.0, "w030": 0.3, "w010": 0.1, "w003": 0.03, "weighted": 0.01}  # decreasing weight = trend order
DOSE = tuple(WEIGHTS)
LOW = "weighted"  # w = 0.01, E10's variant
ARMS = ("M0",) + DOSE + ("M5A",)
M5_BASED = DOSE + ("M5A",)  # arms that differ from M5 only at ticks where the hard QP has no solution
CELLS = ("amr-rendezvous-N20", "amr-lattice-N10", "drone-rendezvous-N10", "drone-rendezvous-N20", "drone-lattice-N10")
PLATFORM = {"amr-rendezvous-N20": "amr", "amr-lattice-N10": "amr", "drone-rendezvous-N10": "drone",
            "drone-rendezvous-N20": "drone", "drone-lattice-N10": "drone"}
PRIMARY = {"amr": "body_contact", "drone": "below_083"}
SECONDARY = {"amr": "below_083", "drone": "body_contact"}
R_BODY = {"amr": 0.54, "drone": 0.07}  # motivation_lib.PLATFORMS (checked in the tests)
D_SAFE = {"amr": 1.3, "drone": 0.30}
N_ROWS = len(SEEDS) * len(CELLS) * len(ARMS)  # 3500

# the numbers the plan block (docs/e11-plan.md, between the CRITERIA markers) must repeat exactly
CRITERIA = {
    "seeds": [102000, 102099],
    "cells": list(CELLS),
    "arms": list(ARMS),
    "infl_weights_decreasing": WEIGHTS,
    "primary_ruler": PRIMARY,
    "secondary_ruler": SECONDARY,
    "below_fraction": 0.83,
    "guard1_delta_min": 0.30,
    "half_line": 0.5,
    "trend_test": "exact one-sided permutation test, Page type: arms exchangeable within a seed under H0; statistic = sum of "
                  "the positions (1 = w 1 ... 5 = w 0.01) of the arms with the event; small = events at high w",
    "reversal_max": 0.10,
    "same_level_delta": 0.10,
    "same_level_method": "exact unconditional test of H0 p_b - p_c >= delta for every b + c (no Wald branch)",
    "exact_alpha": 0.04,
    "exact_nuisance_alpha": 0.01,
    "alpha": 0.05,
    "family_size": 5,
    "min_informative_cells": 2,
    "min_cells_wide_claim": 4,
    "progress_done": 0.5,
    "progress_collapse": 0.5,
    "progress_near": 0.10,
    "transition_threshold_share": 0.5,
}
Z_DESC = 1.96
BELOW = CRITERIA["below_fraction"]

UNIQUE_COLS = ("code_sha", "plan_sha", "frozen_sha", "analysis_sha", "python", "numpy", "scipy", "quadprog", "qpsolvers", "solver")
INFO_COLS = ("git", "git_head")
NEEDED_COLS = ("cell", "arm", "seed", "platform", "scenario", "n", "kappa", "infl_weight", "min_dist", "min_dist_over_dsafe",
               "below_083", "body_contact", "P", "n_solves", "n_infeasible", "n_layer_slack", "code_dirty") + UNIQUE_COLS + INFO_COLS
LABEL_ZH = {"supports": "支持", "partial": "部分", "does_not_support": "不支持", "undecidable": "無法判定"}


# ----------------------------------------------------------------------------------------------- helpers
def sel(df: pd.DataFrame, cell: str, arm: str) -> pd.DataFrame:
    return df[(df.cell == cell) & (df.arm == arm)].sort_values("seed").reset_index(drop=True)


def events(df: pd.DataFrame, cell: str, arm: str, col: str) -> np.ndarray:
    s = sel(df, cell, arm)
    if list(s.seed) != SEEDS:
        raise ValueError(f"{cell} {arm}: seeds are not 102000..102099")
    return s[col].to_numpy(bool)


def analysis_sha() -> str:
    """Same hash as e11_run.analysis_sha: e11_analyze.py, e9_analyze.py, e8_analyze.py as they are now."""
    import hashlib

    h = hashlib.sha256()
    for m in ("e11_analyze", "e9_analyze", "e8_analyze"):
        h.update(m.encode() + b"\0" + hashlib.sha256((ROOT / "experiments" / f"{m}.py").read_bytes()).digest())
    return h.hexdigest()


def file_sha(f: Path) -> str:
    import hashlib

    return hashlib.sha256(f.read_bytes()).hexdigest() if f.exists() else "missing"


# --------------------------------------------------------------------------------------------- statistics
def page_trend_p(ev: np.ndarray) -> dict:
    """Exact one-sided permutation p of a Page-type trend. ``ev`` = (n seeds, K arms) booleans, columns in order of
    DECREASING weight (column 0 = w 1). H0: the K arms are exchangeable within a seed, so the m events of a seed sit on a
    uniformly random m-subset of the K positions; the statistic T = sum over seeds of the sum of the 1-based positions of the
    events is a sum of independent terms, and its null distribution is an exact convolution. Small T = events at high w
    = the alternative. p = P(T_null <= T_obs). No random numbers."""
    ev = np.asarray(ev, bool)
    n, k = ev.shape
    pos = np.arange(1, k + 1)
    t_obs = int((ev * pos[None, :]).sum())
    from itertools import combinations

    dist_by_m = {}
    for m in range(k + 1):
        sums = [sum(c) for c in combinations(pos, m)]
        d = np.zeros(sum(pos) + 1)
        for s_ in sums:
            d[s_] += 1
        dist_by_m[m] = d / d.sum()
    total = np.array([1.0])
    for m in ev.sum(axis=1):
        total = np.convolve(total, dist_by_m[int(m)])
    p = float(total[: t_obs + 1].sum())
    return dict(T_obs=t_obs, p=min(1.0, p), mean_T_null=float((np.arange(len(total)) * total).sum()))


def _diff_pmf(n: int, pb: float, pc: float) -> np.ndarray:
    """pmf of D = b - c over n pairs (index = D + n)."""
    one = np.array([pc, 1.0 - pb - pc, pb])  # D = -1, 0, +1
    out = np.array([1.0])
    for _ in range(n):
        out = np.convolve(out, one)
    return out  # length 2n + 1, index D + n


def noninferior(b: int, c: int, n: int, delta: float | None = None) -> dict:
    """Is weighted (events b = weighted only) at the level of the comparator (c = comparator only), margin ``delta``?
    ALWAYS the exact unconditional test of H0: p_b - p_c >= delta, whatever b + c is (a Wald bound switched on at some b + c
    made (6, 3) fail and (7, 3) pass). D = b - c is trinomial; the p-value is the supremum of P(D <= D_obs) over the nuisance
    p_c at p_b = p_c + delta, restricted to p_b + p_c <= s_u, where s_u is the one-sided 99 % Clopper-Pearson upper bound for
    the discordance rate (b + c out of n; Berger-Boos). Pass if that supremum is <= 0.04 (0.04 + 0.01 = 0.05)."""
    from scipy.stats import beta

    delta = CRITERIA["same_level_delta"] if delta is None else delta
    m, d = b + c, (b - c) / n
    s_u = float(beta.ppf(1.0 - CRITERIA["exact_nuisance_alpha"], m + 1, n - m)) if m < n else 1.0
    pc_max = min((1.0 - delta) / 2.0, (s_u - delta) / 2.0)
    p_sup = 0.0
    if pc_max >= -1e-12:  # an empty null region (s_u < delta) means "difference >= delta" is excluded outright
        grid = list(np.arange(0.0, pc_max + 1e-12, 0.0025)) + [max(pc_max, 0.0)]  # the boundary point is included
        for pc in grid:
            pmf = _diff_pmf(n, pc + delta, pc)
            p_sup = max(p_sup, float(pmf[: (b - c) + n + 1].sum()))
    return dict(method="exact", diff=d, upper95=None, p_sup=p_sup, passes=bool(p_sup <= CRITERIA["exact_alpha"]))


def transition(rates: list[float]) -> dict:
    """DESCRIPTION: where along w = 1 -> 0.01 the rate falls. rates = event rates in the order of DOSE."""
    total = rates[0] - rates[-1]
    steps = [rates[i] - rates[i + 1] for i in range(len(rates) - 1)]
    names = [f"w{WEIGHTS[DOSE[i]]:g}->w{WEIGHTS[DOSE[i + 1]]:g}" for i in range(len(steps))]
    if total <= 0.10:
        return dict(shape="no_effect", total_drop=total, steps=dict(zip(names, steps)))
    k = int(np.argmax(steps))
    share = steps[k] / total
    return dict(shape="threshold" if share >= CRITERIA["transition_threshold_share"] else "gradual", total_drop=total,
                biggest_step=names[k], biggest_step_share=share, steps=dict(zip(names, steps)))


# ------------------------------------------------------------------------------------------- one cell
def evaluate_cell(df: pd.DataFrame, cell: str, col: str) -> dict:
    """Everything about one cell on the event ``col`` that does not need the Holm step (p_raw is the trend p)."""
    ev = {a: events(df, cell, a, col) for a in ARMS}
    n = len(ev["M0"])
    rate = {a: round(float(ev[a].mean()), 9) for a in ARMS}
    r0, r5, rA, rw = rate["M0"], rate["M5"], rate["M5A"], rate[LOW]
    delta = round(r5 - r0, 9)
    g1 = bool(delta >= CRITERIA["guard1_delta_min"])
    st_A = A9.repair_status(rA, r0, r5)
    g2 = st_A in ("eliminates", "reduces")
    reasons = []
    if not g1:
        reasons.append(f"M5 - M0 = {delta:+.2f} < {CRITERIA['guard1_delta_min']:.2f}: no failure to remove on this ruler")
    if not g2:
        reasons.append(f"M5A is '{st_A}' (rate {rA:.2f}; M0 {r0:.2f}, M5 {r5:.2f}): the comparator does not work here")
    mat = np.column_stack([ev[a] for a in DOSE])
    tr = page_trend_p(mat)
    dose_rates = [rate[a] for a in DOSE]
    reversal = round(max(dose_rates[i + 1] - dose_rates[i] for i in range(len(dose_rates) - 1)), 9)
    monotone = bool(reversal <= CRITERIA["reversal_max"] + 1e-12)
    t = A8.mcnemar_test(ev["M5"], ev[LOW])  # descriptive: b = M5 only, c = weighted only
    tw = A8.mcnemar_test(ev[LOW], ev["M5A"])  # b = weighted only, c = M5A only
    ni = noninferior(tw["b"], tw["c"], n)
    lo, hi = A9.paired_interval(tw["b"], tw["c"], n, Z_DESC)
    far = bool(rw <= round(r0 + CRITERIA["half_line"] * (r5 - r0), 9))
    return dict(cell=cell, platform=PLATFORM[cell], event=col, n=n, rates=rate, m0_rate=r0, m5_rate=r5, m5a_rate=rA,
                weighted_rate=rw, delta_m5_m0=delta,
                wilson95={a: A9.wilson(int(ev[a].sum()), n) for a in ARMS},
                guard1_failure_present=g1, guard2_comparator_works=g2, informative=bool(g1 and g2),
                uninformative_reasons=reasons, m5a_status=st_A, weighted_status=A9.repair_status(rw, r0, r5),
                trend=tr, monotone=monotone, largest_reversal=reversal, transition=transition(dose_rates),
                m5_vs_weighted_descriptive=dict(b_m5_only=t["b"], c_weighted_only=t["c"], p_raw=t["p_raw"]),
                weighted_vs_m5a=dict(b_weighted_only=tw["b"], c_m5a_only=tw["c"], diff=ni["diff"],
                                     paired_interval95_two_sided_wald=(lo, hi), noninferiority=ni),
                same_level_as_m5a=ni["passes"], weighted_far_below_m5=far, p_raw=tr["p"])


def label_cells(results: list[dict], holm: bool = True) -> None:
    """Primary: Holm over the FIXED family of 5 (an uninformative cell enters with p = 1, so the family size stays 5).
    Secondary (holm=False): unadjusted p <= alpha, descriptive only."""
    alpha = CRITERIA["alpha"]
    p = [r["p_raw"] if r["informative"] else 1.0 for r in results]
    if holm:
        if len(results) != CRITERIA["family_size"]:
            raise ValueError("the family has a fixed size")
        adj, rej = A8.holm(p, alpha)
    else:
        adj, rej = p, [x <= alpha for x in p]
    for r, ad, rj in zip(results, adj, rej):
        r["p_adjusted"], r["trend_passes"] = ad, bool(rj)
        if not r["informative"]:
            r["label"] = "undecidable"
        elif rj and r["monotone"] and r["same_level_as_m5a"] and r["weighted_far_below_m5"]:
            r["label"] = "supports"
        elif rj and r["monotone"]:
            r["label"] = "partial"
        else:
            r["label"] = "does_not_support"


# ------------------------------------------------------------------------------------------- progress
def progress_block(df: pd.DataFrame, cell: str) -> dict:
    """DESCRIPTION: share of runs with P >= 0.5 per arm; collapse = below half of M0's share; weighted against M5A."""
    done = {a: sel(df, cell, a).P.to_numpy(float) >= CRITERIA["progress_done"] for a in ARMS}
    sh = {a: float(done[a].mean()) for a in ARMS}
    t = A8.mcnemar_test(done[LOW], done["M5A"])  # b = weighted completes and M5A does not
    n = len(done["M0"])
    d = round((t["b"] - t["c"]) / n, 9)
    near = CRITERIA["progress_near"]
    rel = "similar_to_m5a" if abs(d) <= near else ("weighted_loses_more" if d < 0 else "weighted_loses_less")
    med = {a: float(np.median(sel(df, cell, a).P.to_numpy(float))) for a in ARMS}
    return dict(cell=cell, completion=sh, collapse={a: bool(sh[a] < CRITERIA["progress_collapse"] * sh["M0"]) for a in ARMS},
                median_P=med, weighted_minus_m5a=d, weighted_vs_m5a_interval95=A9.paired_interval(t["b"], t["c"], n, Z_DESC),
                relation=rel)


# ------------------------------------------------------------------------------------------- overall
SENTENCES = {
    "W-A": "在新格（至少四格有資訊，含兩種機型）失效率隨「多加那段的放鬆權重」下降而不增（趨勢檢定通過、沒有明顯反轉），權重 1/100 的臂降到與 "
           "margin-first 同級：論文可以寫成「多加的那一段在放鬆時的分量降到足夠小時，失效降到 margin-first 的水準」；「分量越小，失效越少」只能用於下面形狀註記為漸變的格。尺：倉儲車為機身接觸，"
           "無人機為最近距離低於 0.83 倍安全距離（不是機身接觸）。限模擬、這五格、這五個權重（原距離列權重 ρ 不動）；"
           "仍不可寫成因果的證明或建議的設計。",
    "W-B": "有資訊的格（至少兩格）都支持，但有資訊的格不到四格或只有一種機型：只能寫已支持的格（尺：倉儲車機身接觸，無人機 0.83 倍安全距離），"
           "沒有資訊的格照實寫「無法判定」，不外推到另一機型。",
    "W-P": "至少一格的失效率隨權重單調下降，但權重 1/100 的臂沒有到 margin-first 的水準（或沒有降到 M5 與 M0 的中線以下），且沒有格不單調：寫「減輕」，"
           "不寫「同級」；列出是哪幾格與各權重的比例。",
    "W-N": "至少一格的失效率不隨權重下降而不增（趨勢檢定沒通過，或有明顯反轉）：論文必須把「讓步的相對權重決定失效」限定在有單調趨勢的格，"
           "並列出沒有的格；「相對權重決定結果」那一句降為觀察。若反轉發生在 M5 到 w = 0.3 這一步，該步包含 QP 寫法的改變，不能讀成權重的反例。",
    "W-U": "有資訊的格不到兩格（M5 沒有失效，或比較臂 M5A 沒有作用）：不下結論。",
}
FIRST_STEP = f"w{WEIGHTS[DOSE[0]]:g}->w{WEIGHTS[DOSE[1]]:g}"  # M5 -> w030: this step also changes the way the QP is written
SHAPE_ZH = {"gradual": "漸變", "threshold": "門檻型", "no_effect": "沒有效果"}
NO_COLLAPSE_NOTE = "進度：沒有「支持」格的 weighted（1/100）伴隨進度崩。"
COLLAPSE_NOTE = "進度：下列「支持」格的 weighted（1/100）伴隨進度崩（完成比例低於 M0 的一半），在這些格「失效降低」包含沒走到，不得寫成修好：{cells}。"


def shape_note(labels: dict, transitions: dict | None) -> tuple[str, list]:
    """Mandatory shape note for the 'supports' cells (appended to W-A and W-B): the shape and the largest single step; a warning
    when the drop is mostly the first step (QP rewrite) or a threshold elsewhere; and where "the smaller the weight, the fewer
    failures" may be written (gradual cells only)."""
    sup = [c for c in CELLS if labels.get(c) == "supports"]
    if not sup or not transitions:
        return "", []
    parts, warn, gradual = [], [], []
    for c in sup:
        t = transitions[c]
        if t["shape"] == "no_effect":
            parts.append(f"{c}：{SHAPE_ZH['no_effect']}")
            continue
        parts.append(f"{c}：{SHAPE_ZH[t['shape']]}，最大單步 {t['biggest_step']}（占總降幅 {t['biggest_step_share']:.0%}）")
        if t["shape"] == "gradual":
            gradual.append(c)
        elif t["biggest_step"] == FIRST_STEP:
            warn.append(f"{c} 的落差主要出現在 M5 到 w = 0.3 這一步，這一步包含 QP 寫法的改變，不能讀成權重的效果")
        else:
            warn.append(f"{c} 的失效率只有在「{t['biggest_step']}」這一步才明顯下降，沒有逐步下降的證據")
    note = ("形狀註記（強制）：" + "；".join(parts) + "。"
            + ("".join(w + "。" for w in warn))
            + "「分量越小，失效越少」只能用於形狀為漸變的格：" + ("、".join(gradual) if gradual else "沒有") + "。")
    return note, warn


def overall(labels: dict, collapse_cells=(), transitions: dict | None = None) -> dict:
    """labels = {cell: label}; collapse_cells = cells whose weighted (w = 0.01) arm shows a progress collapse. Exclusive and
    exhaustive (plan, section 5.4)."""
    inf = {c: l for c, l in labels.items() if l != "undecidable"}
    n_s = sum(l == "supports" for l in inf.values())
    n_p = sum(l == "partial" for l in inf.values())
    n_n = sum(l == "does_not_support" for l in inf.values())
    plats = {PLATFORM[c] for c in inf}
    if len(inf) < CRITERIA["min_informative_cells"]:
        code = "W-U"
    elif n_n >= 1:
        code = "W-N"
    elif n_p >= 1:
        code = "W-P"
    elif len(inf) >= CRITERIA["min_cells_wide_claim"] and plats == {"amr", "drone"}:
        code = "W-A"
    else:
        code = "W-B"
    bad = sorted(c for c in collapse_cells if labels.get(c) == "supports")
    note = COLLAPSE_NOTE.format(cells="、".join(bad)) if bad else NO_COLLAPSE_NOTE
    shape, warn = shape_note(labels, transitions) if code in ("W-A", "W-B") else ("", [])
    return dict(code=code, n_informative=len(inf), n_supports=n_s, n_partial=n_p, n_does_not_support=n_n,
                platforms_informative=sorted(plats), progress_collapse_in_supports=bad, shape_warnings=warn,
                text=SENTENCES[code] + shape + note)


# ------------------------------------------------------------------------------------------- validity
def _git(*args) -> tuple:
    return A9._git(*args)


def manifest_problems(csv: Path, manifest: Path, n_rows: int) -> list:
    if not manifest.exists():
        return [f"{manifest} not found: write it with `e11_run.py manifest` after the batch and commit it before the analysis"]
    try:
        m = json.loads(manifest.read_text())
    except Exception as ex:  # noqa: BLE001
        return [f"{manifest} unreadable: {ex!r}"]
    prob = []
    if m.get("sha256") != A8.sha256(csv):
        prob.append("the results CSV's sha256 is not the one in the manifest: the CSV changed after the manifest was written")
    if m.get("rows") != n_rows:
        prob.append(f"the manifest says {m.get('rows')} rows, the CSV has {n_rows}")
    return prob


def git_problems(manifest: Path, heads=()) -> list:
    """The tag exists; the plan and analysis files are the tag's; the manifest is committed; and for every git_head recorded in
    the rows, the code paths do not differ between that commit and the tag (a check that can be made AFTER the run)."""
    prob = []
    if _git("rev-parse", "-q", "--verify", f"refs/tags/{FREEZE_TAG}")[0] != 0:
        prob.append(f"git tag {FREEZE_TAG} not found (plan section 10)")
    else:
        rc, changed = _git("diff", "--name-only", FREEZE_TAG, "--", *TAG_FILES)
        if rc != 0 or changed:
            prob.append(f"files differ from tag {FREEZE_TAG}: {changed.split() if changed else 'git diff failed'}")
        for h in heads:
            rc, changed = _git("diff", "--name-only", FREEZE_TAG, str(h), "--", *CODE_PATHS)
            if rc != 0 or changed:
                prob.append(f"the rows were produced at git_head {str(h)[:10]}, whose code differs from tag {FREEZE_TAG}: "
                            f"{changed.split() if changed else 'git diff failed'}")
    try:
        rel = str(manifest.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return prob + [f"{manifest} is outside the repository: cannot check that it is committed"]
    rc, _ = _git("ls-files", "--error-unmatch", rel)
    if rc != 0:
        prob.append(f"{rel} is not committed")
    elif _git("status", "--porcelain", "--", rel)[1]:
        prob.append(f"{rel} has uncommitted changes")
    return prob


def invariant_problems(df: pd.DataFrame) -> list:
    """M5, M5A and every weighted arm differ ONLY at ticks where the hard QP has no solution. So in a run where M5 never had an
    unsolvable tick, every one of them must have the same min_dist, P and n_solves and no unsolvable tick either. A violation
    means an arm was built on the wrong base or the pairing is broken."""
    prob = []
    m5 = df[df.arm == "M5"].set_index(["cell", "seed"])
    quiet = m5.index[(m5.n_infeasible == 0).to_numpy()]
    if not len(quiet):
        return prob
    for arm in M5_BASED:
        if arm == "M5":
            continue
        x = df[df.arm == arm].set_index(["cell", "seed"]).reindex(quiet)
        y = m5.loc[quiet]
        for col in ("min_dist", "P", "n_solves"):
            if not np.array_equal(x[col].to_numpy(float), y[col].to_numpy(float)):
                prob.append(f"{arm} differs from M5 in {col} in a run where M5 had no unsolvable tick")
        if (x.n_infeasible.to_numpy(float) != 0).any():
            prob.append(f"{arm} has unsolvable ticks in a run where M5 had none")
    return prob


def validity(df: pd.DataFrame, extra=(), current: dict | None = None, kappa: float | None = None) -> dict:
    """Problems that make the whole set 'not a judgement' (plan section 7). Collected, not raised, so all show."""
    missing_cols = [c for c in NEEDED_COLS if c not in df.columns]
    if missing_cols:
        return dict(valid=False, problems=[f"missing columns {missing_cols}"], n_rows=int(len(df)))
    prob = list(extra)
    if len(df) != N_ROWS:
        prob.append(f"{len(df)} rows, plan has {N_ROWS}")
    if current is not None:
        for c in ("plan_sha", "frozen_sha", "analysis_sha"):
            if set(map(str, df[c].unique())) != {current[c]}:
                prob.append(f"the rows' {c} is not the hash of the current file: it changed after the run started")
    dup = df[df.duplicated(["cell", "arm", "seed"], keep=False)]
    if len(dup):
        prob.append(f"{len(dup)} rows share a (cell, arm, seed) key, e.g. {dup[['cell', 'arm', 'seed']].head(3).values.tolist()}")
    have = set(zip(df.cell, df.arm, df.seed.astype(int)))
    exp = {(c, a, s) for c in CELLS for a in ARMS for s in SEEDS}
    miss, ext = sorted(exp - have), sorted(have - exp)
    if miss:
        prob.append(f"{len(miss)} planned runs missing, e.g. {miss[:3]}")
    if ext:
        prob.append(f"{len(ext)} rows outside the plan (cell/arm/seed), e.g. {ext[:3]}")
    if sorted(df.seed.astype(int).unique()) != SEEDS:
        prob.append("seeds are not exactly 102000..102099")
    for c in UNIQUE_COLS:
        vals = sorted(map(str, df[c].unique()))
        if len(vals) != 1:
            prob.append(f"column {c} has {len(vals)} different values {vals[:4]}")
    if "unknown" in set(map(str, df.quadprog.unique())) | set(map(str, df.qpsolvers.unique())):
        prob.append("quadprog or qpsolvers version unknown")
    if set(map(str, df.solver.unique())) != {"quadprog"}:
        prob.append(f"QP solver is not quadprog: {sorted(map(str, df.solver.unique()))}")
    if df.code_dirty.astype(bool).any():
        prob.append("some rows were produced with uncommitted changes (code_dirty)")
    num = ["min_dist", "min_dist_over_dsafe", "P", "n_infeasible", "n_solves"]
    bad = df[num].isna().any(axis=1) | ~np.isfinite(df[num].to_numpy(float)).all(axis=1)
    if bad.any():
        prob.append(f"{int(bad.sum())} rows have NaN/inf in min_dist, P, n_solves or n_infeasible")
    if df[["below_083", "body_contact"]].isna().any(axis=None):
        prob.append("empty below_083 / body_contact fields")
    else:
        if (df.below_083.astype(bool) != (df.min_dist_over_dsafe < BELOW)).any():
            prob.append("below_083 does not equal (min_dist / d_safe < 0.83) in some rows")
        plat = df.cell.map(PLATFORM)
        want = df.min_dist < 2 * plat.map(R_BODY) - 1e-9
        if (df.body_contact.astype(bool) != want).any():
            prob.append("body_contact does not equal (min_dist < 2 r_body) in some rows")
    for r in df.drop_duplicates(["cell"]).itertuples():
        if r.cell not in PLATFORM:
            continue
        scen = "lattice" if "lattice" in r.cell else "rendezvous"
        n = int(r.cell.rsplit("N", 1)[1])
        if (r.platform, r.scenario, int(r.n)) != (PLATFORM[r.cell], scen, n):
            prob.append(f"{r.cell}: platform/scenario/n columns say {(r.platform, r.scenario, r.n)}")
    lat = df[df.scenario == "lattice"]
    if kappa is not None and len(lat) and not np.allclose(lat.kappa.astype(float), float(kappa)):
        prob.append(f"lattice rows were run with kappa {sorted(lat.kappa.unique())}, E9's frozen file says {kappa}")
    for a in ARMS:  # the infl_weight column says what the arm is
        w = df[df.arm == a].infl_weight.astype(float)
        want_w = WEIGHTS.get(a)
        if want_w is None:
            if w.notna().any():
                prob.append(f"arm {a}: infl_weight should be empty")
        elif not np.allclose(w.to_numpy(), want_w):
            prob.append(f"arm {a}: infl_weight is not {want_w}")
    if not prob:
        prob.extend(invariant_problems(df))
    return dict(valid=not prob, problems=prob, n_rows=int(len(df)), n_expected=N_ROWS,
                provenance={c: sorted(map(str, df[c].unique())) for c in UNIQUE_COLS + INFO_COLS})


# ------------------------------------------------------------------------------------------------ main
def analyze(e11_dir: Path = E11_DIR, plan_path: Path = PLAN, frozen_path: Path = FROZEN, manifest_path: Path = MANIFEST,
            git_checks: bool = True, recompute: bool = False) -> dict:
    """git_checks=False only in tests on synthetic data (they have no tag and no committed manifest)."""
    f = e11_dir / "runs.csv"
    df = pd.read_csv(f)
    kappa = json.loads(frozen_path.read_text()).get("kappa") if frozen_path.exists() else None
    current = dict(plan_sha=file_sha(plan_path), frozen_sha=file_sha(frozen_path), analysis_sha=analysis_sha())
    if not git_checks and recompute:
        # Public copy: the plan and this script were reworded (no numbers or criteria changed), so their hashes no
        # longer match the ones recorded in the rows. Check against the recorded values and say so in the output.
        current = dict(current, plan_sha=str(df.plan_sha.iloc[0]), analysis_sha=str(df.analysis_sha.iloc[0]))
    heads = sorted(map(str, df.git_head.unique())) if "git_head" in df.columns else []
    extra = manifest_problems(f, manifest_path, int(len(df))) + (git_problems(manifest_path, heads) if git_checks else [])
    v = validity(df, extra, current, kappa)
    out = dict(inputs=dict(runs_sha256=A8.sha256(f), rows=int(len(df)), manifest=A9.rel_to_root(manifest_path), git_checks=git_checks),
               validity=v, hashes_now=current, criteria=CRITERIA)
    if not v["valid"]:
        out.update(judgement_valid=False, verdict="invalid", note="the set is not valid (plan section 7): no judgement is made")
        return out
    out["judgement_valid"] = True
    prim = [evaluate_cell(df, c, PRIMARY[PLATFORM[c]]) for c in CELLS]
    label_cells(prim, holm=True)
    sec = [evaluate_cell(df, c, SECONDARY[PLATFORM[c]]) for c in CELLS]
    label_cells(sec, holm=False)
    labels = {r["cell"]: r["label"] for r in prim}
    prog = [progress_block(df, c) for c in CELLS]
    collapse = [p["cell"] for p in prog if p["collapse"][LOW]]
    ov = overall(labels, collapse, {r["cell"]: r["transition"] for r in prim})
    out.update(primary=prim, secondary_descriptive=sec, labels=labels, overall=ov, progress=prog, verdict=ov["code"],
               arm_table=arm_table(df))
    return out


def arm_table(df: pd.DataFrame) -> list[dict]:
    rows = []
    for c in CELLS:
        for a in ARMS:
            s = sel(df, c, a)
            r = dict(cell=c, arm=a, n=len(s), body_contact=float(s.body_contact.astype(bool).mean()),
                     below_083=float(s.below_083.astype(bool).mean()), min_dist_median_over_dsafe=float(s.min_dist_over_dsafe.median()),
                     mean_infeasible_ticks=float(s.n_infeasible.mean()), completion=float((s.P >= CRITERIA["progress_done"]).mean()))
            if a == "M5A":  # how often margin-first fell back to the all-rows slack (the only way it can differ from weighted)
                r.update(n_layer_slack_run_share=float((s.n_layer_slack > 0).mean()), n_layer_slack_mean=float(s.n_layer_slack.mean()))
            rows.append(r)
    return rows


def summary(j: dict) -> str:
    v = j["validity"]
    if not j["judgement_valid"]:
        return "NOT A JUDGEMENT: " + "; ".join(v["problems"])
    L = [f"valid: {v['n_rows']} rows, code {v['provenance']['code_sha'][0][:12]}",
         "Primary ruler (amr: body contact; drone: below 0.83 d_safe); rates by weight w of the age-made extra; trend = exact Page-type "
         "permutation p, Holm over 5"]
    for r in j["primary"]:
        rt = r["rates"]
        L.append(f"  {r['cell']:22s} {r['event']:12s} M0 {rt['M0']:.2f} | w=1 (M5) {rt['M5']:.2f} w=.3 {rt['w030']:.2f} w=.1 {rt['w010']:.2f} "
                 f"w=.03 {rt['w003']:.2f} w=.01 {rt['weighted']:.2f} | M5A {rt['M5A']:.2f} | trend p_holm={r['p_adjusted']:.2e} "
                 f"monotone={r['monotone']} (reversal {r['largest_reversal']:+.2f}) same_as_M5A={r['same_level_as_m5a']} "
                 f"[{r['weighted_vs_m5a']['noninferiority']['method']}] shape={r['transition']['shape']} -> {r['label']}"
                 + ("" if r["informative"] else f" ({'; '.join(r['uninformative_reasons'])})"))
    o = j["overall"]
    L.append(f"Overall: {o['code']} ({o['n_supports']} supports, {o['n_partial']} partial, {o['n_does_not_support']} does not support, "
             f"{o['n_informative']} informative cells)")
    L.append("  " + o["text"])
    L.append("Secondary ruler (descriptive, unadjusted)")
    for r in j["secondary_descriptive"]:
        rt = r["rates"]
        L.append(f"  {r['cell']:22s} {r['event']:12s} M0 {rt['M0']:.2f} M5 {rt['M5']:.2f} w=.3 {rt['w030']:.2f} w=.1 {rt['w010']:.2f} "
                 f"w=.03 {rt['w003']:.2f} w=.01 {rt['weighted']:.2f} M5A {rt['M5A']:.2f} -> {r['label']}")
    L.append("Progress (share with P >= 0.5; description)")
    for p in j["progress"]:
        c = p["completion"]
        L.append(f"  {p['cell']:22s} " + " ".join(f"{a} {c[a]:.2f}" for a in ARMS)
                 + f" | weighted - M5A {p['weighted_minus_m5a']:+.2f} -> {p['relation']}")
    L.append("M5A fell back to the all-rows slack (n_layer_slack > 0), share of runs: "
             + ", ".join(f"{t['cell']} {t['n_layer_slack_run_share']:.2f}" for t in j["arm_table"] if t["arm"] == "M5A"))
    return "\n".join(L)


def _jsonable(o):
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(f"not serialisable: {type(o)}")


def main(argv=None) -> int:
    # --no-git-checks: recompute from the shipped tables in a copy of this code without the private development
    # history (no freeze tag). The output then goes to analysis_recomputed.* and says it is not the frozen judgement.
    argv = list(argv or [])
    git_checks = "--no-git-checks" not in argv
    argv = [a for a in argv if a != "--no-git-checks"]
    d = Path(argv[0]) if argv else E11_DIR
    j = analyze(d, PLAN, FROZEN, MANIFEST, git_checks=git_checks, recompute=not git_checks)
    (d / ("analysis.json" if git_checks else "analysis_recomputed.json")).write_text(json.dumps(j, indent=1, sort_keys=True, ensure_ascii=False, default=_jsonable) + "\n")
    text = summary(j)
    (d / ("analysis.md" if git_checks else "analysis_recomputed.md")).write_text("```\n" + text + "\n```\n")
    print(text)
    return 0 if j["judgement_valid"] else 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
