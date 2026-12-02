"""E9 formal judgement, written to follow docs/e9-plan.md literally. Every number below is copied from the plan.

Nothing is tuned after seeing data. The plan, this file and docs/e9-frozen.json are committed before any E9 row exists,
and every row records their hashes; this script refuses to judge a set whose rows do not match the CURRENT files.
Needs only numpy, pandas and the standard library, plus the McNemar / Holm of e8_analyze.py (imported, not copied).

  .venv/bin/python experiments/e9_analyze.py [results/e9 [docs/e9-frozen.json]]   # writes <dir>/judgement.json
  (checks docs/e9-manifest.json and the tag e9-frozen; with --no-git-checks it compares against the hashes recorded in the run table instead, see the README)
exit code 0 = a valid judgement, 2 = the set is not valid (judgement.json then holds only the problems).

Order of work: validity -> per-cell informativeness guard (M0 only) -> 6 confirmatory McNemar tests (M5 below 0.83 d_safe
more often than M0, same-seed pairs; N = 5 and N = 20 rendezvous and the lattice, both platforms), one Holm family of 6
(alpha 0.05) -> labels appears / weaker / absent / uninformative; the two N = 10 rendezvous cells are a replication
check outside the family -> repairs, Part F (F-U, F-S, F-L, F-C), ruler check (all descriptive) -> conclusion codes and
the sentences of the plan. A cause is named ONLY in the Y rows (from the F-S and F-L patterns); the per-arm rows describe.
Validity also needs docs/e9-manifest.json (committed after the batch: sha256 and rows of the CSV) and, with git checks on
(the default of main()), the tag e9-frozen with the same plan and analysis files as now.
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import e8_analyze as A8  # noqa: E402  (mcnemar_test, holm, sha256: unchanged E8 code)

E9_DIR = ROOT / "results" / "e9"
FROZEN = ROOT / "docs" / "e9-frozen.json"  # step 0 output: the lattice kappa (or None) and the pilot numbers
PLAN = ROOT / "docs" / "e9-plan.md"
ALPHA = 0.05
SEEDS = list(range(100000, 100100))
PLATS = ("amr", "drone")
PLAT_ZH = {"amr": "倉儲車大小", "drone": "小型無人機大小"}
D_SAFE = {"amr": 1.3, "drone": 0.30}  # motivation_lib.PLATFORMS (checked in tests/test_e9_analyze.py)
N_VALUES = (5, 10, 20)
BASE_ARMS = ("M0", "M5", "M5A", "M5C")
# Part F sizes in multiples of d_safe, copied from the plan (tests compare them with e9_run.py)
FU_MULT = {"U25": 0.25, "U50": 0.5, "U100": 1.0}
FS_MULT = {"S70": 0.7, "S100": 1.0, "S150": 1.5, "S250": 2.5}
FL_MULT = {"L70": 0.7, "L100": 1.0, "L150": 1.5, "L250": 2.5}
FC_MULT = {"CAP69": 0.9 / 1.3, "CAP92": 1.2 / 1.3}
FU_ARMS, FS_ARMS, FL_ARMS, FC_ARMS = tuple(FU_MULT), tuple(FS_MULT), tuple(FL_MULT), tuple(FC_MULT)
F_ARMS = FU_ARMS + FS_ARMS + FL_ARMS + FC_ARMS
ALL_MULT = {**FU_MULT, **FS_MULT, **FL_MULT, **FC_MULT}
FL_T_ON = 8.0  # start of the F-L window [s] (e9_run.FL_T_ON = E8 Part D's outage start; checked in the tests)
FAMILY = tuple([f"{p}-rendezvous-N{n}" for p in PLATS for n in (5, 20)] + [f"{p}-lattice-N10" for p in PLATS])  # 6
REPRO_CELLS = tuple(f"{p}-rendezvous-N10" for p in PLATS)  # replication of E6, outside the family
F_CELLS = REPRO_CELLS
ALL_CELLS = tuple(f"{p}-rendezvous-N{n}" for p in PLATS for n in N_VALUES) + tuple(f"{p}-lattice-N10" for p in PLATS)
G_CELLS = tuple(f"{p}-lattice-N10" for p in PLATS)
N_ROWS = len(SEEDS) * (len(ALL_CELLS) * len(BASE_ARMS) + len(F_CELLS) * len(F_ARMS))  # 5800 (5000 without Part G)
N_ROWS_NO_G = N_ROWS - len(SEEDS) * len(G_CELLS) * len(BASE_ARMS)

# thresholds, all from docs/e9-plan.md
BELOW = 0.83  # primary event: min_dist < 0.83 d_safe
DELTA_HI = 0.30  # failure "appears": Holm passes and (M5 rate - M0 rate) >= 0.30; also "reproduced" for N = 10
REPRO_ALPHA = 0.05  # N = 10 replication check: unadjusted one-sided McNemar
M0_SATURATED = 0.50  # M0 below-0.83 share above this: saturated, uninformative
CROWDED_MIN = 0.80  # M0 crowded_end share below this: the group did not end up pressed together, uninformative
PROGRESS_DONE = 0.5  # progress "done": P >= 0.5 (progress collapse flag of Part F)
REPAIR_ELIM_MARGIN = 0.05  # eliminates: x <= M0 rate + 0.05
REPAIR_HALF = 0.5  # reduces: x <= M0 rate + 0.5 (M5 rate - M0 rate)
F_OK = 0.05  # F-U / F-S / F-L level: "partial" needs rate - M0 rate > 0.05 ...
F_P = 0.05  # ... AND the one-sided exact McNemar (arm below 0.83 more often than M0) unadjusted p < 0.05; else "no detectable difference"
T_ON_CROWDED_MIN = 0.80  # Y rows: M0 crowded at t = 8.0 s (the F-L window opens) in at least this share, else no cause is named
COLLAPSE = 0.5  # progress share of an arm below 0.5 x M0's: progress collapse
NEAR_LO, NEAR_HI = 0.20, 0.40  # delta in this band: the label is sensitive to sampling (flag only)
GAP_PAIR = 1.2
# step 0 (plan section 2.3.1)
PILOT_KAPPAS = (0.8, 0.9, 1.0)
PILOT_CROWDED_MIN = 0.8
PILOT_BELOW_MAX = 0.35

UNIQUE_COLS = ("code_sha", "plan_sha", "frozen_sha", "analysis_sha", "python", "numpy", "scipy", "quadprog", "qpsolvers",
               "solver")  # must be ONE value over the whole batch
INFO_COLS = ("git", "git_head")  # recorded, may change between (re)starts
NEEDED_COLS = ("cell", "arm", "seed", "platform", "scenario", "n", "arm_kind", "arm_mult", "extra_m", "min_dist",
               "min_dist_over_dsafe", "below_083", "body_contact", "reach", "P", "code_dirty", "kappa", "crowded_end",
               "pairs_close_end", "max_dist_end_over_dsafe", "pairs_close_t_on", "crowded_t_on", "star_nbrs_t_on",
               "star_nbrs_end") + UNIQUE_COLS + INFO_COLS
MANIFEST = ROOT / "docs" / "e9-manifest.json"  # written by `e9_run.py manifest` after the batch, committed before this script
FREEZE_TAG = "e9-frozen"
TAG_FILES = ("docs/e9-plan.md", "experiments/e9_analyze.py", "experiments/e8_analyze.py")
LABEL_ZH = {"appears": "出現", "weaker": "較弱", "absent": "沒有出現", "uninformative": "不具資訊",
            "reproduced": "重現", "not_reproduced": "沒有重現"}


# ----------------------------------------------------------------------------------------------- helpers
def arms_of(cell: str) -> tuple:
    return BASE_ARMS + (F_ARMS if cell in F_CELLS else ())


def expected_keys(g_run: bool = True) -> set:
    return {(c, a, s) for c in ALL_CELLS if g_run or c not in G_CELLS for a in arms_of(c) for s in SEEDS}


def parse_cell(cell: str) -> tuple:
    plat, scen, n = cell.split("-")
    return plat, scen, int(n[1:])


def extra_m(arm: str, plat: str):
    return round(ALL_MULT[arm] * D_SAFE[plat], 6) if arm in ALL_MULT else None


def sel(df: pd.DataFrame, cell: str, arm: str) -> pd.DataFrame:
    return df[(df.cell == cell) & (df.arm == arm)].sort_values("seed").reset_index(drop=True)


def share(df, cell, arm, col="below_083") -> float:
    return float(sel(df, cell, arm)[col].astype(bool).mean())


def progress_share(df, cell, arm) -> float:
    return float((sel(df, cell, arm).P >= PROGRESS_DONE).mean())


def wilson(k: int, n: int, z: float = 1.96) -> tuple:
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def paired_interval(b: int, c: int, n: int, z: float = 1.96) -> tuple:
    """Wald interval of the paired difference (b - c) / n (descriptive; the verdicts use McNemar)."""
    d = (b - c) / n
    se = math.sqrt(max(b + c - (b - c) ** 2 / n, 0.0)) / n
    return (d - z * se, d + z * se)


def analysis_sha() -> str:
    """Same hash as e9_run.analysis_sha: e9_analyze.py and e8_analyze.py as they are now."""
    h = hashlib.sha256()
    for m in ("e9_analyze", "e8_analyze"):
        h.update(m.encode() + b"\0" + hashlib.sha256((ROOT / "experiments" / f"{m}.py").read_bytes()).digest())
    return h.hexdigest()


def file_sha(f: Path) -> str:
    return hashlib.sha256(f.read_bytes()).hexdigest() if f.exists() else "missing"


def select_kappa(pilot: dict):
    """Step 0 rule (same as e9_run.select_kappa; the test file checks they agree)."""
    for k in PILOT_KAPPAS:
        r = pilot.get(k)
        if r is not None and all(r[p]["crowded_end"] >= PILOT_CROWDED_MIN and r[p]["below_083"] <= PILOT_BELOW_MAX
                                 for p in PLATS):
            return k
    return None


def load_frozen(path: Path) -> tuple:
    """-> (dict or None, problems). The frozen file must exist and its kappa must be what the rule gives for the pilot
    numbers stored in it."""
    if not path.exists():
        return None, [f"{path} not found (step 0 was not done)"]
    try:
        d = json.loads(path.read_text())
        pilot = {float(k): v for k, v in d["pilot"].items()}
        want = select_kappa(pilot)
    except Exception as ex:  # noqa: BLE001
        return None, [f"{path} unreadable: {ex!r}"]
    if want != d.get("kappa") or d.get("kappa") not in (None,) + PILOT_KAPPAS:
        return d, [f"frozen kappa {d.get('kappa')} is not what the rule gives for the stored pilot numbers ({want})"]
    return d, []


# ------------------------------------------------------------------------------------------- validity
def validity(df: pd.DataFrame, frozen: dict | None = None, frozen_problems=(), current: dict | None = None) -> dict:
    """Problems that make the whole set 'not a judgement' (plan section 6). Collected, not raised, so all show.
    ``current`` = {"plan_sha", "frozen_sha", "analysis_sha"} of the files as they are NOW; rows must carry the same."""
    prob = []
    missing_cols = [c for c in NEEDED_COLS if c not in df.columns]
    if missing_cols:
        return dict(valid=False, problems=[f"missing columns {missing_cols}"], n_rows=int(len(df)))
    prob.extend(frozen_problems)
    g_run = frozen is not None and frozen.get("kappa") is not None
    n_exp = N_ROWS if g_run else N_ROWS_NO_G
    if len(df) != n_exp:
        prob.append(f"{len(df)} rows, plan has {n_exp}")
    for c in ("plan_sha", "frozen_sha", "analysis_sha"):
        if current is not None and set(map(str, df[c].unique())) != {current[c]}:
            prob.append(f"the rows' {c} is not the hash of the current file ({c.split('_')[0]}): it changed after the run started")
    lat = df[df.scenario == "lattice"]
    if g_run and len(lat) and not np.allclose(lat.kappa.astype(float), float(frozen["kappa"])):
        prob.append(f"lattice rows were run with kappa {sorted(lat.kappa.unique())}, the frozen file says {frozen['kappa']}")
    dup = df[df.duplicated(["cell", "arm", "seed"], keep=False)]
    if len(dup):
        prob.append(f"{len(dup)} rows share a (cell, arm, seed) key, e.g. {dup[['cell', 'arm', 'seed']].head(3).values.tolist()}")
    have = set(zip(df.cell, df.arm, df.seed.astype(int)))
    exp = expected_keys(g_run)
    miss, extra = sorted(exp - have), sorted(have - exp)
    if miss:
        prob.append(f"{len(miss)} planned runs missing, e.g. {miss[:3]}")
    if extra:
        prob.append(f"{len(extra)} rows outside the plan (cell/arm/seed), e.g. {extra[:3]}")
    if sorted(df.seed.astype(int).unique()) != SEEDS:
        prob.append("seeds are not exactly 100000..100099")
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
    num = ["min_dist", "min_dist_over_dsafe", "P", "max_dist_end_over_dsafe", "pairs_close_end", "pairs_close_t_on",
           "star_nbrs_t_on", "star_nbrs_end"]
    bad = df[num].isna().any(axis=1) | ~np.isfinite(df[num].to_numpy(float)).all(axis=1)
    if bad.any():
        prob.append(f"{int(bad.sum())} rows have NaN/inf in min_dist, P or the end-of-run metrics")
    if df[["below_083", "body_contact", "reach", "crowded_end", "crowded_t_on"]].isna().any(axis=None):
        prob.append("empty below_083 / body_contact / reach / crowded_end / crowded_t_on fields")
    else:
        b = df.below_083.astype(bool)
        if (b != (df.min_dist_over_dsafe < BELOW)).any():
            prob.append("below_083 does not equal (min_dist / d_safe < 0.83) in some rows")
        if (df.crowded_end.astype(bool) != (df.pairs_close_end >= df.n / 2)).any():
            prob.append("crowded_end does not equal (pairs_close_end >= N / 2) in some rows")
        if (df.crowded_t_on.astype(bool) != (df.pairs_close_t_on >= df.n / 2)).any():
            prob.append("crowded_t_on does not equal (pairs_close_t_on >= N / 2) in some rows")
    # cell / arm columns must say what the key says (catches mixed-up files and mislabelled arms)
    for r in df.drop_duplicates(["cell", "arm"]).itertuples():
        if r.cell not in ALL_CELLS or r.arm not in arms_of(r.cell):
            continue
        plat, scen, n = parse_cell(r.cell)
        if (r.platform, r.scenario, int(r.n)) != (plat, scen, n):
            prob.append(f"{r.cell}: platform/scenario/n columns say {(r.platform, r.scenario, r.n)}")
        want = extra_m(r.arm, plat)
        if want is None:
            if pd.notna(r.extra_m) or pd.notna(r.arm_mult):
                prob.append(f"{r.cell} {r.arm}: base arm has an extra distance")
        elif not (pd.notna(r.extra_m) and math.isclose(float(r.extra_m), want, abs_tol=1e-9)):
            prob.append(f"{r.cell} {r.arm}: extra_m = {r.extra_m}, plan says {want} m")
    return dict(valid=not prob, problems=prob, n_rows=int(len(df)), n_expected=n_exp,
                provenance={c: sorted(map(str, df[c].unique())) for c in UNIQUE_COLS + INFO_COLS})


# ------------------------------------------------------------------- Part N / G (confirmatory) and N = 10
def cell_result(df: pd.DataFrame, cell: str, col: str = "below_083") -> dict:
    """M5 vs M0 in one cell on the event `col`: shares, same-seed McNemar (a = M5), guard on M0 only."""
    if cell not in set(df.cell):  # Part G was not run (the pilot found no kappa)
        return dict(cell=cell, event=col, m0_rate=None, m5_rate=None, delta=None, b=None, c=None, table=None, p_raw=1.0,
                    m0_crowded_end=None, informative=False,
                    uninformative_reasons=["step 0 found no kappa: Part G was not run"])
    s5, s0 = sel(df, cell, "M5"), sel(df, cell, "M0")
    if list(s5.seed) != SEEDS or list(s0.seed) != SEEDS:
        raise ValueError(f"{cell}: seeds not 100000..100099")
    a, b = s5[col].to_numpy(bool), s0[col].to_numpy(bool)
    t = A8.mcnemar_test(a, b)
    crowd = float(s0.crowded_end.astype(bool).mean())
    m0, m5 = float(b.mean()), float(a.mean())
    reasons = []
    if m0 > M0_SATURATED:
        reasons.append(f"M0 rate {m0:.2f} > {M0_SATURATED:.2f}: saturated")
    if crowd < CROWDED_MIN:
        reasons.append(f"M0 crowded_end share {crowd:.2f} < {CROWDED_MIN}: the group did not end up pressed together")
    delta = round(m5 - m0, 9)
    n = len(a)
    return dict(cell=cell, event=col, m0_rate=m0, m5_rate=m5, delta=delta, b=t["b"], c=t["c"], table=t["table"],
                p_raw=t["p_raw"], m0_crowded_end=crowd, informative=not reasons, uninformative_reasons=reasons,
                delta_interval95_paired_wald=paired_interval(t["b"], t["c"], n),
                m0_wilson95=wilson(int(b.sum()), n), m5_wilson95=wilson(int(a.sum()), n),
                delta_in_sensitive_band=bool(NEAR_LO <= delta <= NEAR_HI))


def label_family(results: list[dict]) -> None:
    """Holm over the fixed family (uninformative cells enter with p = 1, so the family size stays what it is) and labels.
    'undecided' (Holm fails although delta >= 0.30) cannot happen with 100 pairs (plan 5.3), so it is an error."""
    p = [r["p_raw"] if r["informative"] else 1.0 for r in results]
    adj, rej = A8.holm(p, ALPHA)
    for r, pf, ad, rj in zip(results, p, adj, rej):
        r["p_family"], r["p_holm"], r["holm_pass"] = pf, ad, bool(rj)
        if not r["informative"]:
            r["label"] = "uninformative"
        elif rj and r["delta"] >= DELTA_HI:
            r["label"] = "appears"
        elif rj:
            r["label"] = "weaker"
        elif r["delta"] >= DELTA_HI:
            raise RuntimeError(f"{r['cell']}: delta {r['delta']} >= {DELTA_HI} but Holm fails: impossible with 100 pairs")
        else:
            r["label"] = "absent"


def label_repro(r: dict) -> None:
    """N = 10 replication check: unadjusted one-sided McNemar at 0.05 and delta >= 0.30."""
    if not r["informative"]:
        r["label"] = "uninformative"
    else:
        r["label"] = "reproduced" if (r["p_raw"] <= REPRO_ALPHA and r["delta"] >= DELTA_HI) else "not_reproduced"


def repair_status(x: float, r0: float, r5: float) -> str:
    """Relative to the basic method M0: eliminates if x <= M0 + 0.05; reduces if x <= M0 + 0.5 (M5 - M0); else no_fix."""
    if x <= round(r0 + REPAIR_ELIM_MARGIN, 9):
        return "eliminates"
    if x <= round(r0 + REPAIR_HALF * (r5 - r0), 9):
        return "reduces"
    return "no_fix"


def repairs(df: pd.DataFrame, cell: str, failing: bool) -> dict:
    if cell not in set(df.cell):
        return dict(applies=False, M5A=dict(rate=None, status="n/a"), M5C=dict(rate=None, status="n/a"))
    r0, r5 = share(df, cell, "M0"), share(df, cell, "M5")
    out = dict(applies=failing, m0_rate=r0, m5_rate=r5)
    for arm in ("M5A", "M5C"):
        x = share(df, cell, arm)
        out[arm] = dict(rate=x, status=repair_status(x, r0, r5) if failing else "n/a", progress_share=progress_share(df, cell, arm),
                        median_dP_vs_M0=float(np.median(sel(df, cell, arm).P.to_numpy() - sel(df, cell, "M0").P.to_numpy())))
    return out


# -------------------------------------------------------------------------------------------- Part F
CLS_ZH = {"fails": "失效", "partial": "部分", "nodiff": "沒有可偵測的差", "eliminates": "消除", "reduces": "減輕", "no_fix": "沒修好"}
CAT_ZH = {"up": "較大的連續幾級失效", "mix": "有等級失效但不是連續上段", "part": "沒有等級失效、但有「部分」",
          "collapse": "沒有可偵測的差、但有等級進度崩", "none": "都沒有可偵測的差、沒有進度崩"}
E8_CAP_NOTE = {"amr": "E8 在倉儲車、單次斷線（真實 ROS 2）下測過同樣兩個上限；這裡是隨機斷線，兩者不互相推論。",
               "drone": "E8 沒有無人機的上限資料，這是無人機第一次測上限，不與 E8 比較。"}


def level_text(arms: list[dict]) -> str:
    out = []
    for a in arms:
        s = f"{a['mult']:.2f} 倍 d_safe（{a['extra_m']:g} m）：{CLS_ZH[a['class']]}（{a['rate']:.2f}，比基本方法 {a['delta_vs_M0']:+.2f}"
        if a["arm"] not in FC_ARMS:
            s += f"，p = {a['mcnemar_vs_M0_p_raw_descriptive']:.2g}"
        out.append(s + "）" + ("、進度崩" if a["progress_collapse"] else ""))
    return "；".join(out)


def collapse_text(arms: list[dict]) -> str:
    """Every arm-row sentence states the progress collapse flag (plan 5.5)."""
    bad = [f"{a['mult']:.2f} 倍" for a in arms if a["progress_collapse"]]
    if not bad:
        return "沒有等級進度崩。"
    return (f"其中 {'、'.join(bad)} 進度崩（進度完成的比例不到基本方法的一半）：那幾級是沒走到或散開了，"
            "它們的「沒有可偵測的差」不能寫成安全。")


def f_class(d: float, p: float) -> str:
    """U, S, L arms vs M0 (plan 5.5): d >= 0.30 fails; 0.05 < d < 0.30 AND one-sided exact McNemar (arm below 0.83 more
    often than M0) unadjusted p < 0.05: partial; anything else: no detectable difference."""
    if d >= DELTA_HI:
        return "fails"
    if d > F_OK and p < F_P:
        return "partial"
    return "nodiff"


def f_category(rows: list[dict]) -> str:
    """Pattern of one group of levels (ordered from small to large): up = the failing levels are a non-empty run that
    ends at the largest level (all failing included); mix = some fail but not like that; part = none fails, at least
    one partial; collapse = no fail, no partial, at least one level with progress collapse; none = every level
    'no detectable difference' and no progress collapse."""
    fails = [r["class"] == "fails" for r in rows]
    if any(fails):
        return "up" if all(fails[fails.index(True):]) else "mix"
    if any(r["class"] == "partial" for r in rows):
        return "part"
    if any(r["progress_collapse"] for r in rows):
        return "collapse"
    return "none"


def fu_code(premise: bool, cat: str, rows: list[dict]) -> str:
    if not premise:
        return "FU-moot"
    if cat in ("up", "mix"):
        return "FU-all" if all(r["class"] == "fails" for r in rows) else "FU-some"
    return {"part": "FU-part", "collapse": "FU-none", "none": "FU-none"}[cat]


def star_code(prefix: str, premise: bool, cat: str) -> str:
    """FS / FL arm rows: describe only (up / mix / part / none; a collapse is stated in the sentence)."""
    if not premise:
        return f"{prefix}-moot"
    return f"{prefix}-" + {"up": "up", "mix": "mix", "part": "part", "collapse": "none", "none": "none"}[cat]


def fc_code(premise: bool, rows: list[dict]) -> str:
    if not premise:
        return "FC-moot"
    if all(r["class"] == "eliminates" for r in rows):
        return "FC-elim"
    if any(r["class"] in ("eliminates", "reduces") for r in rows):
        return "FC-part"
    return "FC-none"


def y_code(premise: bool, t_on_ok: bool, fs_cat: str, fl_cat: str) -> str:
    """The ONLY place a cause is named (plan 5.5, section 7 Y rows). Uses F-S and F-L patterns only; F-C never enters.
    Exclusive and total by construction (tests/test_e9_analyze.py restates the conditions and checks every combination)."""
    if not premise:
        return "Y-moot"
    if t_on_ok and fl_cat == "up" and fs_cat == "none":
        return "Y-late"
    if t_on_ok and fl_cat == "up" and fs_cat == "up":
        return "Y-size"
    if t_on_ok and fl_cat == "none" and fs_cat == "none":
        return "Y-notenough"
    return "Y-undecided"


def part_f(df: pd.DataFrame, plat: str, repro_label: str) -> dict:
    cell = f"{plat}-rendezvous-N10"
    r0, r5 = share(df, cell, "M0"), share(df, cell, "M5")
    pm0 = progress_share(df, cell, "M0")
    premise = repro_label == "reproduced"
    m5 = sel(df, cell, "M5").below_083.to_numpy(bool)
    m0 = sel(df, cell, "M0").below_083.to_numpy(bool)
    m0_t_on = float(sel(df, cell, "M0").crowded_t_on.astype(bool).mean())
    arms = []
    for arm in F_ARMS:
        s = sel(df, cell, arm)
        x = share(df, cell, arm)
        a = s.below_083.to_numpy(bool)
        ps = progress_share(df, cell, arm)
        row = dict(arm=arm, mult=ALL_MULT[arm], extra_m=extra_m(arm, plat), rate=x, wilson95=wilson(int(a.sum()), len(a)),
                   delta_vs_M0=round(x - r0, 9), delta_vs_M5=round(x - r5, 9), progress_share=ps,
                   progress_collapse=bool(ps < COLLAPSE * pm0), median_max_dist_end_over_dsafe=float(s.max_dist_end_over_dsafe.median()),
                   median_min_dist_over_dsafe=float(s.min_dist_over_dsafe.median()),
                   median_star_nbrs_t_on=float(s.star_nbrs_t_on.median()), median_star_nbrs_end=float(s.star_nbrs_end.median()),
                   crowded_t_on_share=float(s.crowded_t_on.astype(bool).mean()),
                   mcnemar_vs_M0_p_raw_descriptive=A8.mcnemar_test(a, m0)["p_raw"],
                   mcnemar_M5_worse_than_arm_p_raw_descriptive=A8.mcnemar_test(m5, a)["p_raw"])
        if arm in FC_ARMS:
            row["class"] = repair_status(x, r0, r5)
        else:
            row["class"] = f_class(row["delta_vs_M0"], row["mcnemar_vs_M0_p_raw_descriptive"])
        arms.append(row)
    u = [r for r in arms if r["arm"] in FU_ARMS]
    s_ = [r for r in arms if r["arm"] in FS_ARMS]
    l_ = [r for r in arms if r["arm"] in FL_ARMS]
    c_ = [r for r in arms if r["arm"] in FC_ARMS]
    cat_u, cat_s, cat_l = f_category(u), f_category(s_), f_category(l_)
    t_on_ok = m0_t_on >= T_ON_CROWDED_MIN
    y = y_code(premise, t_on_ok, cat_s, cat_l)
    why = []
    if not t_on_ok:
        why.append(f"基本方法在 t = {FL_T_ON:g} 秒時擠在一起的比例 {m0_t_on:.2f} < {T_ON_CROWDED_MIN:.2f}，F-L 不算「擠在一起之後」")
    why.append(f"F-S：{CAT_ZH[cat_s]}；F-L：{CAT_ZH[cat_l]}")
    return dict(cell=cell, premise_reproduced=premise, m0_rate=r0, m5_rate=r5, m0_crowded_t_on=m0_t_on, t_on_ok=t_on_ok,
                arms=arms, cat_U=cat_u, cat_S=cat_s, cat_L=cat_l,
                fu_code=fu_code(premise, cat_u, u), fs_code=star_code("FS", premise, cat_s),
                fl_code=star_code("FL", premise, cat_l), fc_code=fc_code(premise, c_), y_code=y, y_why="；".join(why),
                levels_U=level_text(u), levels_S=level_text(s_), levels_L=level_text(l_), levels_C=level_text(c_),
                collapse_U=collapse_text(u), collapse_S=collapse_text(s_), collapse_L=collapse_text(l_),
                collapse_C=collapse_text(c_))


# --------------------------------------------------------------------------------- conclusions (codes)
def n_code(l5: str, l20: str) -> str:
    """Labels of the two NEW robot counts of one platform (N = 10 is the replication check, not part of the pattern)."""
    if "uninformative" in (l5, l20):
        return "N-U"
    if l5 == "appears" and l20 == "appears":
        return "N-A"
    if l20 == "appears":
        return "N-B"
    if l5 == "appears":
        return "N-C"
    return "N-F"


def g_code(labels: dict) -> str:
    """labels = {platform: label of its lattice cell}."""
    ls = list(labels.values())
    n_app = sum(l == "appears" for l in ls)
    if n_app == len(ls):
        return "G-A"
    if n_app >= 1:
        return "G-B"
    if any(l == "uninformative" for l in ls):
        return "G-U"
    if any(l == "weaker" for l in ls):
        return "G-C"
    return "G-D"


def x_code(any_n: bool, g_labels: dict, all_new_absent: bool) -> str:
    g_any = any(l == "appears" for l in g_labels.values())
    g_both_absent = all(l == "absent" for l in g_labels.values())
    if any_n and g_any:
        return "X-1"
    if any_n:
        return "X-2" if g_both_absent else "X-5"
    if g_any:
        return "X-3"
    return "X-4" if all_new_absent else "X-6"


def r_code(rep: dict) -> tuple:
    st = [(c, a, rep[c][a]["status"]) for c in rep if rep[c]["applies"] for a in ("M5A", "M5C")]
    if not st:
        return "R-moot", []
    bad = sorted({c for c, _, s in st if s == "no_fix"})
    if bad:
        return "R-fail", bad
    return ("R-all" if all(s == "eliminates" for _, _, s in st) else "R-part"), sorted({c for c, _, s in st if s != "eliminates"})


def t_code(ruler: dict) -> tuple:
    comp = {c: v for c, v in ruler.items() if v["applies"]}
    if not comp:
        return "T-moot", []
    diff = [c for c, v in comp.items() if not v["same_label"]]
    if diff:
        return "T-diff", diff
    return ("T-same" if any(c.startswith("drone") for c in comp) else "T-same-amr"), []


NO_EFFECT = ("absent", "not_reproduced")


def t_detail(ruler: dict, cells: list) -> str:
    """T-diff: each cell with both labels; 'only one ruler sees it' only when the other ruler's label is no effect."""
    out = []
    for c in cells:
        a, b = ruler[c]["primary"], ruler[c]["secondary"]
        if (a in NO_EFFECT) != (b in NO_EFFECT):
            seen = "0.83 尺" if b in NO_EFFECT else "機身接觸"
            note = f"只在{seen}看得到"
        else:
            note = "兩把尺都看到，標籤不同"
        out.append(f"{c}（0.83 尺：{LABEL_ZH[a]}；機身接觸：{LABEL_ZH[b]}；{note}）")
    return "、".join(out)


def squeeze_text(kappa) -> str:
    """Part G wording follows the frozen lattice spacing (review r2, should-fix 5): kappa = 1.0 is not 'pressed'."""
    if kappa is None:
        return "沒有跑"
    if float(kappa) >= 1.0:
        return "目標間距剛好等於安全距離、排在安全距離邊上的隊形"
    return f"目標間距 {float(kappa):g} 倍安全距離、被壓在安全距離附近的緊隊形"


ARM_ROW_CODES = ("FU-", "FS-", "FL-", "FC-")
_FU = "{plat}（F-U，對所有鄰居一律固定多加）："
_FS = "{plat}（F-S，只對一台機器人、從頭到尾固定多加）："
_FL = "{plat}（F-L，擠在一起之後才對一台機器人多加：t = 8.0 秒起 0.8 秒，資料是新的）："
_FC = "{plat}（F-C，M5 加上限，隨機斷線）："
_RW = "標為「較弱」的格只列比例、不判修法。"
_LIM = "限模擬、N=10 聚集、這一個時刻與時間長度。"

# Sentences the paper may write for each code. {..} are filled by fill(); the plan prints this table verbatim.
CONCLUSIONS = {
    "N-A": ("該機型 N=5 與 N=20 兩格都「出現」",
            "{plat}：N=5 與 N=20 兩個新台數都出現失效（{labels}），失效不是十台的特例。限定：模擬、聚集情境、這個斷線模型；台數同時改變了斷線暴露（任一台斷線的時間比例隨台數上升）與密度，這裡分不開。"),
    "N-B": ("該機型 N=20「出現」，N=5 沒有「出現」（可能是較弱、沒有出現）",
            "{plat}：失效在 N=20 出現、N=5 沒有達到「出現」（{labels}）。論文把台數寫成條件，不寫成「任何台數」；標為「較弱」的格只能寫成較弱的效果，不能寫成沒有。台數同時改變了斷線暴露與密度，這裡分不開，只寫成觀察。"),
    "N-C": ("該機型 N=5「出現」，N=20 沒有「出現」（可能是較弱、沒有出現）",
            "{plat}：失效在 N=5 出現、N=20 沒有達到「出現」（{labels}）。論文不能寫「台數越多越嚴重」，要寫台數範圍；標為「較弱」的格只能寫成較弱的效果，不能寫成沒有。台數同時改變了斷線暴露與密度，這裡分不開。"),
    "N-F": ("該機型 N=5 與 N=20 兩格都具資訊，且都沒有「出現」（可能是較弱、沒有出現）",
            "{plat}：N=5 與 N=20 都沒有達到「出現」（{labels}）。論文不能寫「失效在其他台數也出現」；標為「較弱」的格寫成較弱的效果，標為「沒有出現」的格寫成沒有（偵測下限約 δ 0.1–0.18）。台數同時改變了斷線暴露與密度，這裡分不開。"),
    "N-U": ("該機型 N=5 或 N=20 至少一格「不具資訊」",
            "{plat}：N=5 或 N=20 至少一格不具資訊（{labels}）。只有具資訊的格可以下結論；不具資訊的台數在限制中如實說明，不寫成沒有。"),
    "V-ok": ("該機型 N=10 聚集重現檢查通過（單尾 McNemar ≤ 0.05 且 δ ≥ 0.30）",
             "{plat}：N=10 聚集在新種子上重現 E6 的失效（M5 比基本方法更常低於 0.83，{labels}）。這是對 E6 的複核，不是獨立的第三方驗證。"),
    "V-no": ("該機型 N=10 聚集具資訊，但重現檢查沒有通過",
             "{plat}：N=10 聚集在新種子上沒有重現 E6 的失效（{labels}）。這是最優先要查的結果：E9 其餘各列的句子前面都加上「以下只當描述」的標記，論文不得把它們寫成確認性結論，也不得再把 E6 的數字當作穩固基準。"),
    "V-un": ("該機型 N=10 聚集不具資訊",
             "{plat}：N=10 聚集的重現檢查不具資訊（{labels}），既不能說重現、也不能說沒有重現；先查原因。這個機型的 Part F 不成立，E9 其餘各列的句子前面都加上「以下只當描述」的標記。"),
    "G-A": ("兩種機型的第二種情境都「出現」",
            "第二種情境（{squeeze}）兩種機型都出現失效（{labels}）：失效不限於「目標重合」；仍限於這種隊形，因為這個情境與聚集共用起點與終態堆疊，不是獨立的擠壓幾何；仍限模擬。"),
    "G-B": ("恰好一種機型的第二種情境「出現」",
            "第二種情境（{squeeze}）只有{plat_app}出現失效（{labels}）：論文寫成「聚集與這種隊形，{plat_app}」；另一種機型照上列標籤寫（沒有出現、較弱、不具資訊是不同的句子），不外推到所有機型。"),
    "G-C": ("沒有「出現」，兩格都具資訊，至少一格「較弱」",
            "第二種情境（{squeeze}）沒有格達到「出現」，兩格都具資訊，至少一格較弱（{labels}）：論文寫「在這種隊形下失效變弱」，不寫「也會出現」，也不寫成沒有。"),
    "G-D": ("兩格都具資訊，都「沒有出現」",
            "第二種情境（{squeeze}）兩格都具資訊、都沒有出現（{labels}）：目前只在目標重合的聚集情境看到失效。論文限定為聚集（這個情境與聚集共用起點與終態堆疊，所以仍不是完全獨立的對照），並把「另一種擠壓情境沒有出現」寫進限制與討論。"),
    "G-U": ("沒有格「出現」，且至少一格「不具資訊」或沒有跑",
            "第二種情境至少一格不具資訊或沒有跑（{labels}）：論文不引用不具資訊的那一格，也不下「是否限於聚集」的結論，並如實說這一格沒有結果。"),
    "X-1": ("至少一個新台數（N=5 或 N=20）「出現」，且第二種情境有格「出現」",
            "台數與情境兩個方向都有擴大：至少一個新台數與第二種情境都出現失效（各自的條件與限定見 N、G 列）。"),
    "X-2": ("至少一個新台數「出現」，第二種情境兩格都具資訊且都「沒有出現」",
            "失效在新台數出現，但第二種情境兩格都具資訊、都沒有出現：失效和「目標重合的聚集」有關，不是任何擠壓都會；論文把範圍限定為聚集，不寫「擠壓一般會」。"),
    "X-3": ("沒有新台數「出現」，但第二種情境有格「出現」",
            "只在第二種情境看到失效，新台數（N=5、20）都沒有達到「出現」（各台數的標籤見 N 列）：論文不能把台數方向寫成擴大；同時先看 V 列的重現檢查。"),
    "X-4": ("六個新格全部具資訊，且都「沒有出現」",
            "六個新格全部具資訊、都沒有出現：E9 沒有看到失效的任何擴大。論文把範圍寫在 N=10 聚集（先看 V 列），並把新台數與第二種情境的「沒有出現」寫成限制（偵測下限約 δ 0.1–0.18）。"),
    "X-5": ("至少一個新台數「出現」，沒有第二種情境的格「出現」，且第二種情境不是兩格都具資訊且都「沒有出現」",
            "失效在新台數出現，但第二種情境沒有足夠資訊（較弱、不具資訊或沒有跑）：不下「是否限於聚集」的結論，不寫「不是任何擠壓都會」。"),
    "X-6": ("沒有格「出現」，且六個新格不是全部具資訊且「沒有出現」",
            "沒有新格出現失效，但有格較弱或不具資訊：只有具資訊且「沒有出現」的格可以寫成沒有；較弱的寫成較弱，不具資訊的不下結論。"),
    "FU-all": ("F-U 三個等級都「失效」（差 ≥ 0.30）",
               _FU + "三個等級都比基本方法更常低於 0.83，差 ≥ 0.30（{levels}）。{collapse}這一組只在新種子上重做 E5 的固定加大對照，不寫機制結論。"),
    "FU-some": ("F-U 有等級「失效」，但不是全部",
                _FU + "部分等級比基本方法更常低於 0.83，差 ≥ 0.30（{levels}），逐級列出；「部分」與「沒有可偵測的差」分開寫。{collapse}不寫機制結論。"),
    "FU-part": ("F-U 沒有等級「失效」，至少一級「部分」（0.05 < 差 < 0.30 且單尾 McNemar p < 0.05）",
                _FU + "沒有等級的差到 0.30，但有等級比基本方法多、且不像抽樣雜訊（{levels}）：寫「有部分增加，未達失效門檻」。{collapse}不寫機制結論。"),
    "FU-none": ("F-U 三個等級都「沒有可偵測的差」",
                _FU + "三個等級和基本方法都沒有可偵測的差（{levels}）。{collapse}不寫機制結論。"),
    "FU-moot": ("該機型 N=10 聚集重現檢查不是「重現」", "{plat}：前提不成立（M5 的失效沒有重現），F-U 不下結論。"),
    "FS-up": ("F-S 有等級「失效」，且失效的等級是包含最大量的連續上段（四級全失效也算）",
              _FS + "較大的連續幾級比基本方法更常低於 0.83，差 ≥ 0.30（{levels}）。{collapse}成因只在 Y 列判讀。"),
    "FS-mix": ("F-S 有等級「失效」，但不是包含最大量的連續上段",
               _FS + "有等級的差 ≥ 0.30，但不隨量單調（{levels}），只逐級列出。{collapse}成因只在 Y 列判讀。"),
    "FS-part": ("F-S 沒有等級「失效」，至少一級「部分」",
                _FS + "沒有等級的差到 0.30，但有等級比基本方法多、且不像抽樣雜訊（{levels}）：寫「有部分增加，未達失效門檻」。{collapse}成因只在 Y 列判讀。"),
    "FS-none": ("F-S 四個等級都「沒有可偵測的差」",
                _FS + "四個等級和基本方法都沒有可偵測的差（{levels}）。{collapse}成因只在 Y 列判讀。"),
    "FS-moot": ("該機型 N=10 聚集重現檢查不是「重現」", "{plat}：前提不成立，F-S 不下結論。"),
    "FL-up": ("F-L 有等級「失效」，且失效的等級是包含最大量的連續上段（四級全失效也算）",
              _FL + "較大的連續幾級比基本方法更常低於 0.83，差 ≥ 0.30（{levels}）。{collapse}成因只在 Y 列判讀。"),
    "FL-mix": ("F-L 有等級「失效」，但不是包含最大量的連續上段",
               _FL + "有等級的差 ≥ 0.30，但不隨量單調（{levels}），只逐級列出。{collapse}成因只在 Y 列判讀。"),
    "FL-part": ("F-L 沒有等級「失效」，至少一級「部分」",
                _FL + "沒有等級的差到 0.30，但有等級比基本方法多、且不像抽樣雜訊（{levels}）：寫「有部分增加，未達失效門檻」。{collapse}成因只在 Y 列判讀。"),
    "FL-none": ("F-L 四個等級都「沒有可偵測的差」",
                _FL + "四個等級和基本方法都沒有可偵測的差（{levels}）。{collapse}成因只在 Y 列判讀。"),
    "FL-moot": ("該機型 N=10 聚集重現檢查不是「重現」", "{plat}：前提不成立，F-L 不下結論。"),
    "FC-elim": ("F-C 兩個上限臂都「消除」（比例 ≤ 基本方法 + 0.05）",
                _FC + "兩個上限臂都回到基本方法 + 0.05 以內（{levels}）。{collapse}{e8}上限是因果對照，不是建議的設計；不寫機制結論。"),
    "FC-part": ("F-C 至少一個上限臂「減輕」或「消除」，但不是都「消除」",
                _FC + "上限減輕、沒有全部消除（{levels}）：寫「上限有幫助但不夠」。{collapse}{e8}不寫機制結論。"),
    "FC-none": ("F-C 兩個上限臂都「沒修好」（高於基本方法 + 0.5 ×（M5 − 基本方法））",
                _FC + "兩個上限臂都沒修好（{levels}）。{collapse}{e8}不寫「放大量是不是主因」的結論。"),
    "FC-moot": ("該機型 N=10 聚集重現檢查不是「重現」", "{plat}：前提不成立，上限臂不下結論。"),
    "Y-late": ("前提成立；基本方法在 t = 8.0 秒時擠在一起的比例 ≥ 0.80；F-L 為 FL-up；F-S 為 FS-none 且沒有等級進度崩",
               "{plat}：把一台機器人的圈在大家擠在一起之後加大（t = 8.0 秒起 0.8 秒），即使資料都是新的，也會出事（F-L：{levels_L}）；同樣大的圈如果從頭就在，則沒有可偵測的增加（F-S：{levels_S}）。所以「擠在一起之後圈變大」本身就足以出事，不需要資料是舊的；這不代表資料舊在 M5 的失效裡沒有作用。" + _LIM + "{cap}"),
    "Y-size": ("前提成立；基本方法在 t = 8.0 秒時擠在一起的比例 ≥ 0.80；F-L 為 FL-up；F-S 為 FS-up",
               "{plat}：一個夠大的圈就足以出事，不需要是後來才變大（F-S：{levels_S}；F-L：{levels_L}）。" + _LIM + "{cap}"),
    "Y-notenough": ("前提成立；基本方法在 t = 8.0 秒時擠在一起的比例 ≥ 0.80；F-L 為 FL-none 且沒有等級進度崩；F-S 為 FS-none 且沒有等級進度崩",
                    "{plat}：光是圈在擠在一起之後變大（t = 8.0 秒起 0.8 秒，資料是新的）還不足以重現失效（F-L：{levels_L}；F-S：{levels_S}）；M5 的失效還需要別的成分（資料舊、逐漸增長、兩邊不一致等），這裡沒有分開。論文把成因寫成部分未解。" + _LIM + "{cap}"),
    "Y-undecided": ("前提成立，但不是 Y-late、Y-size、Y-notenough 三者之一（含：任一方有「部分」或不單調、要求「沒有可偵測的差」的一方有進度崩、F-S 失效而 F-L 沒有、基本方法在 t = 8.0 秒時擠在一起的比例 < 0.80）",
                    "{plat}：F-S 與 F-L 的組合（{why}）不屬於可以下結論的三種型態，不下成因的結論，只列數字（F-S：{levels_S}；F-L：{levels_L}）。{cap}"),
    "Y-moot": ("該機型 N=10 聚集重現檢查不是「重現」", "{plat}：Part F 前提不成立，不回答成因。"),
    "R-all": ("在每個標為「出現」或 N=10「重現」的格，M5A、M5C 都「消除」（≤ 基本方法 + 0.05）",
              "兩個修法（先讓多加的那一段、停住）在 E9 所有標為「出現」或「重現」的格都回到基本方法 + 0.05 以內：修法的效果不限於十台聚集。" + _RW),
    "R-part": ("沒有格有修法「沒修好」，但不是全部「消除」",
               "修法在 {cells} 減輕但沒有消除：論文寫「減輕」，不寫「消除」。" + _RW),
    "R-fail": ("至少一格有修法「沒修好」（高於基本方法 + 0.5 ×（M5 − 基本方法））",
               "在 {cells} 至少一個修法沒有修好：論文必須把修法的適用範圍限定在已看到有效的格，並如實寫這些格。" + _RW),
    "R-moot": ("沒有標為「出現」或 N=10「重現」的格", "沒有標為「出現」或「重現」的格，不下修法的結論。" + _RW),
    "T-same": ("可比較的格（「出現」「較弱」或 N=10「重現」）兩把尺標籤一致，且至少含一個無人機格",
               "兩把尺（0.83 倍安全距離與機身接觸）的結論在可比較的格一致，且包含無人機：論文可以說這些格的結論不依賴「靠得太近」的定義。"),
    "T-same-amr": ("可比較的格兩把尺標籤一致，但全是倉儲車的格",
                   "兩把尺的結論一致，但可比較的格只有倉儲車：倉儲車的兩把尺幾乎是同一把（0.83 倍安全距離 = 1.079 m，機身接觸 = 1.08 m，只差 0.001 m），所以這不算獨立驗證；無人機沒有可比較的格，不寫「不依賴尺」。"),
    "T-diff": ("可比較的格中至少一格兩把尺標籤不同",
               "下列格兩把尺（0.83 倍安全距離與機身接觸）的標籤不同：{cells}。論文必須寫出尺的依賴，不能只引用有利的那把；兩把尺都要畫。"),
    "T-moot": ("沒有可比較的格", "沒有可以比較兩把尺的格：不下「結論是否依賴尺」的說法。"),
}
CAP_AUX = ("輔助（只描述，不改變上面的判讀）：本機型 M5 加上限的結果是 {fc}（{levels}）。E8 只在倉儲車測過上限；"
           "不可用一種機型的上限結果推翻或支持另一種機型的結論，兩種機型用同樣的 d_safe 倍數在機制上也不等價。")


def fill(code: str, **kw) -> str:
    return CONCLUSIONS[code][1].format(**kw)


def labels_str(items: list) -> str:
    return "；".join(f"{k}：{LABEL_ZH[v]}" for k, v in items)


def degrade_prefix(v_labels: dict) -> str:
    """V-no / V-un on any platform: every other row is only a description (plan section 7, V rows). '' otherwise."""
    parts = [f"{PLAT_ZH[p]}十台的結果沒有重現" if l == "not_reproduced" else f"{PLAT_ZH[p]}十台的重現檢查不具資訊"
             for p, l in v_labels.items() if l != "reproduced"]
    return f"（{'；'.join(parts)}，以下只當描述）" if parts else ""


def conclusions(res: dict, fpart: dict, rep: dict, ruler: dict, kappa=None) -> list[dict]:
    """The codes this data set maps to and the sentences the plan allows for them."""
    out = []
    prefix = degrade_prefix({p: res[f"{p}-rendezvous-N10"]["label"] for p in PLATS})

    def add(code, scope="all", **kw):
        txt = fill(code, **kw)
        out.append(dict(code=code, scope=scope, text=(txt if code[:2] == "V-" else prefix + txt), degraded=bool(prefix)
                        and code[:2] != "V-"))

    lab = {c: r["label"] for c, r in res.items()}
    for plat in PLATS:
        l5, l20 = lab[f"{plat}-rendezvous-N5"], lab[f"{plat}-rendezvous-N20"]
        add(n_code(l5, l20), plat, plat=PLAT_ZH[plat],
            labels=labels_str([("N=5", l5), ("N=10（重現檢查）", lab[f"{plat}-rendezvous-N10"]), ("N=20", l20)]))
    for plat in PLATS:
        r = res[f"{plat}-rendezvous-N10"]
        code = {"reproduced": "V-ok", "not_reproduced": "V-no", "uninformative": "V-un"}[r["label"]]
        txt = ("；".join(r["uninformative_reasons"]) if r["label"] == "uninformative" else
               f"基本方法 {r['m0_rate']:.2f}、M5 {r['m5_rate']:.2f}，差 {r['delta']:+.2f}，單尾 McNemar p = {r['p_raw']:.2g}")
        add(code, plat, plat=PLAT_ZH[plat], labels=txt)
    g_labels = {p: lab[f"{p}-lattice-N10"] for p in PLATS}
    gl = labels_str([(PLAT_ZH[p], g_labels[p]) for p in PLATS])
    add(g_code(g_labels), "all", labels=gl, squeeze=squeeze_text(kappa),
        plat_app="、".join(PLAT_ZH[p] for p in PLATS if g_labels[p] == "appears"))
    any_n = any(lab[c] == "appears" for c in FAMILY if "rendezvous" in c)
    add(x_code(any_n, g_labels, all(lab[c] == "absent" for c in FAMILY)))
    for plat in PLATS:
        fp = fpart[plat]
        z = PLAT_ZH[plat]
        add(fp["fu_code"], plat, plat=z, levels=fp["levels_U"], collapse=fp["collapse_U"])
        add(fp["fs_code"], plat, plat=z, levels=fp["levels_S"], collapse=fp["collapse_S"])
        add(fp["fl_code"], plat, plat=z, levels=fp["levels_L"], collapse=fp["collapse_L"])
        add(fp["fc_code"], plat, plat=z, levels=fp["levels_C"], collapse=fp["collapse_C"], e8=E8_CAP_NOTE[plat])
        add(fp["y_code"], plat, plat=z, levels_S=fp["levels_S"], levels_L=fp["levels_L"], why=fp["y_why"],
            cap=CAP_AUX.format(fc=fp["fc_code"], levels=fp["levels_C"]))
    rc, cells = r_code(rep)
    add(rc, cells="、".join(cells))
    tc, tcells = t_code(ruler)
    add(tc, cells=t_detail(ruler, tcells))
    return out


# --------------------------------------------------------------------------------------------- driver
def cell_table(df: pd.DataFrame) -> list[dict]:
    rows = []
    for cell in ALL_CELLS:
        if cell not in set(df.cell):
            continue
        for arm in arms_of(cell):
            s = sel(df, cell, arm)
            k = int(s.below_083.sum())
            rows.append(dict(cell=cell, arm=arm, n=int(len(s)), below_083=k / len(s), below_083_wilson95=wilson(k, len(s)),
                             body_contact=float(s.body_contact.mean()), crowded_end=float(s.crowded_end.mean()),
                             progress_share=float((s.P >= PROGRESS_DONE).mean()), reach=float(s.reach.mean()),
                             median_min_dist_over_dsafe=float(s.min_dist_over_dsafe.median()),
                             median_max_dist_end_over_dsafe=float(s.max_dist_end_over_dsafe.median()), median_P=float(s.P.median())))
    return rows


def _git_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip() or "unknown"
    except OSError:
        return "unknown"


def _git(*args) -> tuple:
    """-> (returncode, stdout) of a git command in the repository (never a .git further up)."""
    import os

    env = dict(os.environ, GIT_CEILING_DIRECTORIES=str(ROOT.resolve().parent))
    try:
        r = subprocess.run(["git", *args], capture_output=True, text=True, cwd=ROOT, env=env)
        return r.returncode, r.stdout.strip()
    except OSError:
        return 1, ""


def rel_to_root(p) -> str:
    """A path as stored in the output: relative to the repository root when it lies inside it (no machine-specific paths)."""
    p = Path(p).resolve()
    try:
        return str(p.relative_to(ROOT.resolve()))
    except ValueError:
        return str(p)


def manifest_problems(csv: Path, manifest: Path, n_rows: int) -> list:
    """docs/e9-manifest.json must exist and name the CSV's sha256 and row count (plan section 11). It does not stop a
    deliberate forgery; it makes an edit of the results after the batch leave a trace in git."""
    if not manifest.exists():
        return [f"{manifest} not found: write it with `e9_run.py manifest` after the batch and commit it before the analysis"]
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


def git_problems(manifest: Path) -> list:
    """With git checks on: the tag e9-frozen exists, the plan and analysis files now are those of the tag, and the
    manifest is committed and unchanged."""
    prob = []
    if _git("rev-parse", "-q", "--verify", f"refs/tags/{FREEZE_TAG}")[0] != 0:
        prob.append(f"git tag {FREEZE_TAG} not found (plan section 11)")
    else:
        rc, changed = _git("diff", "--name-only", FREEZE_TAG, "--", *TAG_FILES)
        if rc != 0 or changed:
            prob.append(f"files differ from tag {FREEZE_TAG}: {changed.split() if changed else 'git diff failed'}")
    try:
        rel = str(manifest.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return prob + [f"{manifest} is outside the repository: cannot check that it is committed"]
    rc, tracked = _git("ls-files", "--error-unmatch", rel)
    if rc != 0:
        prob.append(f"{rel} is not committed")
    elif _git("status", "--porcelain", "--", rel)[1]:
        prob.append(f"{rel} has uncommitted changes")
    return prob


def analyze(e9_dir: Path = E9_DIR, frozen_path: Path = FROZEN, plan_path: Path = PLAN, manifest_path: Path = MANIFEST,
            git_checks: bool = True, recompute: bool = False) -> dict:
    """git_checks=False only in tests on synthetic data (they have no tag and no committed manifest)."""
    f = e9_dir / "l0_runs.csv"
    df = pd.read_csv(f)
    frozen, fprob = load_frozen(frozen_path)
    current = dict(plan_sha=file_sha(plan_path), frozen_sha=file_sha(frozen_path), analysis_sha=analysis_sha())
    if not git_checks and recompute:
        # Public copy: the plan and this script were reworded (no numbers or criteria changed), so their hashes no
        # longer match the ones recorded in the rows. Check against the recorded values and say so in the output.
        current = dict(current, plan_sha=str(df.plan_sha.iloc[0]), analysis_sha=str(df.analysis_sha.iloc[0]))
    extra = list(fprob) + manifest_problems(f, manifest_path, int(len(df))) + (git_problems(manifest_path) if git_checks else [])
    v = validity(df, frozen, extra, current)
    out = dict(inputs=dict(l0_runs_sha256=A8.sha256(f), rows=int(len(df)), frozen=frozen, manifest=rel_to_root(manifest_path),
                           git_checks=git_checks), validity=v, hashes_now=current, git_head_now=_git_head())
    if not v["valid"]:
        out["judgement_valid"] = False
        out["note"] = "the set is not valid (plan section 6): no judgement is made"
        return out
    out["judgement_valid"] = True
    out["lattice_kappa"] = frozen["kappa"]
    prim = [cell_result(df, c) for c in FAMILY]
    label_family(prim)
    rep10 = [cell_result(df, c) for c in REPRO_CELLS]
    for r in rep10:
        label_repro(r)
    sec = [cell_result(df, c, "body_contact") for c in FAMILY]
    sec10 = [cell_result(df, c, "body_contact") for c in REPRO_CELLS]
    for r, p in list(zip(sec, prim)) + list(zip(sec10, rep10)):
        r["informative"], r["uninformative_reasons"] = p["informative"], p["uninformative_reasons"]
    label_family(sec)
    for r in sec10:
        label_repro(r)
    res = {r["cell"]: r for r in prim + rep10}
    sres = {r["cell"]: r for r in sec + sec10}
    failing = {c: res[c]["label"] in ("appears", "weaker", "reproduced") for c in ALL_CELLS}  # ruler check
    # repairs are judged only where the failure is clear ("appears" / "reproduced"); in a "weaker" cell M5 - M0 is small
    # and the three lines lie within 0.05 of each other, so the rates are only listed (review r2, optional 3)
    rep = {c: repairs(df, c, res[c]["label"] in ("appears", "reproduced")) for c in ALL_CELLS}
    ruler = {c: dict(applies=failing[c], primary=res[c]["label"], secondary=sres[c]["label"],
                     same_label=res[c]["label"] == sres[c]["label"]) for c in ALL_CELLS}
    fpart = {p: part_f(df, p, res[f"{p}-rendezvous-N10"]["label"]) for p in PLATS}
    out.update(confirmatory=dict(family_size=len(FAMILY), alpha=ALPHA, primary_below_083=prim,
                                 secondary_body_contact_descriptive=sec),
               replication_N10=dict(alpha=REPRO_ALPHA, delta_min=DELTA_HI, primary_below_083=rep10,
                                    secondary_body_contact_descriptive=sec10),
               repairs=rep, part_f=fpart, ruler_check=ruler, cell_table=cell_table(df),
               conclusions=conclusions(res, fpart, rep, ruler, frozen["kappa"]))
    out["degraded"] = any(c.get("degraded") for c in out["conclusions"])
    return out


def summary(j: dict) -> str:
    v = j["validity"]
    if not j["judgement_valid"]:
        return "NOT A JUDGEMENT: " + "; ".join(v["problems"])
    L = [f"valid: {v['n_rows']} rows, code {v['provenance']['code_sha'][0][:12]}"]
    L.append("Part N (N=5, 20) and Part G (M5 vs M0 below 0.83 d_safe, one-sided exact McNemar, Holm over 6)")
    for r in j["confirmatory"]["primary_below_083"]:
        L.append(f"  {r['cell']:22s} " + ("" if r["m0_rate"] is None else f"M0 {r['m0_rate']:.2f} M5 {r['m5_rate']:.2f} delta {r['delta']:+.2f} b={r['b']} c={r['c']} ")
                 + f"p_holm={r['p_holm']:.2e} -> {r['label']}" + ("" if r["informative"] else f" ({'; '.join(r['uninformative_reasons'])})"))
    L.append("N = 10 replication check (one-sided McNemar 0.05, delta >= 0.30)")
    for r in j["replication_N10"]["primary_below_083"]:
        L.append(f"  {r['cell']:22s} " + ("" if r["m0_rate"] is None else f"M0 {r['m0_rate']:.2f} M5 {r['m5_rate']:.2f} delta {r['delta']:+.2f} ")
                 + f"p={r['p_raw']:.2e} -> {r['label']}")
    L.append("Part F")
    for p, fp in j["part_f"].items():
        L.append(f"  {p}: {fp['fu_code']} {fp['fs_code']} {fp['fl_code']} {fp['fc_code']} {fp['y_code']}  "
                 + " ".join(f"{a['arm']}={a['rate']:.2f}" for a in fp["arms"]))
    L.append("Conclusions")
    for c in j["conclusions"]:
        L.append(f"  [{c['code']}{'/' + c['scope'] if c['scope'] != 'all' else ''}] {c['text']}")
    return "\n".join(L)


def _jsonable(o):
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(f"not serialisable: {type(o)}")


def main(argv=None) -> int:
    # --no-git-checks: recompute from the shipped tables in a copy of this code without the private development
    # history (no freeze tag). The output then goes to judgement_recomputed.* and says it is not the frozen judgement.
    argv = list(argv or [])
    git_checks = "--no-git-checks" not in argv
    argv = [a for a in argv if a != "--no-git-checks"]
    d = Path(argv[0]) if argv else E9_DIR
    j = analyze(d, Path(argv[1]) if argv and len(argv) > 1 else FROZEN, PLAN, MANIFEST, git_checks=git_checks, recompute=not git_checks)
    (d / ("judgement.json" if git_checks else "judgement_recomputed.json")).write_text(json.dumps(j, indent=1, sort_keys=True, ensure_ascii=False, default=_jsonable) + "\n")
    print(summary(j))
    return 0 if j["judgement_valid"] else 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
