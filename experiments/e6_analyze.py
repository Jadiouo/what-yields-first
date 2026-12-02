"""E6 analysis: the 6-item Holm family, progress guard, descriptive items (docs/e6-registration.md).

Reads results/e6/main_runs.csv (+ sens_runs.csv) written by e6_run.py; writes a Markdown report (and JSON).
Written and tested on synthetic data only (tests/test_e6_analyze.py); it has never seen decision data.

Statistics (same machinery as E5, imported from e5_analyze, which is frozen and untouched)
  * Endpoint: collision rate (``collided``, the E5 S2 definition). Every contrast is a PAIRED difference of
    collision rates (same seed = same channel realisation for all arms), pooled over the listed cells with equal
    cell weights; p value = paired studentized bootstrap resampling seeds within each cell (B = 100 000, fixed seed),
    one-sided.  t_obs = stat / SE, t* = (stat* - stat) / SE*, p = fraction of t* at least as extreme as t_obs.
  * H1: test < comp  (diff < 0).   H3: same.   H2 is non-inferiority: H0 diff >= +1 pp, so
    p = fraction of t* <= (stat - 0.01) / SE; "upper 95 % bound <= +1 pp" is the same event at level 5 %.
  * Holm over the 6 items at alpha = 0.05 (k-th smallest p against 0.05 / (6 - k + 1)). Items that fail STAY in the
    family; the guard never changes a p value.
  * Progress guard (not in the family): pooled paired difference of P (test - M0) on seeds where neither arm
    collided (cells with < 50 such seeds are 'insufficient', not pooled), one-sided 95 % lower bound must be >= -5 pp. Per-cell lower bounds are reported and flagged but the RULE uses the pooled bound.
Usage:  .venv/bin/python experiments/e6_analyze.py [--main f.csv] [--sens f.csv] [--out f.md] [--B 100000]
                                                  [--allow-nondecision]   (synthetic / pilot data only)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e6_seed_check  # noqa: E402
from e5_analyze import Boot, Paired, boot, build_paired, holm  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ALPHA = 0.05
FAMILY = 6
B_DEFAULT = 100_000
B_DESC = 20_000  # descriptive intervals only; no decision depends on them
BOOT_SEED = 20261024
NI_MARGIN = 0.01  # +1 pp
GUARD_MARGIN = -0.05  # -5 pp
GUARD_MIN_N = 50  # fewer both-uncollided seeds in a cell -> that cell is 'insufficient' (reported, not pooled)
N_EXPECTED = 1000
N_EXPECTED_SENS = 200
ARMS = ("M0", "M0C", "M5", "M5A", "M5C", "M6A", "M5M6A")
CELLS8 = tuple(f"{p}-{s}" for p in ("amr", "drone") for s in ("crossing", "swap", "corridors", "rendezvous"))
RDV = ("amr-rendezvous", "drone-rendezvous")
OTHER6 = tuple(c for c in CELLS8 if c not in RDV)
METRICS = ("collided", "P", "stall_frac", "clean")

# item -> (name, test arm, comp arm, cells, kind) ; kind "less" (diff < 0) or "ni" (diff < +1 pp)
FAMILY_ITEMS = {
    "H1a": ("M5+A vs M5, rendezvous 2 cells", "M5A", "M5", RDV, "less"),
    "H1b": ("M5+C vs M5, rendezvous 2 cells", "M5C", "M5", RDV, "less"),
    "H2a": ("M5+A non-inferior to M5, other 6 cells (+1 pp)", "M5A", "M5", OTHER6, "ni"),
    "H2b": ("M5+C non-inferior to M5, other 6 cells (+1 pp)", "M5C", "M5", OTHER6, "ni"),
    "H3a": ("M5+A vs M0, 8 cells", "M5A", "M0", CELLS8, "less"),
    "H3b": ("M5+C vs M0, 8 cells", "M5C", "M0", CELLS8, "less"),
}
# guard: test arm vs M0 on P, 8 cells
GUARDS = {"M5A": "H3a", "M5C": "H3b"}


# ------------------------------------------------------------------------------------- helpers
def contrast(df, test, comp, cells, col, B, seed=BOOT_SEED) -> Boot:
    """Pooled equal-weight paired difference mean(test) - mean(comp) of ``col`` over ``cells``."""
    P = build_paired(df, [test, comp], col, cells=cells)
    if set(P.cells) != set(cells):
        raise ValueError(f"cells missing for {test} vs {comp}: {sorted(set(cells) - set(P.cells))}")
    return boot(P, kind="lin", weights={test: 1.0, comp: -1.0}, B=B, seed=seed)


def p_noninferior(b: Boot, margin: float = NI_MARGIN) -> float:
    """Studentized bootstrap p for H0: diff >= margin  vs  H1: diff < margin."""
    if b.se <= 0:
        return 0.0 if b.theta < margin else 1.0
    return float(np.mean(b.t_star <= (b.theta - margin) / b.se))


def design_problems(df: pd.DataFrame, n_expected: int, cells=CELLS8, arms=ARMS, variants=("main",)) -> list[str]:
    """Completeness of a decision csv: each (variant, cell, arm) has exactly n_expected distinct seeds, same set across arms."""
    out = []
    d = df.copy()
    d["cell"] = d["cell"].astype(str)
    if d.duplicated(["variant", "cell", "arm", "seed"]).any():
        out.append("duplicate (variant, cell, arm, seed) rows")
    for v in variants:
        for c in cells:
            sets = {}
            for a in arms:
                s = set(d[(d.variant == v) & (d.cell == c) & (d.arm == a)].seed)
                sets[a] = s
                if len(s) != n_expected:
                    out.append(f"{v}/{c}/{a}: {len(s)} seeds, expected {n_expected}")
            if len({frozenset(s) for s in sets.values()}) > 1:
                out.append(f"{v}/{c}: arms do not share the same seeds")
    return out


def seeds_problems(df: pd.DataFrame, range_name: str) -> list[str]:
    if not e6_seed_check.in_range(range_name, df.seed):
        return [f"seeds outside the registered range {range_name}"]
    return []


# --------------------------------------------------------------------------------------- family
def analyse_family(main: pd.DataFrame, B: int = B_DEFAULT, seed: int = BOOT_SEED) -> dict:
    items = {}
    for k, (name, test, comp, cells, kind) in FAMILY_ITEMS.items():
        b = contrast(main, test, comp, cells, "collided", B, seed)
        p = p_noninferior(b) if kind == "ni" else b.p_less
        items[k] = dict(name=name, test=test, comp=comp, cells=list(cells), kind=kind, theta=b.theta, se=b.se,
                        p_raw=p, lower95=b.lower95, upper95=b.upper95)
    h = holm({k: v["p_raw"] for k, v in items.items()}, ALPHA, FAMILY)
    # progress guard: P difference (arm - M0) on seeds where NEITHER arm collided (P is frozen at a collision, which
    # would bias the all-seed difference in favour of non-colliding arms); pooled over the cells with enough such seeds.
    nc = main.assign(nocol=~main.collided.astype(bool))
    guards = {}
    for arm in GUARDS:
        P = build_paired(nc, [arm, "M0"], "P", require="nocol", cells=list(CELLS8))
        per, use = {}, []
        for c in CELLS8:
            n = len(P.cells.get(c, []))
            if n < GUARD_MIN_N:
                per[c] = dict(n=n, insufficient=True, theta=float("nan"), lower95=float("nan"), flagged=False)
                continue
            gc = boot(P.one_cell(c), kind="lin", weights={arm: 1.0, "M0": -1.0}, B=min(B, B_DESC), seed=seed)
            per[c] = dict(n=n, insufficient=False, theta=gc.theta, lower95=gc.lower95, flagged=bool(gc.lower95 < GUARD_MARGIN))
            use.append(c)
        if use:
            g = boot(Paired(P.arms, {c: P.cells[c] for c in use}), kind="lin", weights={arm: 1.0, "M0": -1.0}, B=B, seed=seed)
            th, lo = g.theta, g.lower95
        else:
            th = lo = float("nan")
        pa = contrast(main, arm, "M0", CELLS8, "P", min(B, B_DESC), seed)  # descriptive: all seeds
        guards[arm] = dict(theta=th, lower95=lo, passed=bool(use and lo >= GUARD_MARGIN), per_cell=per, cells_used=use,
                           all_seeds=dict(theta=pa.theta, lower95=pa.lower95))
    for k, it in items.items():
        it.update(holm_threshold=h[k]["threshold"], holm_reject=h[k]["reject"])
        if it["holm_reject"]:
            it["status"] = "通過（非劣）" if it["kind"] == "ni" else "通過"
        elif it["kind"] == "ni":
            it["status"] = "非劣未成立"
        else:
            it["status"] = "較差（描述）" if it["lower95"] > 0 else "不確定"
        it["notes"] = []
        if k in ("H3a", "H3b") and it["holm_reject"]:
            arm = it["test"]
            if not guards[arm]["passed"]:
                it["status"] += "，但以進度換得"
                it["notes"].append(f"進度護欄未過：P 差下界 {guards[arm]['lower95']:+.4f} < {GUARD_MARGIN}")
            fl = [c for c, v in guards[arm]["per_cell"].items() if v["flagged"]]

            if fl:
                it["notes"].append("逐格進度護欄被標記的格（描述，不改判定規則）：" + "、".join(fl))
    return dict(items=items, guards=guards)


# ------------------------------------------------------------------------------------ descriptive
def desc_pair(df, test, comp, cells=CELLS8, metrics=METRICS, B=B_DESC):
    """Pooled and per-cell paired differences test - comp for each metric (descriptive; interval = 90 % two-sided)."""
    out = {}
    for m in metrics:
        if m not in df:
            continue
        b = contrast(df, test, comp, cells, m, B)
        per = {}
        for c in cells:
            P = build_paired(df, [test, comp], m, cells=[c])
            if c in P.cells:
                Y = P.cells[c]
                per[c] = dict(test=float(Y[:, 0].mean()), comp=float(Y[:, 1].mean()), n=len(Y))
        out[m] = dict(theta=b.theta, lo90=b.lower95, hi90=b.upper95, per_cell=per)
    return out


def hard_seed_report(main: pd.DataFrame) -> dict:
    """Seeds where M0 collided ("hard" seeds): per arm and cell the rate of clean / collided runs and mean stall_frac / P.
    Pooled = equal-weight mean over the cells that have such seeds. Shows what the guard cannot see: collisions turned into stalling."""
    hard = main[main.arm == "M0"].loc[lambda d: d.collided.astype(bool), ["cell", "seed"]]
    h = main.merge(hard, on=["cell", "seed"])
    out = {}
    for arm in ARMS:
        g = h[h.arm == arm]
        per = {str(c): dict(n=len(x), clean=float(x.clean.astype(float).mean()), collided=float(x.collided.astype(float).mean()),
                            stall_frac=float(x.stall_frac.mean()), P=float(x.P.mean())) for c, x in g.groupby("cell")}
        pooled = {k: float(np.mean([v[k] for v in per.values()])) for k in ("clean", "collided", "stall_frac", "P")} if per else {}
        out[arm] = dict(per_cell=per, pooled=pooled, n_cells=len(per))
    return out


def h2_cells_report(main: pd.DataFrame, B: int) -> dict:
    """Descriptive: per-cell M5A-M5 / M5C-M5 collision-rate difference and one-sided 95 % upper bound (the H2 pooled mean can hide a cell)."""
    out = {}
    for arm in ("M5A", "M5C"):
        out[arm] = {}
        for c in OTHER6:
            b = contrast(main, arm, "M5", (c,), "collided", B)
            out[arm][c] = dict(theta=b.theta, upper95=b.upper95)
    return out


def layered_report(main: pd.DataFrame) -> dict:
    out = {}
    for arm in ("M5A", "M6A", "M5M6A"):
        d = main[main.arm == arm]
        out[arm] = dict(n_infeasible=int(d.n_infeasible.sum()), n_layer_slack=int(d.n_layer_slack.sum()),
                        share=float(d.n_layer_slack.sum() / max(d.n_infeasible.sum(), 1)),
                        runs_with_layer_slack=int((d.n_layer_slack > 0).sum()), n_runs=len(d),
                        per_cell={str(c): int(g.n_layer_slack.sum()) for c, g in d.groupby("cell")})
    return out


def infeasible_report(main: pd.DataFrame) -> dict:
    g = main.groupby(["arm", "cell"]).apply(lambda x: x.n_infeasible.sum() / max(x.n_solves.sum(), 1), include_groups=False)
    return {a: {str(c): float(v) for c, v in g[a].items()} for a in g.index.get_level_values(0).unique()}


def rates_table(df: pd.DataFrame, col: str) -> dict:
    g = df.groupby(["arm", "cell"])[col].mean()
    return {a: {str(c): float(v) for c, v in g[a].items()} for a in g.index.get_level_values(0).unique()}


def analyse(main: pd.DataFrame, sens: pd.DataFrame | None = None, B: int = B_DEFAULT, *, decision: bool = True,
            n_expected: int = N_EXPECTED) -> dict:
    main = main.copy()
    main["cell"] = main["cell"].astype(str)
    problems = design_problems(main, n_expected)
    if decision:
        problems += seeds_problems(main, "E6 decision")
    rep = dict(decision_valid=not problems, problems=problems, n_per_cell=n_expected, B=B, boot_seed=BOOT_SEED)
    if problems and decision:
        rep["note"] = "資料不完整或 seeds 不在登記範圍：不得當作判定"
    rep.update(analyse_family(main, B))
    d = {}
    Bd = min(B, B_DESC)
    d["A_vs_C"] = desc_pair(main, "M5A", "M5C", B=Bd)
    d["M6A_vs_M5A"] = desc_pair(main, "M6A", "M5A", B=Bd)
    d["M5M6A_vs_M5A"] = desc_pair(main, "M5M6A", "M5A", B=Bd)
    d["M0C_vs_M0"] = desc_pair(main, "M0C", "M0", B=Bd)
    d["M5A_vs_M5_all8"] = desc_pair(main, "M5A", "M5", metrics=("collided", "P"), B=Bd)
    d["M5C_vs_M5_all8"] = desc_pair(main, "M5C", "M5", metrics=("collided", "P"), B=Bd)
    d["M5A_vs_M0"] = desc_pair(main, "M5A", "M0", B=Bd)
    d["M5C_vs_M0"] = desc_pair(main, "M5C", "M0", B=Bd)
    d["M5_vs_M0"] = desc_pair(main, "M5", "M0", B=Bd)
    d["hard_seeds"] = hard_seed_report(main)
    d["h2_cells"] = h2_cells_report(main, Bd)
    d["layered"] = layered_report(main)
    d["infeasible_rate"] = infeasible_report(main)
    d["collision_rate"] = rates_table(main, "collided")
    d["progress"] = rates_table(main, "P")
    if sens is not None and len(sens):
        sens = sens.copy()
        sens["cell"] = sens["cell"].astype(str)
        sd = {}
        for v, g in sens.groupby("variant"):
            sd[v] = dict(
                M5A_vs_M5=desc_pair(g, "M5A", "M5", metrics=("collided", "P"), B=min(B, B_DESC)),
                M5C_vs_M5=desc_pair(g, "M5C", "M5", metrics=("collided", "P"), B=min(B, B_DESC)),
                M5A_vs_M0=desc_pair(g, "M5A", "M0", metrics=("collided", "P"), B=min(B, B_DESC)),
                M5A_vs_M5C=desc_pair(g, "M5A", "M5C", metrics=("collided", "P", "stall_frac"), B=min(B, B_DESC)),
                collision_rate=rates_table(g, "collided"))
        d["sens"] = sd
        rep["sens_problems"] = design_problems(sens, N_EXPECTED_SENS, variants=tuple(sorted(sens.variant.unique()))) + (
            seeds_problems(sens, "E6 sensitivity") if decision else [])
    rep["descriptive"] = d
    return rep


# --------------------------------------------------------------------------------------- markdown
def _pp(x):
    return f"{100 * x:+.2f} pp"


def to_markdown(rep: dict) -> str:
    L = ["# E6 結果（確認性）", ""]
    if not rep["decision_valid"]:
        L += ["**警告：這份輸出不是判定**——" + "；".join(rep["problems"][:6]), ""]
    L += [f"- 每格 {rep['n_per_cell']} seeds（配對）；B = {rep['B']}，bootstrap seed {rep['boot_seed']}；Holm 6 項，α = {ALPHA}。", "",
          "## 1. Holm 6 項", "",
          "| 項 | 比較 | 格 | 差（碰撞率） | SE | 單尾 95% 界 | p raw | Holm 門檻 | 判定 |", "|---|---|---|---|---|---|---|---|---|"]
    for k, it in rep["items"].items():
        bound = f"上界 {_pp(it['upper95'])}" if it["kind"] == "ni" or it["status"].startswith("通過") else f"上界 {_pp(it['upper95'])}／下界 {_pp(it['lower95'])}"
        L.append(f"| {k} | {it['name']} | {len(it['cells'])} | {_pp(it['theta'])} | {100 * it['se']:.2f} pp | {bound} | "
                 f"{it['p_raw']:.5f} | {it['holm_threshold']:.5f} | {it['status']} |")
    notes = [(k, n) for k, it in rep["items"].items() for n in it["notes"]]
    if notes:
        L += ["", "附註：", *[f"- {k}：{n}" for k, n in notes]]
    L += ["", "## 2. 進度護欄（P 差，臂 − M0，只取兩臂都沒碰撞的 seed，合併後單尾 95% 下界須 ≥ −5 pp）", "",
          "| 臂 | 合併差 | 下界 | 護欄 | 納入格數 | 被標記的格 | 樣本不足的格 |", "|---|---|---|---|---|---|---|"]
    for arm, g in rep["guards"].items():
        fl = "、".join(f"{c}（{v['theta']:+.3f}，下界 {v['lower95']:+.3f}）" for c, v in g["per_cell"].items() if v["flagged"]) or "無"
        ins = "、".join(c for c, v in g["per_cell"].items() if v["insufficient"]) or "無"
        L.append(f"| {arm} | {g['theta']:+.4f} | {g['lower95']:+.4f} | {'通過' if g['passed'] else '未過'} | {len(g['cells_used'])} | {fl} | {ins} |")
    L += ["", "逐格 P 差（臂 − M0；括號為單尾 95% 下界與可用 seed 數）：", "", "| 格 | " + " | ".join(rep["guards"]) + " |", "|---|" + "---|" * len(rep["guards"])]
    for c in CELLS8:
        L.append(f"| {c} | " + " | ".join("樣本不足（n=%d）" % g["per_cell"][c]["n"] if g["per_cell"][c]["insufficient"] else
                                         f"{g['per_cell'][c]['theta']:+.3f}（{g['per_cell'][c]['lower95']:+.3f}，n={g['per_cell'][c]['n']}）"
                                         for g in rep["guards"].values()) + " |")
    L += ["", "描述：全部 seed 的 8 格合併 P 差（含碰撞凍結效應，不用於規則）：" +
          "；".join(f"{a} {g['all_seeds']['theta']:+.4f}（下界 {g['all_seeds']['lower95']:+.4f}）" for a, g in rep["guards"].items())]
    d = rep["descriptive"]
    L += ["", "## 3. 描述（不進家族；區間為 90% 雙側，= 兩個單尾 95% 界）", ""]
    titles = {"M5_vs_M0": "M5 − M0（E5 的 M5 基準；歸因於修補要看 H1／H2，H3 只說相對 M0 的整體水準）", "M5A_vs_M0": "M5+A − M0", "M5C_vs_M0": "M5+C − M0", "A_vs_C": "M5+A − M5+C", "M6A_vs_M5A": "M6+A − M5+A", "M5M6A_vs_M5A": "M5+M6+A − M5+A", "M0C_vs_M0": "M0+C − M0",
              "M5A_vs_M5_all8": "M5+A − M5（8 格）", "M5C_vs_M5_all8": "M5+C − M5（8 格）"}
    for key, title in titles.items():
        L += [f"### {title}（8 格合併）", "", "| 指標 | 差 | 90% 區間 |", "|---|---|---|"]
        for m, v in d[key].items():
            L.append(f"| {m} | {v['theta']:+.4f} | [{v['lo90']:+.4f}, {v['hi90']:+.4f}] |")
        if key in ("M5_vs_M0", "M5A_vs_M0", "M5C_vs_M0", "M0C_vs_M0"):  # per-cell values (test / comp), the guard cannot see these
            L += ["", "逐格（臂／M0）：", "", "| 指標 | " + " | ".join(CELLS8) + " |", "|---|" + "---|" * len(CELLS8)]
            for m, v in d[key].items():
                L.append(f"| {m} | " + " | ".join(f"{v['per_cell'][c]['test']:.3f}／{v['per_cell'][c]['comp']:.3f}" for c in CELLS8) + " |")
        L.append("")
    L += ["### H2 逐格差（描述）：M5+A − M5、M5+C − M5，其餘 6 格（H2 判定用 6 格等權合併平均；單格可能退步更多）", "",
          "| 臂 | " + " | ".join(OTHER6) + " |", "|---|" + "---|" * len(OTHER6)]
    for a, v in d["h2_cells"].items():
        L.append(f"| {a} | " + " | ".join(f"{_pp(v[c]['theta'])}（上界 {_pp(v[c]['upper95'])}）" for c in OTHER6) + " |")
    L += ["", "### 在 M0 碰撞的 seeds 上各臂的表現（難 seed；護欄與 H3 看不到的部分）", "",
          "pooled = 有這類 seed 的格等權平均；每格 n 見 JSON。stall 包含抵達目標後靜止，必須與 clean 一起讀，不單獨解讀。", "",
          "| 臂 | clean 率 | 碰撞率 | stall | P | 格數 |", "|---|---|---|---|---|---|"]
    for a, v in d["hard_seeds"].items():
        pl = v["pooled"]
        if pl:
            L.append(f"| {a} | {pl['clean']:.3f} | {pl['collided']:.3f} | {pl['stall_frac']:.3f} | {pl['P']:.3f} | {v['n_cells']} |")
    L += ["", "逐格 stall／clean（臂 × 格，M0 碰撞的 seeds）：", "", "| 臂 | " + " | ".join(CELLS8) + " |", "|---|" + "---|" * len(CELLS8)]
    for a, v in d["hard_seeds"].items():
        L.append(f"| {a} | " + " | ".join(f"stall {v['per_cell'][c]['stall_frac']:.2f}／clean {v['per_cell'][c]['clean']:.2f}／碰撞 {v['per_cell'][c]['collided']:.2f}／P {v['per_cell'][c]['P']:.2f}（n={v['per_cell'][c]['n']}）" if c in v["per_cell"] else "—" for c in CELLS8) + " |")
    L += ["", "### 各臂逐格碰撞率", "", "| 臂 | " + " | ".join(CELLS8) + " |", "|---|" + "---|" * len(CELLS8)]
    for a in ARMS:
        L.append(f"| {a} | " + " | ".join(f"{d['collision_rate'][a][c]:.3f}" for c in CELLS8) + " |")
    L += ["", "### 各臂逐格進度 P", "", "| 臂 | " + " | ".join(CELLS8) + " |", "|---|" + "---|" * len(CELLS8)]
    for a in ARMS:
        L.append(f"| {a} | " + " | ".join(f"{d['progress'][a][c]:.3f}" for c in CELLS8) + " |")
    L += ["", "### 無解率（n_infeasible / n_solves）", "", "| 臂 | " + " | ".join(CELLS8) + " |", "|---|" + "---|" * len(CELLS8)]
    for a in ARMS:
        L.append(f"| {a} | " + " | ".join(f"{d['infeasible_rate'][a][c]:.3f}" for c in CELLS8) + " |")
    L += ["", "### layered 退回全列 slack", "", "| 臂 | 無解次數 | 退回全列 slack 次數 | 比例 | 有發生的 run／總 run |", "|---|---|---|---|---|"]
    for a, v in d["layered"].items():
        L.append(f"| {a} | {v['n_infeasible']} | {v['n_layer_slack']} | {v['share']:.4f} | {v['runs_with_layer_slack']}／{v['n_runs']} |")
    L += ["", "layered 退回全列 slack 次數（逐格）：", "", "| 臂 | " + " | ".join(CELLS8) + " |", "|---|" + "---|" * len(CELLS8)]
    for a, v in d["layered"].items():
        L.append(f"| {a} | " + " | ".join(str(v["per_cell"].get(c, 0)) for c in CELLS8) + " |")
    if "sens" in d:
        L += ["", "## 4. 敏感度（只描述）", ""]
        for v, s in d["sens"].items():
            L += [f"### 變體 {v}", "", "| 比較 | 指標 | 差（8 格合併） | 90% 區間 |", "|---|---|---|---|"]
            for key in ("M5A_vs_M5", "M5C_vs_M5", "M5A_vs_M0", "M5A_vs_M5C"):
                for m, x in s[key].items():
                    L.append(f"| {key} | {m} | {x['theta']:+.4f} | [{x['lo90']:+.4f}, {x['hi90']:+.4f}] |")
            L += ["", "逐格碰撞率：", "", "| 臂 | " + " | ".join(CELLS8) + " |", "|---|" + "---|" * len(CELLS8)]
            for a in ARMS:
                if a in s["collision_rate"]:
                    L.append(f"| {a} | " + " | ".join(f"{s['collision_rate'][a].get(c, float('nan')):.3f}" for c in CELLS8) + " |")
            L.append("")
    return "\n".join(L) + "\n"


def main():
    opt = lambda k, d=None: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d  # noqa: E731
    main_f = Path(opt("--main", ROOT / "results" / "e6" / "main_runs.csv"))
    sens_f = Path(opt("--sens", ROOT / "results" / "e6" / "sens_runs.csv"))
    out = Path(opt("--out", ROOT / "results" / "e6" / "e6_analysis.md"))
    B = int(opt("--B", B_DEFAULT))
    nd = "--allow-nondecision" in sys.argv
    df = pd.read_csv(main_f, dtype={"cell": str})
    sens = pd.read_csv(sens_f, dtype={"cell": str}) if sens_f.exists() else None
    rep = analyse(df, sens, B, decision=not nd, n_expected=int(opt("--n", N_EXPECTED)) if nd else N_EXPECTED)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(to_markdown(rep))
    out.with_suffix(".json").write_text(json.dumps(rep, indent=1, default=float))
    print(f"wrote {out}; decision_valid={rep['decision_valid']}")


if __name__ == "__main__":
    main()
