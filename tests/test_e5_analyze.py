"""e5_analyze.py on SYNTHETIC data (it has never seen decision data): statistics, Holm, gates, notes."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import e5_analyze as A  # noqa: E402

B = 400


def synth_s1(effects=None, n=60, cells=13, seed=0, reach=None, base_scale=0.05, loss=None):
    """Rows like e5_run.py writes. Depth x = base * lognormal * (zero-inflation) * effect[arm]."""
    rng = np.random.default_rng(seed)
    effects = effects or {}
    reach = reach or {}  # kept as the name of the knob: arm -> progress LOSS in this synthetic model (see below)
    loss = loss or {}
    rows = []
    for c in range(cells):
        for s in range(n):
            z = rng.lognormal(0, 1.0)
            u = rng.random()
            for arm in A.S1_ARMS:
                x = base_scale * z * effects.get(arm, 1.0) * (1 + 0.1 * rng.standard_normal())
                ok = rng.random() < 1.0
                lo = 0.2 + (0.02 if arm != "M0" else 0.0) + loss.get(arm, 0.0)  # progress loss E = P_ref - P
                rows.append(dict(dataset="s1", cell=str(c), variant="main", arm=arm, seed=70000 + s,
                                 x=max(x, 0.0), reach=ok, clean=ok, collided=False, P=0.8 - lo, P_ref=0.8, E=lo, n_ghost=0, n_rows=10, age_n=10, n_over_amax=0, n_infeasible=0, n_solves=10))
    return pd.DataFrame(rows)


def synth_s2(p_by_arm, n=400, cells=8, seed=1, loss=None):
    rng = np.random.default_rng(seed)
    loss = loss or {}
    rows = []
    for c in range(cells):
        for s in range(n):
            u = rng.random()
            for arm in A.S2_ARMS:
                col = u < p_by_arm.get(arm, 0.2)  # same uniform for all arms: strongly paired
                ok = True
                lo = 0.1 + loss.get(arm, 0.0)
                rows.append(dict(dataset="s2", cell=f"c{c}", variant="main", arm=arm, seed=80000 + s,
                                 collided=bool(col), reach=ok, clean=ok and not col, x=0.0, P=0.8 - lo, P_ref=0.8, E=lo, n_ghost=0, n_rows=10, age_n=10, n_over_amax=0, n_infeasible=0, n_solves=10))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------- Holm
def test_holm_stepdown_thresholds_and_stop():
    h = A.holm({1: 0.0001, 2: 0.004, 3: 0.03, 4: 0.5, 5: 0.9, 6: 0.9, 7: 0.9, 8: 0.9})
    assert h[1]["threshold"] == pytest.approx(0.05 / 8) and h[1]["reject"]
    assert h[2]["threshold"] == pytest.approx(0.05 / 7) and h[2]["reject"]
    assert h[3]["threshold"] == pytest.approx(0.05 / 6) and not h[3]["reject"]  # 0.03 > 0.0083
    assert not h[4]["reject"]
    h = A.holm({1: 0.009, 2: 0.0001, 3: 0.0002, 4: 0.9, 5: 0.9, 6: 0.9, 7: 0.9, 8: 0.9})
    assert h[2]["reject"] and h[3]["reject"] and not h[1]["reject"]  # 0.009 > 0.05/6 stops the walk


# ---------------------------------------------------------------------------- bootstrap properties
def test_bootstrap_p_is_roughly_the_normal_p_and_se_is_the_bootstrap_sd():
    rng = np.random.default_rng(3)
    cells = {str(c): np.stack([rng.normal(0.0, 1, 80) + 0.0, rng.normal(0.0, 1, 80)], 1) for c in range(4)}
    cells["0"][:, 0] -= 0.25
    P = A.Paired(["a", "b"], cells)
    r = A.boot(P, kind="lin", weights={"a": 1.0, "b": -1.0}, B=6000)
    assert r.p_less == pytest.approx(norm.cdf(r.theta / r.se), abs=0.06)
    th_boot = r.theta + r.t_star * r.se  # t* is studentized: only a crude check on SE
    assert 0.5 < np.std(r.t_star) < 2.0
    assert r.lower95 < r.theta < r.upper95


def test_ln_ratio_with_epsilon_survives_all_zero_arms():
    Z = {str(c): np.zeros((50, 2)) for c in range(3)}
    r = A.boot(A.Paired(["a", "b"], Z), kind="ln", a="a", b="b", B=200)
    assert r.theta == 0.0 and r.se == 0.0 and r.p_less == 1.0 and np.isfinite(r.lower95)
    Z["0"][:5, 0] = 0.01
    r = A.boot(A.Paired(["a", "b"], Z), kind="ln", a="a", b="b", B=500)
    assert np.isfinite(r.theta) and r.theta > 0  # a has positive mass: ratio above 1, p_less large
    expected = np.log((0.01 * 5 / 50 / 3 + A.EPS) / A.EPS)
    assert r.theta == pytest.approx(expected)


def test_bootstrap_is_reproducible():
    rng = np.random.default_rng(0)
    P = A.Paired(["a", "b"], {"0": rng.random((40, 2))})
    a = A.boot(P, kind="ln", a="a", b="b", B=300)
    b = A.boot(P, kind="ln", a="a", b="b", B=300)
    assert a.p_less == b.p_less and np.array_equal(a.t_star, b.t_star)


# ---------------------------------------------------------------------------------- the family
def test_null_data_passes_nothing():
    rep = A.analyse(synth_s1(), synth_s2({}), {}, B=B)
    assert not any(it["status"] == "通過" for it in rep["items"].values())


def test_true_effects_pass_and_item7_needs_its_gate():
    eff = {"M2": 0.4, "P": 0.5, "M1p99": 0.05, "D": 0.5, "M5": 0.05}
    rep = A.analyse(synth_s1(eff, n=120), synth_s2({"M5": 0.10, "DM5": 0.2, "M5M6": 0.07}, n=800), {}, B=B)
    st = {n: it["status"] for n, it in rep["items"].items()}
    assert st[1] == st[2] == st[3] == st[5] == "通過"
    assert st[4] == "通過" and st[7] == "通過"
    assert st[6] == "通過" and st[8] == "通過"
    # item 7 fails when M5 is as bad as M0 although M1-p99 is great (retains < 80 %)
    rep = A.analyse(synth_s1({"M1p99": 0.05, "M5": 0.9}, n=120), None, {}, B=B)
    assert rep["items"][7]["status"] != "通過"


def test_ln_items_use_pooled_means_not_cell_ratios():
    df = synth_s1({"M2": 0.5})
    X = A.build_paired(df, A.S1_ARMS, "x")
    r = A.boot(X, kind="ln", a="M2", b="M0", B=100)
    d0, d2 = A.mean_over_cells(X, "M0"), A.mean_over_cells(X, "M2")
    assert r.theta == pytest.approx(np.log((d2 + A.EPS) / (d0 + A.EPS)))


def test_f_multiplies_only_s1_p_values():
    eff = {"M2": 0.8}
    df1 = synth_s1(eff, n=80)
    r3 = A.analyse(df1, synth_s2({}), {"f": 3}, B=B)["items"]
    r5 = A.analyse(df1, synth_s2({}), {"f": 5}, B=B)["items"]
    assert r5[1]["p_adj"] == pytest.approx(min(1.0, r5[1]["p_raw"] * 5)) and r3[1]["p_adj"] == pytest.approx(min(1.0, r3[1]["p_raw"] * 3))
    assert r3[6]["p_adj"] == r3[6]["p_raw"]  # S2 items are not multiplied


# ----------------------------------------------------------------------------------------- gates
def test_base_arm_disabled_makes_items_not_decidable():
    eff = {"M1p99": 0.05, "D": 0.5, "M5": 0.05}
    rep = A.analyse(synth_s1(eff, n=100, loss={"M1p99": 0.2}), None, {}, B=B)
    for n in (2, 4, 7):
        assert "基準臂失能" in rep["items"][n]["status"]
    assert rep["items"][5]["status"] == "通過"


def test_progress_guard_blocks_a_win_bought_with_stagnation():
    rep = A.analyse(synth_s1({"M5": 0.1}, n=100, loss={"M5": 0.2}), None, {}, B=B)
    assert "以進度換得" in rep["items"][5]["status"]
    rep = A.analyse(synth_s1({"M2": 0.1}, n=100, loss={"M2": 0.2}), None, {}, B=B)
    assert any("進度下降" in nt for nt in rep["items"][1]["notes"])
    s2 = synth_s2({"M5": 0.05, "M5M6": 0.03}, n=600, loss={"M5M6": 0.3})
    rep = A.analyse(None, s2, {}, B=B)
    assert "以進度換得" in rep["items"][8]["status"]  # item 6's E-match (2 pp) already catches a progress-for-safety trade


def test_calibration_failures_and_item7_gate():
    eff = {"M1p99": 0.05, "D": 0.5}
    cal = {str(c): dict(matched=(c > 2), baseline_disabled=False) for c in range(13)}  # 3 failures > 2
    rep = A.analyse(synth_s1(eff, n=100), None, {"delta_D_calibration": cal}, B=B)
    assert "匹配失敗" in rep["items"][4]["status"]
    rep = A.analyse(synth_s1({"M1p99": 1.0, "M5": 0.5}, n=100), None, {}, B=B)  # M0 - M1 = 0: gate fails
    assert "前置閘門" in rep["items"][7]["status"]
    cal = {str(c): dict(matched=False, baseline_disabled=False) for c in range(8)}
    rep = A.analyse(None, synth_s2({"M5": 0.1, "DM5": 0.2}), {"delta_DM5_calibration": cal}, B=B)
    assert "匹配失敗" in rep["items"][6]["status"]


def test_post_hoc_matching_check_flags_a_less_conservative_d():
    df = synth_s1({"M1p99": 0.05, "D": 0.5}, n=100)
    df.loc[df.arm == "D", "E"] = 0.05  # D much less conservative than M1-p99 (E 0.3); P unchanged
    rep = A.analyse(df, None, {}, B=B)
    assert "保守度不匹配" in rep["items"][4]["status"]


def test_worst_cell_note_for_item7_and_contribution_report():
    df = synth_s1({"M1p99": 0.05, "M5": 0.05}, n=100)
    bad = (df.cell == "2") & (df.arm == "M5")
    df.loc[bad, "x"] = df.loc[bad, "x"] + 0.5  # M5 much worse than M1 in cell 2 (b_2 = 0.0562)
    rep = A.analyse(df, None, {}, B=B)
    assert any("格 2" in nt for nt in rep["items"][7]["notes"])
    assert set(rep["descriptive"]["S1_contrib_cells"]) == {"2", "12"}


def test_no_seed_is_ever_excluded():
    df = synth_s1(n=30)
    X = A.build_paired(df, A.S1_ARMS, "x")
    assert all(len(v) == 30 for v in X.cells.values())
    assert A.rates(df)["M0"]["P"] == pytest.approx(0.8 - 0.2)


def test_match_check_uses_two_percentage_points():
    df = synth_s1({"M1p99": 0.05, "D": 0.5}, n=100)
    df.loc[df.arm == "D", "E"] = df.loc[df.arm == "M1p99", "E"].to_numpy() - 0.03  # 3 pp less conservative
    assert "保守度不匹配" in A.analyse(df, None, {}, B=B)["items"][4]["status"]
    df.loc[df.arm == "D", "E"] = df.loc[df.arm == "M1p99", "E"].to_numpy() - 0.01  # within 2 pp
    assert "保守度不匹配" not in A.analyse(df, None, {}, B=B)["items"][4]["status"]


def test_null_calibration_runs_and_returns_the_three_f_levels():
    rng = np.random.default_rng(0)
    base = {str(c): np.abs(rng.standard_normal(40)) * 0.02 for c in range(3)}
    out = A.null_calibration(base, pi=0.3, m1=0.1, n=40, reps=6, B=200)
    assert set(out["items1_5_split"]) == {3, 4, 5} and "f_chosen" in out
    assert all(0.0 <= v <= 1.0 for k in out if k != "f_chosen" for v in out[k].values())


def test_markdown_report_renders():
    rep = A.analyse(synth_s1(n=30), synth_s2({}, n=100), {}, B=300)
    assert "| 1 |" in A.to_markdown(rep)
