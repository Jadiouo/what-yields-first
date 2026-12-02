"""e6_run.py / e6_seed_check.py plumbing. Tiny runs use UNREGISTERED seeds; nothing is written under results/."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import e5_run as R5  # noqa: E402
import e6_run as R  # noqa: E402
import e6_seed_check as SC  # noqa: E402
from mrdc.controllers.base import Controller  # noqa: E402
from mrdc.controllers.cbf import M0, M5, SafetyFilter  # noqa: E402
from mrdc.controllers.cbf_e6 import SafetyFilterE6  # noqa: E402
from mrdc.messages import NeighborMsg  # noqa: E402

SEED = 900001  # outside every registered range
CELL = {c.key: c for c in R5.s2_cells()}["drone-rendezvous"]


# ------------------------------------------------------------------------------------ seeds
def test_no_overlap_with_any_earlier_range_and_lengths():
    SC.check()
    assert SC.overlaps() == []
    # every earlier range named in the spec is covered by a registered range, and no E6 range touches any of them
    earlier = [(0, 29), (10000, 19999), (20000, 20039), (30000, 30039), (40000, 40039), (50000, 50199), (60000, 60019),
               (70000, 70199), (80000, 81499), (82000, 82199), (90000, 90199), (92000, 92049)]
    old = [(lo, hi) for _, lo, hi, _ in SC.PRIOR + SC.EXPLORE]
    for lo, hi in earlier:
        assert any(a <= lo and hi <= b for a, b in old + [(90000, 90199)]), (lo, hi)
    for n, lo, hi, _ in SC.E6:
        for m, lo2, hi2, _ in SC.PRIOR + SC.EXPLORE:
            assert hi < lo2 or hi2 < lo, (n, m)


def test_overlap_detection_and_range_refusal():
    assert SC.in_range("E6 decision", range(93000, 94000)) and not SC.in_range("E6 decision", [94000])
    assert not SC.in_range("E6 decision", [92999]) and not SC.in_range("E6 sensitivity", [93999])
    assert not SC.in_range("E6 decision", [])
    old = SC.ALL
    try:
        SC.ALL = old + [("bad", 93500, 93600, "")]
        with pytest.raises(RuntimeError):
            SC.check()
    finally:
        SC.ALL = old
    SC.check()


def test_pilot_uses_only_unused_exploration_seeds():
    lo, hi = SC.RANGES["E6 pilot"]
    assert (lo, hi) == (90150, 90199)
    assert all(hi2 < lo or hi < lo2 for n, lo2, hi2, _ in SC.ALL if n != "E6 pilot")


def test_plan_sizes_and_refusal(monkeypatch):
    p = R.plan("main")
    assert len(p) == 8 * 1000 and sum(len(t[3]) for t in p) == 8 * 1000 * 7
    s = R.plan("sens")
    assert len(s) == 2 * 8 * 200 and {t[2] for t in s} == {"dur1000", "pos"}
    assert len(R.plan("pilot")) == 8 * 10 and min(t[1] for t in R.plan("pilot")) == 90150
    assert {t[1] for t in p} == set(range(93000, 94000))
    assert [c.key for c in R5.s2_cells()] == [t[0].key for t in p[::1000]]
    monkeypatch.setitem(R.SETS, "bad", ("E6 decision", 92990, 20, ("main",)))
    with pytest.raises(RuntimeError):
        R.plan("bad")
    with pytest.raises(RuntimeError):
        R.plan("main", n=1001)


def test_arm_table():
    assert list(R.ARMS) == ["M0", "M0C", "M5", "M5A", "M5C", "M6A", "M5M6A"]
    assert R.ARMS["M0"][1] is None and R.ARMS["M5"][1] is None  # untouched E5 path
    assert R.ARMS["M5A"] == ("M5", "layered") and R.ARMS["M5C"] == ("M5", "stop")
    assert R.ARMS["M6A"][0] == "M6" and R.ARMS["M5M6A"][0] == "M5M6"


# ------------------------------------------------------------------------------- counting
class Const(Controller):
    def __init__(self, u):
        self.u = np.asarray(u, float)

    def compute(self, *a):
        return self.u


def msgs(positions, t=1.0, age=0.0):
    return [NeighborMsg(id=k + 1, state=np.asarray(p, float), u_prev=np.zeros(2), stamp=t - age) for k, p in enumerate(positions)]


def _filters(u, mit):
    return {
        "orig": SafetyFilter(Const(u), 1.0, 1.5, gamma=2.0, mitigation=mit()),
        "slack": SafetyFilterE6(Const(u), 1.0, 1.5, gamma=2.0, mitigation=mit()),
        "slack+log": SafetyFilterE6(Const(u), 1.0, 1.5, gamma=2.0, mitigation=mit(), log=[]),
        "stop": SafetyFilterE6(Const(u), 1.0, 1.5, gamma=2.0, mitigation=mit(), fallback="stop"),
        "layered": SafetyFilterE6(Const(u), 1.0, 1.5, gamma=2.0, mitigation=mit(), fallback="layered"),
    }


@pytest.mark.parametrize("name,pos,age,inf_m0,inf_m5", [
    ("feasible", [[3.0, 0.0]], 0.0, 0, 0),
    ("inflation-only", [[1.5, 0.0]], 0.5, 0, 1),  # d_safe row fine; the aged (M5) row is infeasible
    ("true-infeasible", [[0.5, 0.0], [-0.5, 0.2], [0.0, 0.6]], 0.0, 1, 1),  # boxed in even at the original d_safe
])
def test_every_fallback_counts_the_same_hard_qp_infeasibility(name, pos, age, inf_m0, inf_m5):
    """n_infeasible = hard-QP failures of the FIRST call, identical for every fallback; the fallback only changes u."""
    for mit, inf in ((lambda: M0(), inf_m0), (lambda: M5(1.5, 0.1, 5.0), inf_m5)):
        fs = _filters(np.array([1.0, 0.0]), mit)
        for f in fs.values():
            f.compute(0, np.zeros(3), msgs(pos, age=age), 1.0)
        n = {k: (f.stats.n_solves, f.stats.n_infeasible) for k, f in fs.items()}
        assert set(n.values()) == {(1, inf)}, (name, n)
        assert fs["layered"].n_layer_slack == (1 if name == "true-infeasible" else 0)


def test_counts_are_per_call_not_per_row():
    f = SafetyFilterE6(Const([1.0, 0.0]), 1.0, 1.5, gamma=2.0, fallback="layered")
    for _ in range(3):
        f.compute(0, np.zeros(3), msgs([[0.5, 0.0], [-0.5, 0.2], [0.0, 0.6]]), 1.0)
    assert f.stats.n_solves == 3 and f.stats.n_infeasible == 3 and f.n_layer_slack == 3


def _stats_of_swapped_run(wrap):
    sim, sc, meters, _ = R5.build_sim(CELL, "M5", SEED, R5.Frozen(), horizon=R5.sc_duration(CELL, SEED) + 10.0)
    if wrap:
        for m in meters:
            m.inner = SafetyFilterE6.from_filter(m.inner, fallback="slack", log=[])
    states = R5.run_fixed(sim, sc.duration)
    st = [m.inner.stats for m in meters]
    return states, (sum(s.n_solves for s in st), sum(s.n_infeasible for s in st), sum(s.n_modified for s in st))


def test_e6_logging_path_counts_and_trajectory_equal_the_original_path_in_a_real_run():
    s0, c0 = _stats_of_swapped_run(False)
    s1, c1 = _stats_of_swapped_run(True)
    assert c0 == c1 and np.array_equal(s0, s1)
    assert c0[1] > 0  # drone-rendezvous with M5 really exercises the fallback


# ------------------------------------------------------------------- E6 rows == E5 rows (M0, M5)
def test_M0_and_M5_rows_equal_E5_run_arm_columns_exactly():
    pref = R5.ref_progress(CELL, SEED, R5.Frozen())
    for arm in ("M0", "M5"):
        new = R.run_arm(CELL, arm, SEED, pref)
        old = R5.run_arm(CELL, arm, SEED, R5.Frozen(), pref)
        for col in R.E5_COLUMNS:
            a, b = new[col], old[col]
            assert (pd.isna(a) and pd.isna(b)) or a == b, (arm, col, a, b)
        assert new["fallback"] == "slack" and new["n_layer_slack"] == 0


def test_E6_arms_run_and_report_fallback_columns():
    pref = R5.ref_progress(CELL, SEED, R5.Frozen())
    rows = {a: R.run_arm(CELL, a, SEED, pref) for a in ("M5A", "M5C")}
    assert rows["M5A"]["fallback"] == "layered" and rows["M5C"]["fallback"] == "stop"
    assert rows["M5C"]["n_layer_slack"] == 0
    for r_ in rows.values():
        assert 0.0 <= r_["stall_frac"] <= 1.0 and r_["n_solves"] > 0 and r_["P_ref"] == pref


# --------------------------------------------------------------------------- invariance machinery
def test_compare_rows_detects_a_difference_and_ignores_timing():
    pref = R5.ref_progress(CELL, SEED, R5.Frozen())
    row = R.run_arm(CELL, "M0", SEED, pref)
    old = pd.DataFrame([{**row, "wall_s": 123.0, "git": "x"}])
    new = pd.DataFrame([row])
    assert R.compare_rows(new, old) == []
    old2 = old.copy()
    old2.loc[0, "P"] = np.nextafter(old2.loc[0, "P"], 1.0)  # one ulp
    bad = R.compare_rows(new, old2)
    assert len(bad) == 1 and bad[0][1] == "P"
    assert R.compare_rows(new.assign(seed=SEED + 1), old)[0][1] == "missing in E5 csv"


def test_invariance_covers_main_dur1000_and_pos_in_all_cells():
    t = R.invariance_tasks()
    assert len(t) == 8 * (3 + 1 + 1) and {x[2] for x in t} == {"main", "dur1000", "pos"}
    assert {x[1] for x in t if x[2] == "dur1000"} == {82000} and {x[1] for x in t if x[2] == "pos"} == {82199}
    assert all(x[3] == ("M0", "M5") for x in t)
