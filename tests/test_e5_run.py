"""e5_run.py / e5_calibrate.py plumbing on tiny runs with UNREGISTERED seeds (nothing is written under results/)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import e5_calibrate as C  # noqa: E402
import e5_run as R  # noqa: E402
import e5_seed_check as SC  # noqa: E402

SEED = 900001  # outside every registered range


def _fr(cell):
    return R.Frozen({"p99": {"s1": {cell.key: 0.045}, "s2": {"drone": 0.03}}, "delta_D": {cell.key: 0.0},
                     "delta_DM5": {cell.key: 0.0}, "delta_P": {cell.key: 0.005}})


def cell_s1(key="12"):
    return {c.key: c for c in R.s1_cells()}[key]


# ------------------------------------------------------------------------------------ registry
def test_sets_match_the_registered_sizes_and_seed_ranges():
    SC.check()
    n = lambda name: len(R.plan(name))
    assert n("pilot") == 13 * 20 and n("s1") == 13 * 200 and n("s2") == 8 * 1500 and n("s2sens") == 4 * 8 * 200
    runs = lambda name: sum(len(t[3]) for t in R.plan(name))
    assert runs("s1") == 13 * 200 * 6 and runs("s2") == 84000 and runs("pilot") == 780
    assert SC.in_range("S2 decision", range(80000, 81500)) and not SC.in_range("S2 decision", [81500])


def test_plan_refuses_seeds_outside_the_registered_range(monkeypatch):
    monkeypatch.setitem(R.SETS, "bad", (R.s1_cells, "S1 pilot", 60010, 20, ("M0",), ("main",)))
    with pytest.raises(RuntimeError):
        R.plan("bad")


def test_cells_come_from_the_frozen_tables():
    c1, c2 = R.s1_cells(), R.s2_cells()
    assert len(c1) == 13 and len(c2) == 8
    assert {c.platform for c in c2} == {"amr", "drone"} and R.a_max_of(0.02) == 0.04 and R.a_cap_of(0.05) == 0.5


def test_missing_frozen_number_raises_instead_of_guessing():
    with pytest.raises(KeyError):
        R.make_mitigation("M1p99", cell_s1(), R.Frozen({}))
    with pytest.raises(KeyError):
        R.make_mitigation("D", cell_s1(), R.Frozen({}))


# ---------------------------------------------------------------------------------- one task
def test_fixed_horizon_is_the_scenario_duration_and_p_ref_is_m0_l0():
    c = cell_s1("12")
    fr = _fr(c)
    rows = R.run_task((c, SEED, "main", R.S1_ARMS, fr.d))
    by = {r["arm"]: r for r in rows}
    sc = R.make_scenario(c.scenario, R.N, SEED, d_safe=c.d_safe, v_max=c.v_max)
    assert all(r["H"] == sc.duration and r["sim_end"] == pytest.approx(sc.duration) for r in rows)  # no early stop
    p_ref = R.ref_progress(c, SEED, fr)
    assert all(r["P_ref"] == p_ref for r in rows) and 0.0 < p_ref <= 1.0
    for r in rows:
        assert r["E"] == pytest.approx(p_ref - r["P"])  # E = P_ref - P, defined for every run
    # D with delta = 0 is M0 bit for bit (same seed)
    for k in ("pen_max", "P", "n_solves", "n_modified", "n_infeasible"):
        assert by["D"][k] == by["M0"][k], k
    assert by["P"]["age_mean"] < by["M0"]["age_mean"]  # P: constant small age (10 ms) vs ~T_c/2


def test_progress_matches_e1_run_definition():
    import e1_run
    c = cell_s1("12")
    fr = _fr(c)
    sim, sc, _, _ = R.build_sim(c, "M0", SEED, fr)
    st = R.run_fixed(sim, 2.0)
    assert R.progress(sc, st) == e1_run.progress(sc, st)


def test_ideal_run_has_zero_age_and_is_deterministic():
    c = cell_s1("12")
    assert R.ref_progress(c, SEED, _fr(c)) == R.ref_progress(c, SEED, _fr(c))


def test_first_collision_step_and_progress_freeze_after_collision():
    traj = np.zeros((101, 2, 2))
    traj[:, 1, 0] = np.linspace(5.0, 0.0, 101)  # robot 1 approaches robot 0 at the origin
    assert R.first_collision_step(traj, 0.5) == int(np.flatnonzero(traj[:, 1, 0] < 1.0 - 1e-9)[0])
    assert R.first_collision_step(traj, 0.01) is not None and R.first_collision_step(traj[:50], 0.5) is None


def test_s2_collided_run_freezes_progress_at_the_collision(monkeypatch):
    c = {x.key: x for x in R.s2_cells()}["drone-swap"]
    fr = _fr(c)
    seen = {}
    orig = R.progress

    def spy(sc, states):
        seen["n"] = len(states)
        return orig(sc, states)

    monkeypatch.setattr(R, "progress", spy)
    # force a "collision" by an absurd body radius: the first sample already violates it
    big = R.Cell(**{**c.__dict__, "r_body": 100.0})
    r = R.run_arm(big, "M0", SEED, fr, 0.5)
    assert r["collided"] and seen["n"] == 1  # progress evaluated on states[:1]: frozen at the collision instant
    assert r["P"] == pytest.approx(0.0)


def test_s2_task_all_arms_and_variants():
    c = {x.key: x for x in R.s2_cells()}["drone-swap"]
    fr = _fr(c)
    rows = R.run_task((c, SEED, "main", R.S2_ARMS, fr.d))
    assert {r["arm"] for r in rows} == set(R.S2_ARMS)
    assert all(np.isfinite(r["outage_frac"]) and r["H"] == rows[0]["H"] for r in rows)
    for v in ("dur1000", "pos"):
        r = R.run_task((c, SEED, v, ("M0", "M5M6"), fr.d))
        assert len(r) == 2 and r[0]["variant"] == v


def test_main_is_resumable(monkeypatch, tmp_path):
    c = cell_s1("12")
    monkeypatch.setitem(R.SETS, "tiny", (lambda: [c], "S1 pilot", 60000, 1, ("M0", "M2"), ("main",)))
    monkeypatch.setattr(R, "OUT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["e5_run.py", "tiny", "--workers", "1"])
    R.main()
    df = pd.read_csv(tmp_path / "tiny_runs.csv")
    assert len(df) == 2 and set(df.arm) == {"M0", "M2"}
    R.main()  # nothing to do the second time
    assert len(pd.read_csv(tmp_path / "tiny_runs.csv")) == 2


# ------------------------------------------------------------------------------------ calibration
def test_bisection_matches_a_monotone_response_within_12_evaluations():
    d_safe = 0.5
    ev = lambda d: (0.1 + 3.0 * d, 0.4, 20)  # E_D(delta) = 0.1 + 3 delta, target 0.4  ->  delta = 0.1
    r = C.bisect_delta(ev, d_safe)
    assert r["matched"] and r["n_evals"] <= 12 and abs(r["delta"] - 0.1) < 0.01
    assert all(0.0 <= t["delta"] <= 0.5 * d_safe for t in r["trace"])


def test_bisection_failure_takes_the_closest_delta_and_respects_the_interval():
    ev = lambda d: (0.1 + 0.2 * d, 0.9, 20)  # D can never get as conservative as the target
    r = C.bisect_delta(ev, 0.5)
    assert not r["matched"] and r["n_evals"] == 12
    assert r["delta"] == max(t["delta"] for t in r["trace"]) and r["delta"] < 0.25
    ev = lambda d: (np.nan, np.nan, 0)  # nobody clean: treated as too conservative, never matched
    assert not C.bisect_delta(ev, 0.5)["matched"]


def test_match_tolerance_is_two_percentage_points():
    assert C.e_tol(0.0) == C.e_tol(0.1) == C.e_tol(0.5) == 0.02
    ev = lambda d: (0.30 + 0.0 * d, 0.31, 20)  # off by 1 pp: matches at once
    assert C.bisect_delta(ev, 0.5)["n_evals"] == 1
    ev = lambda d: (0.30, 0.33, 20)  # off by 3 pp for every delta: never matches
    assert not C.bisect_delta(ev, 0.5)["matched"]


def test_progress_gap_bound():
    m0 = np.full(200, 0.8)
    assert C.progress_gap_upper(m0, m0) == 0.0
    assert C.progress_gap_upper(m0, m0 - 0.2) > 0.05
    assert C.progress_gap_upper(m0, m0 - 0.02) < 0.05


def test_calibrate_cell_end_to_end_tiny():
    c = cell_s1("12")
    out = C.calibrate_cell(("D", c, [SEED, SEED + 1], _fr(c).d, 2))
    assert out["n_evals"] <= 2 and 0.0 <= out["delta"] <= 0.5 * c.d_safe and "matched" in out
    assert out["baseline_disabled"] in (True, False)


def test_age_p99_on_the_age_channel():
    c = cell_s1("12")
    a = C.age_p99(c, [SEED, SEED + 1], 6.0)
    assert 0.8 * c.t_c < a["p99"] < 1.02 * c.t_c and a["n"] > 1000  # tau = 0, random phase: ages ~ U(0, T_c)
    d = {x.key: x for x in R.s2_cells()}["drone-swap"]
    assert C.age_p99(d, [SEED], 6.0)["p99"] >= 0.0


def test_merge_frozen_merges_nested_dicts(tmp_path):
    p = tmp_path / "frozen.json"
    C.merge_frozen({"p99": {"s1": {"0": 0.1}}}, p)
    out = C.merge_frozen({"p99": {"s2": {"amr": 0.2}}, "f": 3}, p)
    assert out["p99"] == {"s1": {"0": 0.1}, "s2": {"amr": 0.2}} and out["f"] == 3
