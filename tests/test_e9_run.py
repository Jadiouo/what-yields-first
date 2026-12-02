"""E9 runner plumbing (no E9 experiment is run): seed ranges, arm definitions, plan, provenance, resume guard, the
result loop, step 0. The only simulations are 1-2 simulated seconds with N <= 5 on try-out seeds (97000...), and one
regression test that re-runs 8 old runs of E6 (seeds 93000, 93001; not E9 seeds, not lattice) and compares them with
results/e6/main_runs.csv. Their outputs are used for nothing else."""
import dataclasses
import json
import multiprocessing
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ros2_ws" / "src" / "mrdc_ros"))
sys.path.insert(0, str(ROOT / "experiments"))
import e5_run as R5  # noqa: E402
import e6_run as R6  # noqa: E402
import e8_run as E8  # noqa: E402
import e9_run as E9  # noqa: E402
from motivation_lib import PLATFORMS  # noqa: E402
from mrdc.controllers.cbf import M5  # noqa: E402
from mrdc.messages import NeighborMsg  # noqa: E402


def msg(age, j, t=5.0, a_rep=0.05):
    return NeighborMsg(j, np.array([2.0 * j, 0.0]), np.zeros(2), t - age, t_rep=t - age, a_ji_rep=a_rep)


# --------------------------------------------------------------------------------------------- seeds
def test_e9_seeds_are_above_and_disjoint_from_every_earlier_range():
    _, lo, hi = E9.E9_SEEDS
    assert (lo, hi) == (100000, 100099)
    prior = E9.prior_ranges()
    assert len(prior) > 20
    assert max(b for _, b in prior) == 99029  # E8's range is the highest used so far
    assert all(b < lo for _, b in prior)
    assert (97000, 97029) in prior and (98000, 98011) in prior and (99000, 99029) in prior
    E9.check_seeds(E9.real_seeds())


@pytest.mark.parametrize("bad", [[99029], [99000, 100000], list(range(100000, 100101)), [100000, 100002],
                                 [100000, 100000, 100001], []])
def test_real_run_refuses_wrong_seeds(bad):
    with pytest.raises(RuntimeError):
        E9.check_seeds(bad)


def test_smoke_seeds_must_be_try_out_seeds():
    E9.check_seeds([97000, 98001], smoke=True)
    for bad in ([100000], [99000], [96999]):
        with pytest.raises(RuntimeError):
            E9.check_seeds(bad, smoke=True)


def test_overlap_check_really_looks_at_ranges(monkeypatch):
    monkeypatch.setattr(E9, "E9_SEEDS", ("E9", 99029, 99128))
    with pytest.raises(RuntimeError, match="overlaps"):
        E9.check_seeds(range(99029, 99129))


# ---------------------------------------------------------------------------------------------- arms
def test_part_f_sizes_are_multiples_of_d_safe_and_equal_on_both_platforms():
    assert E9.FU_ARMS == ("U25", "U50", "U100") and E9.FS_ARMS == ("S70", "S100", "S150", "S250")
    assert E9.FC_ARMS == ("CAP69", "CAP92") and E9.FL_ARMS == ("L70", "L100", "L150", "L250")
    assert E9.F_ARMS == E9.FU_ARMS + E9.FS_ARMS + E9.FL_ARMS + E9.FC_ARMS and len(E9.F_ARMS) == 13
    assert [E9.arm_extra_m(a, p) for a in E9.FL_ARMS for p in E9.PLATS] == [E9.arm_extra_m(a, p) for a in E9.FS_ARMS for p in E9.PLATS]
    assert [E9.arm_extra_m(a, "amr") for a in E9.FU_ARMS] == [0.325, 0.65, 1.3]
    assert [E9.arm_extra_m(a, "drone") for a in E9.FU_ARMS] == [0.075, 0.15, 0.3]
    assert [E9.arm_extra_m(a, "amr") for a in E9.FS_ARMS] == [0.91, 1.3, 1.95, 3.25]
    assert [E9.arm_extra_m(a, "drone") for a in E9.FS_ARMS] == [0.21, 0.3, 0.45, 0.75]
    # the amr caps are exactly E8's two caps; the drone caps are the same multiples of d_safe
    assert [E9.arm_extra_m(a, "amr") for a in E9.FC_ARMS] == [E8.CAP_09, E8.CAP_12]
    assert [E9.arm_extra_m(a, "drone") for a in E9.FC_ARMS] == [0.207692, 0.276923]
    for a in E9.F_ARMS:
        assert E9.arm_extra_m(a, "drone") / PLATFORMS["drone"]["d_safe"] == pytest.approx(
            E9.arm_extra_m(a, "amr") / PLATFORMS["amr"]["d_safe"], rel=1e-4)
    assert E9.arm_extra_m("M0", "amr") is None
    assert set(E9.ARM_SPECS) == set(E9.BASE_ARMS) | set(E9.F_ARMS)


def _build(cid, arm, seed=97000, n=5):
    R5.N = n
    try:
        return E9.build_arm_l0(cid, arm, seed, 12.0)
    finally:
        R5.N = 10


@pytest.mark.parametrize("plat", ["amr", "drone"])
def test_F_U_adds_the_same_distance_to_every_neighbour_whatever_its_age(plat):
    cid, ds = f"{plat}-rendezvous-N5", PLATFORMS[plat]["d_safe"]
    for arm in E9.FU_ARMS:
        _, _, meters, _ = _build(cid, arm)
        mit = meters[0].inner.mitigation
        msgs = [msg(a, j + 1) for j, a in enumerate((0.0, 0.02, 0.2, 1.0, 4.0))]
        prep = mit.prepare(np.zeros(2), msgs, 5.0, ds)
        np.testing.assert_array_equal(prep.d_safe, np.full(5, ds + E9.arm_extra_m(arm, plat)))
        assert prep.one_sided is None
        assert meters[0].inner.fallback == "slack"  # equal-weight relaxation, like M0 / M5


def test_F_S_arm_fattens_only_the_rows_of_seed_mod_n():
    seed, n = 97003, 5
    sim, _, meters, _ = _build("amr-rendezvous-N5", "S100", seed=seed, n=n)
    star = seed % n
    x = E9.arm_extra_m("S100", "amr")
    ms = [msg(0.1, j) for j in range(n)]
    for i, ctrl in enumerate(sim.controllers):
        rad = ctrl.inner.mitigation.prepare(np.zeros(2), [m for m in ms if m.id != i], 5.0, 1.3).d_safe
        others = [m.id for m in ms if m.id != i]
        want = [1.3 + x if (i == star or j == star) else 1.3 for j in others]
        np.testing.assert_array_equal(rad, want)
        assert ctrl.inner.fallback == "slack"


def test_F_L_arm_fattens_only_the_rows_of_seed_mod_n_inside_8_to_8_8_seconds():
    from mrdc.controllers.cbf_e9 import StarLate

    seed, n = 97004, 5
    sim, _, meters, _ = _build("drone-rendezvous-N5", "L150", seed=seed, n=n)
    star, x, ds = seed % n, E9.arm_extra_m("L150", "drone"), 0.3
    assert (E9.FL_T_ON, E9.FL_LEN) == (8.0, 0.8) == (E8.D_START_S, max(E8.D_VALUES_S))
    ms = [msg(0.1, j) for j in range(n)]
    for i, ctrl in enumerate(sim.controllers):
        mit = ctrl.inner.mitigation
        assert isinstance(mit, StarLate) and (mit.t_on, mit.t_len, mit.star, mit.me, mit.delta) == (8.0, 0.8, star, i, x)
        others = [m for m in ms if m.id != i]
        for t, inside in ((7.99, False), (8.0, True), (8.79, True), (8.8, False)):
            rad = mit.prepare(np.zeros(2), others, t, ds).d_safe
            want = [ds + x if inside and (i == star or m.id == star) else ds for m in others]
            np.testing.assert_array_equal(rad, want)
        assert ctrl.inner.fallback == "slack"


def test_F_C_arm_is_M5_with_the_cap_and_slack_fallback():
    for plat in E9.PLATS:
        _, _, meters, _ = _build(f"{plat}-rendezvous-N5", "CAP92")
        mit = meters[1].inner.mitigation
        assert isinstance(mit, M5) and mit.margin_cap == E9.arm_extra_m("CAP92", plat)
        ds = PLATFORMS[plat]["d_safe"]
        assert mit.prepare(np.zeros(2), [msg(5.0, 1)], 5.0, ds).d_safe[0] == pytest.approx(ds + mit.margin_cap)
        assert meters[1].inner.fallback == "slack"


E6_CSV = ROOT / "results" / "e6" / "main_runs.csv"


@pytest.mark.skipif(not E6_CSV.exists(), reason="results/e6/main_runs.csv not present")
def test_M0_and_M5_rows_equal_the_existing_E6_rows():
    """Regression against the OLD data: E9's runner (N = 10 rendezvous, M0 and M5) must reproduce E6's rows for E6 seeds
    93000 and 93001 (not E9 seeds). 8 runs, a few seconds each."""
    old = pd.read_csv(E6_CSV, dtype={"cell": str}, float_precision="round_trip")
    for plat in E9.PLATS:
        for arm in ("M0", "M5"):
            for seed in (93000, 93001):
                row = E9.l0_task((f"{plat}-rendezvous-N10", arm, seed))
                ref = old[(old.cell == f"{plat}-rendezvous") & (old.arm == arm) & (old.seed == seed)]
                assert len(ref) == 1, (plat, arm, seed)
                ref = ref.iloc[0]
                for col in ("min_dist", "P", "pen_max"):
                    assert row[col] == pytest.approx(ref[col], rel=1e-12, abs=1e-12), (plat, arm, seed, col)
                for col in ("n_infeasible", "n_solves", "n_modified", "collided", "reach"):
                    assert row[col] == ref[col], (plat, arm, seed, col)


def test_fixed_and_star_arms_change_the_trajectory_relative_to_M0():
    # sanity that the new arms are not silently M0: with extra distance the filter acts differently within 2 s
    base = _build("amr-rendezvous-N5", "M0")[0].run(duration=2.0).states
    for arm in ("U50", "S250"):
        assert _build("amr-rendezvous-N5", arm)[0].run(duration=2.0).states.tobytes() != base.tobytes(), arm
    # F-L before its window (t < 8 s) is M0, bit for bit
    assert _build("amr-rendezvous-N5", "L250")[0].run(duration=2.0).states.tobytes() == base.tobytes()


# ----------------------------------------------------------------------------------------------- plan
def test_plan_size_and_shape():
    seeds = E9.real_seeds()
    p = E9.plan(seeds)
    assert len(p) == 5800 and len(set(p)) == 5800
    cells = pd.Series([t[0] for t in p]).value_counts()
    for cid in E9.CELLS9:
        want = (4 + 13 if cid in E9.PART_F_CELLS else 4) * 100
        assert cells[cid] == want, cid
    assert len(E9.CELLS9) == 8 and len(E9.PART_N_CELLS) == 6 and len(E9.PART_G_CELLS) == 2
    assert E9.PART_F_CELLS == ("amr-rendezvous-N10", "drone-rendezvous-N10")
    per_seed = E9.runs_per_seed()
    assert per_seed == 58
    first = p[:per_seed]
    assert {t[2] for t in first} == {seeds[0]} and len({(t[0], t[1]) for t in first}) == per_seed
    for cid in E9.CELLS9:
        per_arm = {a: sorted(t[2] for t in p if t[0] == cid and t[1] == a) for a in E9.arms_of_cell(cid)}
        assert all(v == seeds for v in per_arm.values())


def test_plan_without_part_g():
    p = E9.plan(E9.real_seeds(), include_g=False)
    assert len(p) == 5000 and not any(t[0] in E9.PART_G_CELLS for t in p) and E9.runs_per_seed(False) == 50


def test_part_labels():
    assert E9.part_of("amr-rendezvous-N10", "S70") == "F" and E9.part_of("amr-rendezvous-N10", "M5") == "N"
    assert E9.part_of("drone-lattice-N10", "M5C") == "G" and E9.part_of("amr-rendezvous-N20", "M0") == "N"
    assert E9.part_of("amr-rendezvous-N10", "L250") == "F"


E8_CSV = ROOT / "results" / "e8" / "l0_runs.csv"


@pytest.mark.skipif(not E8_CSV.exists(), reason="results/e8/l0_runs.csv not present")
def test_the_time_anchors_are_the_E8_measurements():
    d = pd.read_csv(E8_CSV)
    amr = d[(d.part == "D") & (d.arm == "M0")].wall_s.mean()
    drone = d[(d.cell == "drone-rendezvous") & (d.arm == "M0")].wall_s.mean()
    assert E9.EST_S["amr"][10] == pytest.approx(amr, rel=0.15) and E9.EST_S["drone"][10] == pytest.approx(drone, rel=0.15)
    # monotone in N for both platforms, and the loaded anchor is the E6/E8 ratio of the same cells
    for p in E9.PLATS:
        assert E9.EST_S[p][5] < E9.EST_S[p][10] < E9.EST_S[p][20]
    assert 3.0 < E9.EST_LOADED < 4.2


def test_time_factors_follow_the_e5_wall_times():
    """M0-rule arms (M0, U, S, L) at 1.0 x the anchor, M5-type arms (M5, M5A, M5C, caps) at 1.1 x (E5 S2 rendezvous)."""
    c = "amr-rendezvous-N10"
    for arm in ("M0", "U100", "S250", "L250"):
        assert E9.est_seconds((c, arm, 0)) == E9.EST_S["amr"][10]
    for arm in ("M5", "M5A", "M5C", "CAP69"):
        assert E9.est_seconds((c, arm, 0)) == pytest.approx(E9.EST_S["amr"][10] * 1.1)
    tot = sum(E9.est_seconds(t) for t in E9.plan(E9.real_seeds()))
    assert tot / 3600 == pytest.approx(6.51, abs=0.01)  # docs/e9-plan.md section 8: 3.26 h idle, 11.7 h loaded (2 workers)
    assert tot / 2 / 3600 == pytest.approx(3.26, abs=0.01) and tot / 2 / 3600 * E9.EST_LOADED == pytest.approx(11.72, abs=0.01)


def test_list_prints_both_time_anchors_and_runs_nothing(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(E9, "FROZEN", tmp_path / "no-frozen.json")  # a real frozen file would change the run count
    existed = (ROOT / "results" / "e9").exists()
    E9.main(["sim", "--list"])
    out = capsys.readouterr().out
    assert "5800 runs" in out and "E8 anchor" in out and "E6 anchor" in out and "stop line 12 h" in out
    assert (ROOT / "results" / "e9").exists() == existed


# ------------------------------------------------------------------------------------ one tiny run
@pytest.fixture
def short(monkeypatch):
    """Cut every scenario to 1.5 simulated seconds (unit-test smoke only)."""
    real = R5.make_scenario
    monkeypatch.setattr(R5, "make_scenario", lambda *a, **k: dataclasses.replace(real(*a, **k), duration=1.5))


def test_end_state_metrics_on_a_made_up_final_state():
    states = np.zeros((3, 4, 2))
    states[-1] = [[0, 0], [1.0, 0], [0, 1.1], [10, 10]]  # d_safe 1: pairs within 1.2: (0,1) 1.0, (0,2) 1.1, (1,2) 1.49 no
    m = E9.end_state_metrics(states, 1.0)
    assert m["pairs_close_end"] == 2 and m["crowded_end"] is True  # 2 >= 4 / 2
    assert m["max_dist_end_over_dsafe"] == pytest.approx(np.hypot(10, 10))
    states[-1] = [[0, 0], [5.0, 0], [0, 6.0], [10, 10]]
    m = E9.end_state_metrics(states, 1.0)
    assert m["pairs_close_end"] == 0 and m["crowded_end"] is False
    states = np.zeros((2, 5, 2))
    states[-1] = [[0, 0], [1.0, 0], [0.5, 0.8], [30, 0], [40, 0]]  # 3 pairs of a triangle, N / 2 = 2.5
    assert E9.end_state_metrics(states, 1.0)["crowded_end"] is True


@pytest.mark.parametrize("cid,arm", [("amr-rendezvous-N5", "M0"), ("drone-rendezvous-N5", "M5"),
                                     ("amr-rendezvous-N5", "U50"), ("drone-rendezvous-N5", "CAP69"),
                                     ("amr-rendezvous-N5", "S150"), ("drone-rendezvous-N5", "L250"), ("amr-lattice-N10", "M5C")])
def test_one_short_run_returns_a_complete_row_and_restores_globals(short, monkeypatch, cid, arm):
    if cid.endswith("N10"):  # keep the smoke at N <= 5 by using the lattice with 5 robots
        monkeypatch.setitem(E9.CELLS9, cid, dict(E9.CELLS9[cid], n=5))
    before = (R5.N, R6.build_arm, R5.make_scenario, R5.run_fixed)
    row = E9.l0_task((cid, arm, 97000))
    assert (R5.N, R6.build_arm, R5.make_scenario, R5.run_fixed) == before and R5.N == 10
    c = E9.CELLS9[cid]
    assert row["cell"] == cid and row["arm"] == arm and row["n"] == c["n"] == 5
    assert row["platform"] == c["platform"] and row["scenario"] == c["scenario"]
    ds = {"amr": 1.3, "drone": 0.3}[c["platform"]]  # literal d_safe of the platform, not the code's own constant
    assert row["d_safe"] == ds and row["min_dist_over_dsafe"] == pytest.approx(row["min_dist"] / ds)
    assert row["below_083"] == bool(row["min_dist"] < 0.83 * ds)
    assert row["body_contact"] == row["collided"] == bool(row["min_dist"] < 2 * c["cell"].r_body - 1e-9)
    assert np.isfinite(row["P"]) and np.isnan(row["P_ref"])
    assert 0 <= row["pairs_close_end"] <= 10 and row["crowded_end"] == (row["pairs_close_end"] >= 2.5)
    assert row["max_dist_end_over_dsafe"] > 0
    kind = E9.ARM_SPECS[arm]["kind"]
    assert np.isfinite(row["extra_m"]) == (kind != "base") and np.isfinite(row["arm_mult"]) == (kind != "base")
    assert row["part"] == E9.part_of(cid, arm)
    assert row["fallback"] == ("stop" if arm == "M5C" else "slack")
    assert np.isfinite(row["kappa"]) == (c["scenario"] == "lattice")
    assert row["star"] == 97000 % 5 and 0 <= row["star_nbrs_end"] <= 4
    assert np.isnan(row["pairs_close_t_on"]) and np.isnan(row["star_nbrs_t_on"])  # 1.5 s run: t = 8 s never reached


def test_star_metrics_on_a_made_up_trajectory():
    states = np.zeros((300, 4, 2))  # dt 0.05: sample 160 is t = 8.0 s
    states[160] = [[0, 0], [1.0, 0], [0, 1.1], [10, 10]]
    states[-1] = [[0, 0], [2.0, 0], [0, 5.0], [10, 10]]
    m = E9.star_metrics(states, 0.05, 1.0, star=0, x_s=1.0)  # end radius 1.2 (1 + 1) = 2.4
    assert m["pairs_close_t_on"] == 2 and m["crowded_t_on"] is True and m["star_nbrs_t_on"] == 2
    assert m["star_nbrs_end"] == 1 and m["star"] == 0
    m = E9.star_metrics(states, 0.05, 1.0, star=3, x_s=0.0)
    assert m["star_nbrs_t_on"] == 0 and m["star_nbrs_end"] == 0

# -------------------------------------------------------------------------- provenance / resume guards
def _repo(tmp_path):
    def git(*a):
        subprocess.run(["git", *a], cwd=tmp_path, check=True, capture_output=True,
                       env={"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
                            "GIT_COMMITTER_EMAIL": "t@t", "PATH": "/usr/bin:/bin"})
    for d in ("src", "experiments", "docs", "tests"):
        (tmp_path / d).mkdir()
    for f in ("src/a.py", "experiments/b.py", "docs/e9-plan.md", "docs/e9-frozen.json", "tests/test_e9_x.py", "pyproject.toml",
              "docs/notes.md"):
        (tmp_path / f).write_text("x\n")
    git("init", "-q")
    git("add", ".")
    git("commit", "-q", "-m", "c")
    return git


def test_provenance_dirty_semantics_in_a_scratch_repo(tmp_path, monkeypatch):
    git = _repo(tmp_path)
    monkeypatch.setattr(E9, "ROOT", tmp_path)
    monkeypatch.setattr(E9, "code_sha", lambda: "x" * 64)
    monkeypatch.setattr(E9, "analysis_sha", lambda: "y" * 64)
    assert E9.provenance()["code_dirty"] is False
    (tmp_path / "docs" / "notes.md").write_text("changed\n")  # unrelated tracked file: not code
    assert E9.provenance()["code_dirty"] is False
    for f in ("src/a.py", "experiments/b.py", "docs/e9-plan.md", "docs/e9-frozen.json", "tests/test_e9_x.py", "pyproject.toml"):
        git("checkout", "-q", "--", ".")
        assert E9.provenance()["code_dirty"] is False, f
        (tmp_path / f).write_text("changed\n")
        assert E9.provenance()["code_dirty"] is True, f
    git("checkout", "-q", "--", ".")
    (tmp_path / "src" / "new.py").write_text("untracked\n")  # a new file counts as well
    assert E9.provenance()["code_dirty"] is True


def test_provenance_columns_and_hash_semantics(tmp_path, monkeypatch):
    p = E9.provenance()
    assert set(p) == {"git", "git_head", "code_dirty", "code_sha", "plan_sha", "frozen_sha", "analysis_sha", "python", "numpy",
                      "scipy", "quadprog", "qpsolvers", "solver"}
    assert p["numpy"] == np.__version__ and p["solver"] == "quadprog"
    assert "unknown" not in (p["quadprog"], p["qpsolvers"], p["scipy"])
    assert all(len(p[k]) == 64 for k in ("code_sha", "plan_sha", "analysis_sha"))
    # the hashes react to the files they are about
    monkeypatch.setattr(E9, "ROOT", tmp_path)
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "e9-plan.md").write_text("one")
    a = E9.plan_sha()
    (tmp_path / "docs" / "e9-plan.md").write_text("two")
    assert E9.plan_sha() != a
    monkeypatch.setattr(E9, "FROZEN", tmp_path / "e9-frozen.json")
    assert E9.frozen_sha() == "no-frozen-file"
    (tmp_path / "e9-frozen.json").write_text("{}")
    assert E9.frozen_sha() != "no-frozen-file"


def test_analysis_sha_is_the_same_in_runner_and_analysis():
    import e9_analyze as A

    assert A.analysis_sha() == E9.analysis_sha()


def test_code_sha_covers_the_files_that_decide_the_numbers():
    assert all((ROOT / "experiments" / f"{m}.py").exists() for m in E9.CODE_FILES)
    assert {"e5_run", "e6_run", "e9_run", "e8_run"} <= set(E9.CODE_FILES)
    files = {f.name for f in (ROOT / "src" / "mrdc").rglob("*.py")}
    assert "cbf_e9.py" in files and "scenarios.py" in files  # the new controller is in src/mrdc, hence in code_sha


def test_read_rows_refuses_a_cut_off_line(tmp_path):
    f = tmp_path / "l0_runs.csv"
    f.write_text("cell,arm,seed,x\na,M0,100000,1\n")
    assert len(E9.read_rows(f)) == 1
    f.write_text("cell,arm,seed,x\na,M0,100000,1\na,M5,1000")
    with pytest.raises(RuntimeError, match="cut off"):
        E9.read_rows(f)
    f.write_text("cell,arm,seed,x\na,M0,100000,1\na,M5,100000,2")  # right field count but no final newline
    with pytest.raises(RuntimeError):
        E9.read_rows(f)


def test_done_set_skips_finished_runs(tmp_path):
    f = tmp_path / "l0_runs.csv"
    f.write_text("cell,arm,seed,x\namr-rendezvous-N5,M0,100000,1\n")
    assert E9.done_set(f) == {("amr-rendezvous-N5", "M0", 100000)}
    assert E9.done_set(tmp_path / "nothing.csv") == set()


def test_memory_guard_reads_proc_meminfo():
    assert E9.mem_available_gib() > 0 and E9.MIN_AVAILABLE_GIB == 8.0


# ------------------------------------------------------------------------------ the sim command end to end
def fake_task(task):
    """Stands in for l0_task in the sim-command tests (module level so a forked Pool can pickle it by name)."""
    cid, arm, seed = task
    return dict(cell=cid, arm=arm, seed=seed, wall_s=0.01, below_083=False, min_dist_over_dsafe=1.0,
                kappa=E9.ACTIVE_KAPPA if "lattice" in cid else float("nan"))


PROV = dict(git="g", git_head="h", code_dirty=False, code_sha="c", plan_sha="p", frozen_sha="f", analysis_sha="a",
            python="3", numpy="n", scipy="s", quadprog="q", qpsolvers="qp", solver="quadprog")


def _frozen(path, kappa):
    pilot = {"0.8": {p: dict(crowded_end=0.9, below_083=0.2) for p in E9.PLATS}} if kappa == 0.8 else \
        {str(k): {p: dict(crowded_end=0.1, below_083=0.9) for p in E9.PLATS} for k in E9.PILOT_KAPPAS}
    path.write_text(json.dumps(dict(kappa=kappa, pilot=pilot)))


@pytest.fixture
def sim_env(monkeypatch, tmp_path):
    monkeypatch.setattr(E9, "tag_problem", lambda: None)  # tested on its own in a scratch repository
    monkeypatch.setattr(E9, "l0_task", fake_task)
    monkeypatch.setattr(E9, "provenance", lambda: dict(PROV))
    monkeypatch.setattr(E9, "FROZEN", tmp_path / "e9-frozen.json")
    monkeypatch.setattr(E9, "ACTIVE_KAPPA", None)
    return tmp_path


def test_sim_writes_rows_resumes_and_records_the_pilot_kappa(sim_env, capsys):
    _frozen(E9.FROZEN, 0.8)
    out = sim_env / "out"
    args = ["sim", "--out", str(out), "--cells", "amr-lattice-N10,amr-rendezvous-N5", "--arms", "M0,M5", "--skip-mem-check",
            "--limit", "30"]
    E9.main(args)
    d = pd.read_csv(out / "l0_runs.csv")
    assert len(d) == 30 and set(d.git) == {"g"} and set(d.kappa.dropna()) == {0.8}
    assert "projected_total" in capsys.readouterr().out
    n1 = len(E9.done_set(out / "l0_runs.csv"))
    E9.main(args[:-2])  # no --limit: finishes the rest, never repeats a finished run
    d = pd.read_csv(out / "l0_runs.csv")
    assert len(d) == 400 and not d.duplicated(["cell", "arm", "seed"]).any() and n1 == 30
    E9.main(args[:-2])  # nothing left
    assert len(pd.read_csv(out / "l0_runs.csv")) == 400


def test_sim_without_part_g_runs_no_lattice_cell(sim_env):
    _frozen(E9.FROZEN, None)
    out = sim_env / "out"
    E9.main(["sim", "--out", str(out), "--arms", "M0", "--skip-mem-check", "--cells", "amr-lattice-N10,drone-lattice-N10,amr-rendezvous-N5"])
    d = pd.read_csv(out / "l0_runs.csv")
    assert set(d.cell) == {"amr-rendezvous-N5"} and len(d) == 100
    assert E9.ACTIVE_KAPPA is None


def test_sim_refuses_a_cut_off_csv_and_a_dirty_tree(sim_env, monkeypatch):
    _frozen(E9.FROZEN, 0.8)
    out = sim_env / "out"
    out.mkdir()
    (out / "l0_runs.csv").write_text("cell,arm,seed,x\na,M0,100000,1\na,M5,1000")
    with pytest.raises(RuntimeError, match="cut off"):
        E9.main(["sim", "--out", str(out), "--skip-mem-check"])
    (out / "l0_runs.csv").unlink()
    monkeypatch.setattr(E9, "provenance", lambda: dict(PROV, code_dirty=True))
    with pytest.raises(SystemExit, match="commit first"):
        E9.main(["sim", "--out", str(out), "--skip-mem-check"])
    monkeypatch.setattr(E9, "provenance", lambda: dict(PROV))
    monkeypatch.setattr(E9, "tag_problem", lambda: "git tag e9-frozen not found (fake)")
    with pytest.raises(SystemExit, match="e9-frozen"):
        E9.main(["sim", "--out", str(out), "--skip-mem-check"])
    assert not (out / "l0_runs.csv").exists()


def test_sim_refuses_without_the_frozen_file_and_with_low_memory(sim_env, monkeypatch):
    with pytest.raises(SystemExit):
        E9.main(["sim", "--out", str(sim_env / "out")])
    assert not (sim_env / "out").exists()
    _frozen(E9.FROZEN, 0.8)
    monkeypatch.setattr(E9, "mem_available_gib", lambda: 3.0)
    with pytest.raises(SystemExit, match="MemAvailable"):
        E9.main(["sim", "--out", str(sim_env / "out")])
    assert not (sim_env / "out").exists()


def test_sim_stops_itself_when_the_projected_time_is_over_the_line(sim_env, monkeypatch):
    _frozen(E9.FROZEN, 0.8)
    monkeypatch.setattr(E9, "CHECK_AFTER_SEEDS", 0)
    out = sim_env / "out"
    with pytest.raises(SystemExit, match="projected wall time"):
        E9.main(["sim", "--out", str(out), "--cells", "amr-rendezvous-N5", "--arms", "M0", "--skip-mem-check", "--max-hours", "1e-9"])
    assert len(pd.read_csv(out / "l0_runs.csv")) >= 1  # rows written so far are kept


def test_list_uses_the_frozen_file_when_present(sim_env, capsys):
    _frozen(E9.FROZEN, None)
    E9.main(["sim", "--list"])
    assert "5000 runs" in capsys.readouterr().out
    _frozen(E9.FROZEN, 0.8)
    E9.main(["sim", "--list"])
    assert "5800 runs" in capsys.readouterr().out and E9.ACTIVE_KAPPA == 0.8


# ---------------------------------------------------------------------------------- worker time-out
class _Stuck:
    def next(self, timeout=None):
        raise multiprocessing.TimeoutError()


class _Two:
    def __init__(self):
        self.i = 0

    def next(self, timeout=None):
        self.i += 1
        if self.i > 2:
            raise StopIteration
        return self.i


def test_drain_yields_results_and_stops_instead_of_waiting_for_ever():
    assert list(E9.drain(_Two(), timeout=1)) == [1, 2]
    with pytest.raises(RuntimeError, match="worker was probably killed"):
        list(E9.drain(_Stuck(), timeout=1))


def _die(task):
    import os
    import signal

    os.kill(os.getpid(), signal.SIGKILL)


def test_a_really_killed_worker_does_not_hang_the_pool():
    with multiprocessing.get_context("fork").Pool(1) as pool:
        with pytest.raises(RuntimeError, match="worker was probably killed"):
            list(E9.drain(pool.imap_unordered(_die, [1]), timeout=3))


# ------------------------------------------------------------------------------ step 0 (lattice pilot)
def pil(c, b):
    return {p: dict(crowded_end=c, below_083=b) for p in E9.PLATS}


def test_select_kappa_takes_the_first_in_the_fixed_order_that_passes_both_platforms():
    assert E9.PILOT_KAPPAS == (0.8, 0.9, 1.0) and E9.PILOT_CROWDED_MIN == 0.8 and E9.PILOT_BELOW_MAX == 0.35
    assert E9.PILOT_SEEDS == list(range(97000, 97030))
    assert E9.select_kappa({0.8: pil(0.9, 0.2)}) == 0.8
    assert E9.select_kappa({0.8: pil(0.9, 0.2), 0.9: pil(1.0, 0.0)}) == 0.8  # earlier one wins even if a later is better
    assert E9.select_kappa({0.8: pil(0.79, 0.2), 0.9: pil(0.9, 0.2)}) == 0.9  # crowded_end just below 0.8
    assert E9.select_kappa({0.8: pil(0.9, 0.36), 0.9: pil(0.8, 0.35), 1.0: pil(1, 0)}) == 0.9  # boundaries are inclusive
    assert E9.select_kappa({0.8: pil(0.9, 0.36), 0.9: pil(0.5, 0.0), 1.0: pil(0.8, 0.35)}) == 1.0
    assert E9.select_kappa({k: pil(0.1, 0.9) for k in E9.PILOT_KAPPAS}) is None


def test_select_kappa_needs_both_platforms_to_pass():
    mixed = {"amr": dict(crowded_end=1.0, below_083=0.0), "drone": dict(crowded_end=0.7, below_083=0.0)}
    assert E9.select_kappa({0.8: mixed}) is None
    mixed = {"amr": dict(crowded_end=1.0, below_083=0.0), "drone": dict(crowded_end=1.0, below_083=0.6)}
    assert E9.select_kappa({0.8: mixed, 0.9: pil(0.8, 0.35)}) == 0.9


def test_load_frozen_checks_the_rule_and_refuses_a_missing_file(tmp_path):
    with pytest.raises(SystemExit):
        E9.load_frozen(tmp_path / "nope.json")
    f = tmp_path / "e9-frozen.json"
    f.write_text(json.dumps(dict(kappa=0.9, pilot={"0.8": pil(0.1, 0.9), "0.9": pil(0.9, 0.1)})))
    assert E9.load_frozen(f)["kappa"] == 0.9
    f.write_text(json.dumps(dict(kappa=0.8, pilot={"0.8": pil(0.1, 0.9), "0.9": pil(0.9, 0.1)})))  # hand-edited kappa
    with pytest.raises(RuntimeError):
        E9.load_frozen(f)
    f.write_text(json.dumps(dict(kappa=None, pilot={str(k): pil(0.1, 0.9) for k in E9.PILOT_KAPPAS})))
    assert E9.load_frozen(f)["kappa"] is None


def test_pilot_refuses_when_the_frozen_file_exists(monkeypatch, tmp_path):
    f = tmp_path / "e9-frozen.json"
    f.write_text("{}")
    monkeypatch.setattr(E9, "FROZEN", f)
    with pytest.raises(SystemExit, match="already exists"):
        E9.main(["pilot"])


def pilot_task(task):
    """Fake M0 lattice run whose crowdedness depends on the active kappa: only kappa >= 0.9 passes."""
    cid, arm, seed = task
    assert arm == "M0" and "lattice" in cid and 97000 <= seed <= 97029, task  # only M0, lattice, trial seeds
    ok = E9.ACTIVE_KAPPA >= 0.9
    return dict(cell=cid, arm=arm, seed=seed, platform=cid.split("-")[0], crowded_end=ok, below_083=False, P=0.9, wall_s=0.0,
                min_dist_over_dsafe=1.0)


def nopass_task(task):
    return dict(platform=task[0].split("-")[0], crowded_end=False, below_083=True, P=0.0)


def test_pilot_runs_only_M0_on_lattice_trial_seeds_stops_at_the_first_pass_and_writes_the_frozen_file(monkeypatch, tmp_path, capsys):
    f = tmp_path / "e9-frozen.json"
    monkeypatch.setattr(E9, "FROZEN", f)
    monkeypatch.setattr(E9, "l0_task", pilot_task)  # asserts inside that every task is M0 / lattice / a trial seed
    monkeypatch.setattr(E9, "provenance", lambda: dict(PROV))
    monkeypatch.setattr(E9, "tag_problem", lambda: None)
    monkeypatch.setattr(E9, "ACTIVE_KAPPA", None)
    E9.main(["pilot", "--skip-mem-check"])
    d = json.loads(f.read_text())
    assert d["kappa"] == 0.9 and set(d["pilot"]) == {"0.8", "0.9"}  # 1.0 was never run
    assert d["pilot"]["0.9"]["amr"] == dict(n=30, crowded_end=1.0, below_083=0.0)
    assert d["pilot"]["0.8"]["drone"] == dict(n=30, crowded_end=0.0, below_083=0.0)
    out = capsys.readouterr().out
    assert "crowded_end" in out and "M5" not in out and "kappa = 0.9" in out
    assert E9.load_frozen(f)["kappa"] == 0.9


def test_pilot_with_no_passing_kappa_freezes_none(monkeypatch, tmp_path):
    f = tmp_path / "e9-frozen.json"
    monkeypatch.setattr(E9, "FROZEN", f)
    monkeypatch.setattr(E9, "l0_task", nopass_task)
    monkeypatch.setattr(E9, "provenance", lambda: dict(PROV))
    monkeypatch.setattr(E9, "tag_problem", lambda: None)
    E9.main(["pilot", "--skip-mem-check"])
    d = json.loads(f.read_text())
    assert d["kappa"] is None and set(d["pilot"]) == {"0.8", "0.9", "1.0"} and d["note"] == "Part G is not run"


def test_pilot_cannot_use_e9_seeds():
    E9.check_seeds(E9.PILOT_SEEDS, smoke=True)  # all inside the try-out range 97000-97029


def test_l0_task_uses_active_kappa_for_lattice_only_and_restores_make_scenario(short, monkeypatch):
    monkeypatch.setitem(E9.CELLS9, "amr-lattice-N10", dict(E9.CELLS9["amr-lattice-N10"], n=5))
    seen = []
    real = R5.make_scenario
    monkeypatch.setattr(R5, "make_scenario", lambda *a, **k: (seen.append(k.get("lattice_kappa")), real(*a, **k))[1])
    before = R5.make_scenario
    monkeypatch.setattr(E9, "ACTIVE_KAPPA", 0.9)
    row = E9.l0_task(("amr-lattice-N10", "M0", 97000))
    assert R5.make_scenario is before and row["kappa"] == 0.9 and set(seen) == {0.9}
    row = E9.l0_task(("amr-rendezvous-N5", "M0", 97000))
    assert np.isnan(row["kappa"]) and seen[-1] is None


def test_pilot_refuses_without_the_tag(monkeypatch, tmp_path):
    monkeypatch.setattr(E9, "FROZEN", tmp_path / "e9-frozen.json")
    monkeypatch.setattr(E9, "provenance", lambda: dict(PROV))
    monkeypatch.setattr(E9, "tag_problem", lambda: "git tag e9-frozen not found (fake)")
    monkeypatch.setattr(E9, "l0_task", pilot_task)
    with pytest.raises(SystemExit, match="e9-frozen"):
        E9.main(["pilot", "--skip-mem-check"])
    assert not (tmp_path / "e9-frozen.json").exists()


def test_tag_problem_in_a_scratch_repo(tmp_path, monkeypatch):
    git = _repo(tmp_path)
    monkeypatch.setattr(E9, "ROOT", tmp_path)
    assert "not found" in E9.tag_problem()
    git("tag", "e9-frozen")
    assert E9.tag_problem() is None
    (tmp_path / "docs" / "e9-frozen.json").write_text('{"kappa": 0.8}\n')  # step 0 output, committed after the tag: allowed
    git("commit", "-q", "-am", "frozen")
    assert E9.tag_problem() is None
    (tmp_path / "docs" / "e9-plan.md").write_text("edited after the freeze\n")
    git("commit", "-q", "-am", "plan edit")
    assert "docs/e9-plan.md" in E9.tag_problem()
    assert "tests/test_cbf_e9.py" in E9.DIRTY_PATHS and "docs/e9-frozen.json" not in E9.TAG_PATHS


def test_manifest_command_writes_sha_rows_and_never_overwrites(tmp_path, monkeypatch):
    import hashlib

    import e9_analyze as A

    monkeypatch.setattr(E9, "MANIFEST", tmp_path / "e9-manifest.json")
    out = tmp_path / "out"
    with pytest.raises(SystemExit, match="not found"):
        E9.main(["manifest", "--out", str(out)])
    out.mkdir()
    (out / "l0_runs.csv").write_text("cell,arm,seed\na,M0,100000\nb,M5,100001\n")
    E9.main(["manifest", "--out", str(out)])
    m = json.loads((tmp_path / "e9-manifest.json").read_text())
    assert m["rows"] == 2 and m["sha256"] == hashlib.sha256((out / "l0_runs.csv").read_bytes()).hexdigest() and m["git_head"]
    assert m["sha256"] == A.A8.sha256(out / "l0_runs.csv")  # the same hash the analysis compares
    with pytest.raises(SystemExit, match="already exists"):
        E9.main(["manifest", "--out", str(out)])
