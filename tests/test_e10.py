"""E10 plumbing (no E10 experiment is run): seed ranges, arm definitions, the recorder (a pure observer), the variants,
the analysis definitions and the verdict logic. The only simulations are a few real runs on the TRY-OUT seeds
97000-97003 (amr-rendezvous, 20 simulated seconds each); their outputs are used for nothing but these checks. No seed of
the E10 range 101000-101099 is run anywhere in this file."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ros2_ws" / "src" / "mrdc_ros"))
sys.path.insert(0, str(ROOT / "experiments"))
import e10_analyze as A  # noqa: E402
import e10_figure as F  # noqa: E402
import e10_run as R  # noqa: E402
from mrdc.controllers.cbf import M5  # noqa: E402
from mrdc.messages import NeighborMsg  # noqa: E402

CELL = "amr-rendezvous"
SMOKE_SEEDS = (97000, 97001, 97002, 97003)


# --------------------------------------------------------------------------------------------- seeds
def test_e10_seeds_are_above_and_disjoint_from_every_earlier_range():
    _, lo, hi = R.E10_SEEDS
    assert (lo, hi) == (101000, 101099)
    assert R.overlaps_e10() == []
    prior = R.e10_ranges()
    assert ("E9", 100000, 100099) in prior and ("try-out 97000", 97000, 97029) in prior
    assert max(b for _, _, b in prior) == 100099 < lo
    R.check_seeds(R.real_seeds())


@pytest.mark.parametrize("bad", [[100099], [100000, 101000], list(range(101000, 101101)), [101000, 101002], [101000, 101000], []])
def test_real_run_refuses_wrong_seeds(bad):
    with pytest.raises(RuntimeError):
        R.check_seeds(bad)


def test_smoke_seeds_must_be_try_out_seeds():
    R.check_seeds([97000, 98001], smoke=True)
    for bad in ([101000], [100000], [96999], [99000]):
        with pytest.raises(RuntimeError):
            R.check_seeds(bad, smoke=True)


def test_overlap_check_really_looks_at_ranges(monkeypatch):
    monkeypatch.setattr(R, "E10_SEEDS", ("E10", 100050, 100149))
    with pytest.raises(RuntimeError, match="overlaps"):
        R.check_seeds([100050], smoke=True)


def test_plan_counts_and_pairing():
    t = R.plan(R.real_seeds())
    assert len(t) == 100 * (15 + 4) == 1900
    assert len(set(t)) == len(t)
    first = R.plan([101000])
    assert {a for c, a, _ in first if c == CELL} == set(R.AMR_ARMS)
    assert {a for c, a, _ in first if c == "drone-rendezvous"} == set(R.DRONE_ARMS)
    assert set(A.PREDICT) == set(R.AMR_ARMS) - {"M0", "M5"} and len(A.PREDICT) == 13


# ------------------------------------------------------------------------------------------ variants
def _msgs(t=5.0):
    # one fresh message that reports, one 0.6 s old message that reports 0.05 s
    return [NeighborMsg(1, np.array([2.0, 0.0]), np.zeros(2), t - 0.02, t_rep=t - 0.02, a_ji_rep=0.03),
            NeighborMsg(2, np.array([0.0, 2.0]), np.zeros(2), t - 0.6, t_rep=t - 0.6, a_ji_rep=0.05)]


def test_margin_variants_follow_their_definitions():
    cell = R.CELLS[CELL]
    v, am, ac = cell.v_max, cell.a_max, cell.a_cap
    ds = cell.d_safe
    t = 5.0
    me = np.zeros(2)
    rad = lambda m: m.prepare(me, _msgs(t), t, ds).d_safe  # noqa: E731
    m5 = rad(M5(v, am, ac))
    assert m5[0] == pytest.approx(ds + v * (0.02 + 0.03))  # fresh: A + reported
    assert m5[1] == pytest.approx(ds + v * (0.6 + 0.05 + 0.6))  # stale: A + (reported + A again), rule 2
    assert rad(R.OneAge(v, am, ac)) == pytest.approx([ds + v * 0.02, ds + v * 0.6])
    assert rad(R.SymAge(v, am, ac)) == pytest.approx([ds + 2 * v * 0.02, ds + 2 * v * 0.6])
    assert rad(R.NoRepeat(v, am, ac)) == pytest.approx([ds + v * (0.02 + 0.03), ds + v * (0.6 + 0.05)])
    capped = rad(M5(v, am, ac, margin_cap=0.9))
    assert capped[1] == pytest.approx(ds + 0.9) and capped[0] == pytest.approx(m5[0])


def test_make_filter_builds_each_arm():
    for arm in R.AMR_ARMS:
        sim, sc, meters, s2 = R.build_arm_l0(CELL, arm, 97000, 3.0)
        f = meters[0].inner
        if arm == "rho1":
            assert f.rho == 1.0
        elif arm == "norm":
            assert isinstance(f, R.NormSlack)
        elif arm == "weighted":
            assert f.fallback_e6 == "weighted" and f.infl_weight == 0.01
        elif arm == "M5A":
            assert f.fallback_e6 == "layered"
        elif arm in R.CAPS_M:
            assert f.mitigation.margin_cap == R.CAPS_M[arm]
        elif arm == "M0":
            assert f.mitigation.name == "M0"
        assert all(m.inner is not meters[0].inner for m in meters[1:])  # one filter per robot


def test_normalised_slack_rows_have_unit_scale():
    from mrdc.controllers.cbf import SafetyFilter

    sim, sc, meters, _ = R.build_arm_l0(CELL, "norm", 97000, 3.0)
    f = meters[0].inner
    assert isinstance(f, SafetyFilter)
    seen = []
    orig = SafetyFilter._slack
    SafetyFilter._slack = lambda s, u, G, b, box: (seen.append(np.linalg.norm(G, axis=1)) or orig(s, u, G, b, box))
    try:
        f._slack(np.zeros(2), np.array([[-4.0, 0.0], [0.0, -6.0]]), np.array([1.0, 1.0]), 1.0)
    finally:
        SafetyFilter._slack = orig
    assert np.allclose(seen[0], 2.0 * 1.3)  # every row rescaled to the length of a row at d_safe


# ------------------------------------------------------------------------------------- the recorder
@pytest.mark.parametrize("arm", ["M5", "norm", "M5A"])
def test_recorder_is_a_pure_observer(arm):
    """The same run with and without recorders: identical trajectory, bit for bit, and identical filter counters."""
    sims = []
    for store in (None, R.TraceStore()):
        sim, sc, meters, _ = R.build_arm_l0(CELL, arm, 97000, 12.0, store)
        traj = sim.run(duration=7.0)
        sims.append((traj.states, [(m.inner.stats.n_solves, m.inner.stats.n_infeasible, m.inner.stats.n_modified) for m in meters], store))
    assert np.array_equal(sims[0][0], sims[1][0])
    assert sims[0][1] == sims[1][1]
    store = sims[1][2]
    a = store.arrays()
    assert len(a["tk_i"]) == sum(s[0] for s in sims[1][1])
    assert int(a["tk_infeasible"].sum()) == sum(s[1] for s in sims[1][1])
    # whenever the hard QP was solvable, no row was violated (the hard rows hold), whatever the arm
    if arm == "M5":
        feas = ~a["tk_infeasible"][a["rw_tick"]]
        assert (a["rw_slack"][feas] < 1e-6).all() and (a["rw_viol_base"][feas] < 1e-6).all()
        assert (a["rw_slack"][~feas] > 0).any()


@pytest.mark.parametrize("cell,arm", [(CELL, "M0"), (CELL, "M5C"), ("drone-rendezvous", "M5A")])
def test_traced_and_untraced_whole_runs_agree(cell, arm, tmp_path):
    """Full runs through the real entry point: the row (closest approach, solve counts, ages, progress) is the same with
    and without the trace."""
    a = R.l0_task((cell, arm, 97001, None))
    b = R.l0_task((cell, arm, 97001, str(tmp_path)))
    assert a["traced"] is False and b["traced"] is True
    for k in a:
        if k not in ("wall_s", "traced"):
            assert (a[k] == b[k]) or (pd.isna(a[k]) and pd.isna(b[k])), k


def test_first_contact():
    s = np.zeros((5, 3, 2))
    s[:, 1, 0] = 5.0
    s[:, 2, 0] = [9, 9, 9, 5.5, 5.5]
    t, a, b = R.first_contact(s, 0.54, 0.001)
    assert (a, b) == (1, 2) and t == pytest.approx(0.003)
    assert np.isnan(R.first_contact(s[:3], 0.54, 0.001)[0])


# ------------------------------------------------------------------- a few real runs (try-out seeds)
@pytest.fixture(scope="module")
def smoke(tmp_path_factory):
    out = tmp_path_factory.mktemp("e10_smoke")
    rows = [R.l0_task((CELL, arm, s, str(out / "trace"))) for s in SMOKE_SEEDS for arm in R.CORE_ARMS]
    runs = pd.DataFrame(rows)
    runs.to_csv(out / "runs.csv", index=False)
    return out, runs


def test_smoke_has_collisions_and_remedies_do_not(smoke):
    out, runs = smoke
    m5 = runs[runs.arm == "M5"]
    assert m5.collided.sum() >= 3  # L0 has collision segments on the try-out seeds
    assert m5.collided.astype(bool).equals(m5.below_083.astype(bool))  # amr: the two lines are the same line
    assert not runs[runs.arm.isin(["M5A", "M5C"])].collided.any()
    assert (m5.t_contact > 0).sum() == m5.collided.sum()
    assert A.validity(runs, out / "trace", smoke=True)["valid"]


def test_analysis_definitions_on_smoke(smoke):
    out, runs = smoke
    mech = A.mechanism(runs, out / "trace", CELL)
    eps, an = mech["episodes"], mech["anatomy"]
    assert len(an) >= 3 and an.has_episode.all()
    assert (an.infeasible_last05_any).all()  # a violated d_safe row happens only at unsolvable ticks
    assert (an.ep_src_excess > 1.0).all()  # the silent robot's circle is much larger than d_safe
    assert (an.ep_u_close > 0).all()
    assert eps.angle.dropna().median() > 90
    # every episode starts from a fresh partner row violated by more than PUSH_VIOL: re-derive one by hand
    tr = A.load_trace(out / "trace", CELL, "M5", int(an.seed.iloc[0]))
    e = A.find_episodes(tr, A.push_viol(R.CELLS[CELL])).iloc[0]
    row = tr.R[(tr.R.tick == e.tick) & (tr.R.j == e.partner)].iloc[0]
    assert row.A <= tr.a_max and row.viol_base > 0.5 and e.max_viol_base >= row.viol_base - 1e-4
    s = A.summarize(mech, int((runs.arm == "M5").sum()))
    assert s["n_collision_runs"] == len(an) and s["same_event"]["M0"]["infeasible_frac_median"] <= 0.1
    assert s["same_event"]["M5A"]["below_contact"] == 0


def test_figure_draws_the_first_colliding_seed(smoke, tmp_path):
    out, runs = smoke
    seed = F.pick_run(runs)
    assert seed == int(runs[(runs.arm == "M5") & runs.collided.astype(bool)].seed.min())
    summ = A.mechanism(runs, out / "trace", CELL)["anatomy"]
    info = F.draw(A.load_trace(out / "trace", CELL, "M5", seed), tmp_path / "fig", summary=summ)
    assert (tmp_path / "fig.png").stat().st_size > 20000 and info["seed"] == seed and info["has_episode"]
    assert F.pick_run(runs[~runs.collided.astype(bool)]) is None


# ------------------------------------------------------------------------------- verdict logic
def _runs(rates: dict, n=100):
    rows = []
    for arm, r in rates.items():
        k = int(round(r * n))
        for s in range(n):
            rows.append(dict(cell=CELL, arm=arm, seed=s, collided=s < k, below_083=s < k, min_dist=1.0, n_infeasible=10))
    return pd.DataFrame(rows)


GOOD = dict(M0=0.04, M5=0.65, M5A=0.0, M5C=0.0, weighted=0.0, cap03=0.0, cap06=0.0, cap09=0.03, rho1=0.8, norm=0.5, oneA=0.35,
            nodbl=0.3, sym=0.6, cap12=0.2, cap15=0.55)
GOOD_S = dict(n_with_episode=60, src_excess_median=2.1, src_excess_ge1_share=0.95, angle_median=160.0, angle_share_gt90=0.9,
              pusher_infeasible_share=1.0, same_event=dict(M5=dict(infeasible_frac_median=0.6), M5A=dict(infeasible_frac_median=0.62),
                                                           M5C=dict(infeasible_frac_median=0.64), M0=dict(infeasible_frac_median=0.0)),
              dose=dict(share_hi=0.17, share_lo=0.005), silent_share=0.95, pushed_not_silent_share=0.97, u_close_pos_share=1.0,
              u_close_median=1.2, push_episode_share=1.0)


def _ev(rates, s):
    runs = _runs(rates)
    return A.evaluate(A.rates_table(runs, CELL), A.variant_table(runs, CELL), s)


def test_verdict_consistent():
    ev = _ev(GOOD, GOOD_S)
    assert ev["verdict"] == "consistent" and not ev["failed_secondary"] and ev["mismatched_variants"] == []
    # near-definitional items are labelled as such
    assert {it["item"] for it in ev["items"] if not it["discriminating"] and it["group"] in ("C2", "C3")}


def test_more_collisions_than_expected_is_not_a_failure():
    assert _ev(dict(GOOD, M5=0.95), GOOD_S)["verdict"] == "consistent"  # C1a is one-sided (>= 0.57)
    assert _ev(dict(GOOD, M5=0.56), GOOD_S)["verdict"] == "inconsistent"


def test_m0_is_a_sanity_note_not_a_verdict_input():
    ev = _ev(dict(GOOD, M0=0.12), GOOD_S)
    assert ev["verdict"] == "consistent"
    assert any("S0" in x for x in ev["failed_secondary"])


def test_verdict_partly_consistent():
    assert _ev(GOOD, dict(GOOD_S, angle_median=100.0))["verdict"] == "partly_consistent"
    ev = _ev(GOOD, dict(GOOD_S, n_with_episode=10))  # too few collision runs: mechanism uninformative
    assert ev["verdict"] == "partly_consistent" and not ev["mechanism_informative"]
    # a structural variant (oneA: the paper's "two-term rule" sentence) that does not come out as predicted
    ev = _ev(dict(GOOD, oneA=0.0), GOOD_S)
    assert ev["verdict"] == "partly_consistent" and [m["variant"] for m in ev["mismatched_variants"]] == ["oneA"]
    # two of the seven other variants mismatch: only one is allowed
    ev = _ev(dict(GOOD, cap15=0.0, cap12=0.0), GOOD_S)
    assert ev["verdict"] == "partly_consistent" and {m["variant"] for m in ev["mismatched_variants"]} == {"cap15", "cap12"}
    # exactly one of the other seven may mismatch
    assert _ev(dict(GOOD, cap12=0.0), GOOD_S)["verdict"] == "consistent"


def test_verdict_inconsistent():
    assert _ev(dict(GOOD, M5=0.3), GOOD_S)["verdict"] == "inconsistent"  # the failure itself does not appear
    assert _ev(dict(GOOD, M5A=0.2), GOOD_S)["verdict"] == "inconsistent"  # remedy collides
    assert _ev(dict(GOOD, weighted=0.5, rho1=0.0, norm=0.0), GOOD_S)["verdict"] == "inconsistent"  # 3 structural flip


def test_each_mismatched_variant_is_listed_by_name_in_the_report(smoke):
    runs = _runs(dict(GOOD, nodbl=0.0, cap12=0.0))
    ev = A.evaluate(A.rates_table(runs, CELL), A.variant_table(runs, CELL), GOOD_S)
    txt = A.report(dict(validity=dict(valid=True, problems=[]), evaluation=ev, tables={}, summary={}), "t")
    assert "nodbl predicted N" in txt and "cap12 predicted N" in txt and "partly_consistent" in txt


def test_invalid_batch_gives_no_verdict(smoke, tmp_path):
    runs = _runs(GOOD)
    ev = A.evaluate(A.rates_table(runs, CELL), A.variant_table(runs, CELL), GOOD_S, valid=False)
    assert ev["verdict"] == "invalid"
    out, _ = smoke  # try-out rows are not the E10 plan: validity (non-smoke) fails, so the analysis must say invalid
    res = A.run_analysis(out, smoke=False)
    assert not res["validity"]["valid"] and res["evaluation"]["verdict"] == "invalid"
    txt = A.report(res, "real seeds")
    assert "INVALID" in txt and "| group |" not in txt and "consistent" not in txt.split("## Verdict")[1].split("\n")[0]


def test_classify():
    assert A.classify(0.05, 0.04, 0.65, 0.05) == "eliminated"
    assert A.classify(0.30, 0.04, 0.65, 0.05) == "reduced"
    assert A.classify(0.60, 0.04, 0.65, 0.05) == "not_fixed"


def test_validity_flags_problems(smoke):
    out, runs = smoke
    bad = runs.copy()
    bad.loc[0, "n_infeasible"] += 1
    assert not A.validity(bad, out / "trace", smoke=True)["valid"]
    assert not A.validity(runs, out / "trace", smoke=False)["valid"]  # try-out rows are not the E10 plan


# --------------------------------------------------------------------- plan and code agree
def test_plan_band_block_equals_the_code():
    plan = (ROOT / "docs" / "e10-plan.md").read_text()
    m = re.search(r"<!-- BANDS-BEGIN -->\s*```json\n(.*?)\n```\s*<!-- BANDS-END -->", plan, re.S)
    assert m, "docs/e10-plan.md must hold the machine-readable criteria block"
    block = json.loads(m.group(1))
    code = json.loads(json.dumps(A.BANDS))
    assert block["BANDS"] == code
    assert block["PREDICT"] == A.PREDICT
    assert block["seeds"] == [R.E10_SEEDS[1], R.E10_SEEDS[2]]
    assert A.STRUCTURAL == tuple(block["STRUCTURAL"]) and A.MIN_OTHER_MATCH == block["MIN_OTHER_MATCH"]
    assert A.MIN_STRUCT_PARTLY == block["MIN_STRUCT_PARTLY"]


def test_no_rclpy_and_core_untouched():
    for f in ("e10_run.py", "e10_analyze.py", "e10_figure.py"):
        assert "rclpy" not in (ROOT / "experiments" / f).read_text()
    assert not list((ROOT / "src" / "mrdc").rglob("*e10*"))
