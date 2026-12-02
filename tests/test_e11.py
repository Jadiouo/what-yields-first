"""E11 plumbing (no E11 experiment is run): seed ranges, the plan, the arms, the verdict logic on SYNTHETIC numbers, the plan
and code agreeing. The only simulations are a few real runs on the TRY-OUT seed 97000, used for nothing but "does it run" and
"are the base arms exactly E9's"; no outcome column of those runs is read for any decision, and no seed of the E11 range
102000-102099 is run anywhere in this file."""
import json
import re
import sys
from itertools import permutations, product
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ros2_ws" / "src" / "mrdc_ros"))
sys.path.insert(0, str(ROOT / "experiments"))
import e11_analyze as A  # noqa: E402
import e11_run as R  # noqa: E402
import e6_seed_check as sc6  # noqa: E402
import e9_run as r9  # noqa: E402
from mrdc.controllers.cbf import M5  # noqa: E402
from mrdc.controllers.cbf_e6 import SafetyFilterE6  # noqa: E402

SMOKE_SEED = 97000


# --------------------------------------------------------------------------------------------- seeds
def test_e11_seeds_are_above_and_disjoint_from_every_earlier_range():
    _, lo, hi = R.E11_SEEDS
    assert (lo, hi) == (102000, 102099)
    assert R.overlaps_e11() == []
    prior = R.e11_ranges()
    assert ("E10", 101000, 101099) in prior and ("E9", 100000, 100099) in prior and ("try-out 97000", 97000, 97029) in prior
    assert max(b for _, _, b in prior) == 101099 < lo
    sc6.check()  # the registered ranges among themselves
    R.check_seeds(R.real_seeds())


@pytest.mark.parametrize("bad", [[101099], [101000, 102000], list(range(102000, 102101)), [102000, 102002], [102000, 102000], []])
def test_real_run_refuses_wrong_seeds(bad):
    with pytest.raises(RuntimeError):
        R.check_seeds(bad)


def test_smoke_seeds_must_be_try_out_seeds():
    R.check_seeds([97000, 98001], smoke=True)
    for bad in ([102000], [101000], [96999], [99000]):
        with pytest.raises(RuntimeError):
            R.check_seeds(bad, smoke=True)


def test_overlap_check_really_looks_at_ranges(monkeypatch):
    monkeypatch.setattr(R, "E11_SEEDS", ("E11", 101050, 101149))
    with pytest.raises(RuntimeError, match="overlaps"):
        R.check_seeds([101050], smoke=True)


# ------------------------------------------------------------------------------------------------ plan
def test_plan_counts_and_pairing():
    t = R.plan(R.real_seeds())
    assert len(t) == 100 * 5 * 7 == A.N_ROWS == 3500
    assert len(set(t)) == len(t)
    assert {x[2] for x in t} == set(A.SEEDS)
    assert {x[0] for x in t} == set(A.CELLS) == set(R.CELL_IDS)
    first = R.plan([102000])
    assert len(first) == 35 and {a for _, a, _ in first} == set(R.ARMS) == set(A.ARMS)
    assert R.DOSE_ARMS == A.DOSE and R.WEIGHTS == A.WEIGHTS  # run and analysis agree on the dose arms and their order


def test_cells_are_e9s_cells_and_platform_tables_agree():
    for cid in R.CELL_IDS:
        assert R.CELLS11[cid] is r9.CELLS9[cid]
        c = R.CELLS11[cid]
        assert A.PLATFORM[cid] == c["platform"]
        assert A.R_BODY[c["platform"]] == c["cell"].r_body and A.D_SAFE[c["platform"]] == c["cell"].d_safe
    assert R.BELOW_FRAC == A.CRITERIA["below_fraction"] == 0.83


def test_estimate_is_finite_and_sums():
    t = R.plan(R.real_seeds())
    w = sum(R.est_seconds(x) for x in t) / 3600
    assert 2.5 < w < 3.5  # about 3.0 worker-hours on E9's timing anchor


# ----------------------------------------------------------------------------------------------- arms
@pytest.mark.parametrize("cid", ["amr-rendezvous-N20", "drone-rendezvous-N10", "drone-rendezvous-N20"])
def test_dose_arms_are_the_soft_qp_on_an_m5_base(cid, monkeypatch):
    """Built, not run: every w arm = SafetyFilterE6 fallback 'weighted' with its own weight on M5's margin rule; M5 itself is
    the equal-weight end point; M5A = layered; M0 plain."""
    monkeypatch.setattr(R.r5, "N", R.CELLS11[cid]["n"])
    for arm in R.ARMS:
        sim, _, meters, _ = R.build_arm_l0(cid, arm, SMOKE_SEED, 1.0)
        f = meters[0].inner
        assert len(meters) == R.CELLS11[cid]["n"]
        if arm in R.WEIGHTS and arm != "M5":
            assert isinstance(f, SafetyFilterE6) and f.fallback_e6 == "weighted" and f.infl_weight == R.WEIGHTS[arm]
            assert isinstance(f.mitigation, M5) and f.mitigation.margin_cap is None  # uncapped age rule, as M5
            assert all(isinstance(m.inner, SafetyFilterE6) and m.inner.infl_weight == R.WEIGHTS[arm] for m in meters)
        elif arm == "M5A":
            assert isinstance(f, SafetyFilterE6) and f.fallback_e6 == "layered"
        else:
            assert getattr(f, "fallback_e6", None) is None
    assert R.r10.SafetyFilterE6 is SafetyFilterE6  # the class e10_run.make_filter builds the weighted arm from


def test_lattice_spacing_is_e9s():
    assert R.lattice_kappa() == r9.load_frozen()["kappa"] == 0.8


# ----------------------------------------------------- a few real runs on a try-out seed (does it run? same as E9?)
@pytest.fixture(scope="module")
def smoke_rows():
    k = R.lattice_kappa()
    return pd.DataFrame([R.l0_task((cid, arm, SMOKE_SEED, k)) for cid in R.CELL_IDS for arm in R.ARMS])


def test_every_cell_and_arm_runs(smoke_rows):
    d = smoke_rows
    assert len(d) == 35 and set(zip(d.cell, d.arm)) == {(c, a) for c in R.CELL_IDS for a in R.ARMS}
    cols = ["min_dist", "min_dist_over_dsafe", "P", "n_infeasible", "n_solves"]
    assert np.isfinite(d[cols].to_numpy(float)).all() and (d.n_solves > 0).all() and (d.min_dist > 0).all()
    assert (d.below_083 == (d.min_dist_over_dsafe < 0.83)).all()
    assert set(d.n) == {10, 20} and d[d.scenario == "lattice"].kappa.eq(0.8).all()
    assert d[d.scenario == "rendezvous"].kappa.isna().all()
    for c in ("below_083", "body_contact", "crowded_end"):  # present and boolean; their VALUES are not looked at
        assert d[c].dtype == bool
    for a in R.ARMS:  # the infl_weight column says what the arm is
        w = d[d.arm == a].infl_weight.astype(float)
        assert (w.isna().all() if a not in R.WEIGHTS else np.allclose(w, R.WEIGHTS[a]))


def test_base_arms_are_bit_for_bit_e9s_in_every_cell(smoke_rows):
    """E11's M0 / M5 / M5A on a try-out seed equal E9's own l0_task in ALL five cells. Compares, prints nothing."""
    r9.ACTIVE_KAPPA = R.lattice_kappa()
    try:
        for cid in R.CELL_IDS:
            for arm in ("M0", "M5", "M5A"):
                a = smoke_rows[(smoke_rows.cell == cid) & (smoke_rows.arm == arm)].iloc[0]
                b = r9.l0_task((cid, arm, SMOKE_SEED))
                for col in ("min_dist", "P", "n_solves", "n_infeasible", "n_modified", "n_rows", "H", "n_layer_slack"):
                    assert a[col] == b[col], (cid, arm, col)
    finally:
        r9.ACTIVE_KAPPA = None


def test_the_m5_based_arms_share_every_run_without_an_unsolvable_tick(smoke_rows):
    """The validity invariant (plan 7.3) holds on real runs: boolean pass / fail only, no value is read out."""
    assert A.invariant_problems(smoke_rows) == []


# --------------------------------------------------------------------------------------------- statistics
def _brute_page_p(ev):
    """Independent exact p: enumerate every within-seed rearrangement of the events (feasible for a handful of seeds)."""
    n, k = ev.shape
    pos = np.arange(1, k + 1)
    t_obs = int((ev * pos).sum())
    per_seed = [sorted({tuple(p) for p in permutations(row)}) for row in ev.astype(int)]
    tot = hit = 0
    for combo in product(*per_seed):
        tot += 1
        hit += int(sum((np.array(c) * pos).sum() for c in combo) <= t_obs)
    return hit / tot


def test_page_trend_p_equals_brute_force_enumeration():
    rng = np.random.default_rng(0)
    for _ in range(12):
        ev = rng.random((3, 5)) < rng.random((3, 1))
        assert A.page_trend_p(ev)["p"] == pytest.approx(_brute_page_p(ev), abs=1e-12)


def test_page_trend_direction_and_null_calibration():
    n = 100
    hi_first = np.zeros((n, 5), bool)
    hi_first[:90, 0] = True
    hi_first[:60, 1] = True
    hi_first[:30, 2] = True  # events at high w
    assert A.page_trend_p(hi_first)["p"] < 1e-10
    assert A.page_trend_p(hi_first[:, ::-1])["p"] > 0.999  # the reverse trend is not evidence
    assert A.page_trend_p(np.ones((n, 5), bool))["p"] == 1.0 and A.page_trend_p(np.zeros((n, 5), bool))["p"] == 1.0
    rng = np.random.default_rng(1)  # exchangeable arms: the one-sided p is (conservatively) uniform
    ps = np.array([A.page_trend_p(rng.random((n, 1)) < rng.random((n, 5)) * 0 + 0.4)["p"] for _ in range(300)])
    assert (ps <= 0.05).mean() < 0.09 and ps.mean() > 0.4


def test_noninferiority_is_always_the_exact_test_and_monotone_in_b():
    n = 100
    for b, c in ((20, 10), (5, 5), (12, 0), (0, 0), (0, 9), (9, 0), (3, 0), (7, 3)):
        assert A.noninferior(b, c, n)["method"] == "exact"  # no Wald branch, whatever b + c is
    assert not A.noninferior(20, 10, n)["passes"] and not A.noninferior(12, 0, n)["passes"] and not A.noninferior(9, 0, n)["passes"]
    e = A.noninferior(0, 0, n)  # nothing discordant: a difference of 0.10 is excluded outright
    assert e["passes"] and e["p_sup"] < 0.04
    assert A.noninferior(0, 9, n)["passes"] and A.noninferior(3, 0, n)["passes"] and A.noninferior(5, 5, n)["passes"]
    # the old rule switched from the exact test to a Wald bound at b + c = 10, so (6, 3) failed and (7, 3) passed; now neither
    assert not A.noninferior(6, 3, n)["passes"] and not A.noninferior(7, 3, n)["passes"]
    for c in range(0, 16):  # more weighted-only events never turn a failure back into a pass
        flags = [A.noninferior(b, c, n)["passes"] for b in range(0, 35)]
        k = flags.index(False) if False in flags else len(flags)
        assert not any(flags[k:]), (c, flags)
    for b in range(0, 15):  # and more comparator-only events never hurt
        flags = [A.noninferior(b, c, n)["passes"] for c in range(0, 16)]
        k = flags.index(True) if True in flags else len(flags)
        assert all(flags[k:]), (b, flags)
    ps = [A.noninferior(b, 0, n)["p_sup"] for b in range(0, 10)]
    assert all(x <= y + 1e-12 for x, y in zip(ps, ps[1:]))


def test_transition_description():
    assert A.transition([0.9, 0.9, 0.9, 0.9, 0.9])["shape"] == "no_effect"
    t = A.transition([0.9, 0.85, 0.05, 0.02, 0.0])
    assert t["shape"] == "threshold" and t["biggest_step"] == "w0.3->w0.1"
    assert A.transition([0.9, 0.7, 0.5, 0.3, 0.1])["shape"] == "gradual"


# ----------------------------------------------------------- synthetic data for the analysis logic
def _df(rates: dict, prog: dict | None = None, n=100):
    """rates = {cell: {arm: rate}} on the PRIMARY ruler; the secondary ruler gets the same events. Event i of an arm is
    'i < k' so that events are nested (the more failing arm contains the less failing one)."""
    rows = []
    for cell in A.CELLS:
        plat = A.PLATFORM[cell]
        for arm in A.ARMS:
            k = int(round(rates[cell][arm] * n))
            pk = int(round((prog or {}).get(cell, {}).get(arm, 1.0) * n))
            for s in range(n):
                ev = s < k
                md = (0.3 if ev else 5.0) * A.D_SAFE[plat]  # 0.3 d_safe is below 0.83 d_safe AND inside 2 r_body on both platforms
                rows.append(dict(cell=cell, arm=arm, seed=102000 + s, platform=plat,
                                 scenario="lattice" if "lattice" in cell else "rendezvous", n=int(cell.rsplit("N", 1)[1]),
                                 kappa=0.8 if "lattice" in cell else np.nan, infl_weight=A.WEIGHTS.get(arm, np.nan),
                                 min_dist=md, min_dist_over_dsafe=md / A.D_SAFE[plat], below_083=ev, body_contact=ev,
                                 P=0.9 if s < pk else 0.1, n_solves=1000, n_infeasible=10, n_layer_slack=1 if arm == "M5A" and s < 3 else 0,
                                 code_dirty=False, code_sha="c", plan_sha="p", frozen_sha="f", analysis_sha="a", python="3",
                                 numpy="2", scipy="1", quadprog="0.1", qpsolvers="4", solver="quadprog", git="g", git_head="h"))
    return pd.DataFrame(rows)


GOOD_CELL = dict(M0=0.10, M5=0.90, w030=0.70, w010=0.30, w003=0.06, weighted=0.03, M5A=0.02)
GOOD = {c: dict(GOOD_CELL) for c in A.CELLS}


def _gen(**over):
    r = {c: dict(GOOD_CELL) for c in A.CELLS}
    for cell, upd in over.items():
        r[cell.replace("_", "-")].update(upd)
    return r


def _run(rates, prog=None):
    df = _df(rates, prog)
    prim = [A.evaluate_cell(df, c, A.PRIMARY[A.PLATFORM[c]]) for c in A.CELLS]
    A.label_cells(prim)
    return df, prim, {r["cell"]: r["label"] for r in prim}


def test_all_cells_support_when_the_rate_falls_with_the_weight_and_weighted_matches_m5a():
    _, prim, lab = _run(GOOD)
    assert set(lab.values()) == {"supports"}
    assert A.overall(lab)["code"] == "W-A"
    assert all(r["informative"] and r["monotone"] and r["same_level_as_m5a"] and r["weighted_far_below_m5"] and r["trend_passes"]
               for r in prim)
    assert prim[0]["transition"]["shape"] in ("gradual", "threshold")


def test_no_trend_is_does_not_support():
    flat = dict(w030=0.90, w010=0.90, w003=0.90, weighted=0.90)  # the weight changes nothing
    _, prim, lab = _run(_gen(amr_rendezvous_N20=flat))
    x = next(p for p in prim if p["cell"] == "amr-rendezvous-N20")
    assert not x["trend_passes"] and lab["amr-rendezvous-N20"] == "does_not_support" and A.overall(lab)["code"] == "W-N"
    _, _, lab2 = _run(_gen(drone_rendezvous_N20=dict(w030=0.2, w010=0.4, w003=0.6, weighted=0.8)))  # the reverse trend
    assert lab2["drone-rendezvous-N20"] == "does_not_support"


def test_a_reversal_larger_than_0_10_is_not_monotone_even_when_the_trend_test_passes():
    _, prim, lab = _run(_gen(amr_lattice_N10=dict(w030=0.30, w010=0.50, w003=0.06, weighted=0.03)))
    x = next(p for p in prim if p["cell"] == "amr-lattice-N10")
    assert x["trend_passes"] and not x["monotone"] and x["largest_reversal"] == pytest.approx(0.20)
    assert lab["amr-lattice-N10"] == "does_not_support" and A.overall(lab)["code"] == "W-N"
    _, prim2, lab2 = _run(_gen(amr_lattice_N10=dict(w030=0.50, w010=0.58, w003=0.06, weighted=0.03)))  # 0.08 reversal: tolerated
    assert next(p for p in prim2 if p["cell"] == "amr-lattice-N10")["monotone"] and lab2["amr-lattice-N10"] == "supports"


def test_monotone_but_weighted_above_m5a_is_partial():
    _, prim, lab = _run(_gen(amr_lattice_N10=dict(M0=0.02, M5=0.45, w030=0.40, w010=0.25, w003=0.16, weighted=0.12, M5A=0.0)))
    assert lab["amr-lattice-N10"] == "partial" and A.overall(lab)["code"] == "W-P"


def test_weighted_better_than_m5a_still_supports():
    _, _, lab = _run(_gen(drone_rendezvous_N20=dict(M0=0.33, M5=1.0, M5A=0.09, w030=0.9, w010=0.5, w003=0.1, weighted=0.0)))
    assert lab["drone-rendezvous-N20"] == "supports"


def test_same_level_uses_the_one_sided_bound_not_a_point_threshold():
    # weighted 0.03 vs M5A 0.00 on nested events: b = 3, c = 0 (exact branch) -> shown to be within 0.10: the same level
    _, prim, lab = _run(_gen(amr_rendezvous_N20=dict(M5A=0.0, weighted=0.03, w003=0.06)))
    x = next(p for p in prim if p["cell"] == "amr-rendezvous-N20")
    assert x["weighted_vs_m5a"]["noninferiority"]["method"] == "exact" and lab["amr-rendezvous-N20"] == "supports"
    # six of 100 pairs worse with no pair better: the point difference is 0.06, but with 100 pairs "within 0.10" is not shown
    _, prim, lab = _run(_gen(amr_rendezvous_N20=dict(M5A=0.0, weighted=0.06, w003=0.08)))
    assert prim[0]["weighted_vs_m5a"]["noninferiority"]["method"] == "exact" and lab["amr-rendezvous-N20"] == "partial"
    # weighted 0.15 vs M5A 0.02: b = 13 -> not the same level -> partial
    _, prim, lab = _run(_gen(amr_rendezvous_N20=dict(M5A=0.02, weighted=0.15, w003=0.20)))
    assert lab["amr-rendezvous-N20"] == "partial"
    # weighted 0.09 vs M5A 0.09 with some disagreement (b = c = 6): the old point threshold is gone, the bound passes
    assert A.noninferior(6, 6, 100)["passes"]


def test_guards_make_a_cell_undecidable_not_a_failure():
    _, prim, lab = _run(_gen(drone_rendezvous_N10=dict(M5=0.30, w030=0.2, w010=0.1, w003=0.05, weighted=0.03),
                             amr_lattice_N10=dict(M5A=0.80)))
    assert lab["drone-rendezvous-N10"] == "undecidable" and lab["amr-lattice-N10"] == "undecidable"
    by = {x["cell"]: x for x in prim}
    assert not by["drone-rendezvous-N10"]["guard1_failure_present"] and not by["amr-lattice-N10"]["guard2_comparator_works"]
    assert A.overall(lab)["code"] == "W-B" and A.overall(lab)["n_informative"] == 3


def test_overall_is_exclusive_and_exhaustive_over_all_label_combinations():
    for combo in product(("supports", "partial", "does_not_support", "undecidable"), repeat=len(A.CELLS)):
        lab = dict(zip(A.CELLS, combo))
        inf = {c: l for c, l in lab.items() if l != "undecidable"}
        plats = {A.PLATFORM[c] for c in inf}
        # conditions written independently of the implementation, in the order of the plan's table
        if len(inf) < 2:
            want = "W-U"
        elif "does_not_support" in inf.values():
            want = "W-N"
        elif "partial" in inf.values():
            want = "W-P"
        elif len(inf) >= 4 and plats == {"amr", "drone"}:
            want = "W-A"
        else:
            want = "W-B"
        o = A.overall(lab)
        assert o["code"] == want and o["text"].startswith(A.SENTENCES[want])


def test_progress_collapse_of_weighted_is_written_into_the_sentence_and_never_changes_a_label():
    prog = {c: dict(M0=1.0, M5=0.1, M5A=0.8, weighted=0.1) for c in A.CELLS}
    df, prim, lab = _run(GOOD, prog=prog)
    pb = A.progress_block(df, "drone-rendezvous-N10")
    assert pb["relation"] == "weighted_loses_more" and pb["collapse"]["weighted"] and not pb["collapse"]["M5A"]
    assert set(lab.values()) == {"supports"}
    o = A.overall(lab, [p["cell"] for p in (A.progress_block(df, c) for c in A.CELLS) if p["collapse"]["weighted"]])
    assert o["code"] == "W-A" and set(o["progress_collapse_in_supports"]) == set(A.CELLS) and "伴隨進度崩" in o["text"]
    o2 = A.overall(lab, [])
    assert o2["text"].endswith(A.NO_COLLAPSE_NOTE) and o2["progress_collapse_in_supports"] == []
    sec = [A.evaluate_cell(df, c, A.SECONDARY[A.PLATFORM[c]]) for c in A.CELLS]
    A.label_cells(sec, holm=False)
    assert all(s["event"] == A.SECONDARY[s["platform"]] for s in sec)


def test_family_size_stays_five_even_when_cells_are_uninformative():
    _, prim, _ = _run(_gen(amr_lattice_N10=dict(M5=0.10, w030=0.1, w010=0.1, w003=0.1, weighted=0.1)))
    assert len(prim) == 5 and next(x for x in prim if x["cell"] == "amr-lattice-N10")["p_adjusted"] == 1.0
    with pytest.raises(ValueError):
        A.label_cells(prim[:4])


def _shape_note(rates_by_cell):
    _, prim, lab = _run(rates_by_cell)
    tr = {r["cell"]: r["transition"] for r in prim}
    return prim, lab, tr, A.overall(lab, [], tr)


def test_shape_note_when_only_the_last_step_falls():
    flat_then_drop = dict(w030=0.88, w010=0.86, w003=0.84, weighted=0.03)  # plateau, then a drop at w 0.03 -> 0.01
    prim, lab, tr, o = _shape_note(_gen(amr_rendezvous_N20=flat_then_drop))
    assert lab["amr-rendezvous-N20"] == "supports"  # the label does not change: weak monotone + end points are met
    t = tr["amr-rendezvous-N20"]
    assert t["shape"] == "threshold" and t["biggest_step"] == "w0.03->w0.01"
    assert o["code"] == "W-A" and "形狀註記" in o["text"] and "沒有逐步下降的證據" in o["text"]
    assert "amr-rendezvous-N20：門檻型，最大單步 w0.03->w0.01" in o["text"]


def test_shape_note_when_only_the_first_step_falls():
    first = dict(w030=0.05, w010=0.04, w003=0.03, weighted=0.02)  # the whole drop is M5 -> w 0.3 (a QP rewrite included)
    prim, lab, tr, o = _shape_note(_gen(drone_rendezvous_N10=first))
    assert lab["drone-rendezvous-N10"] == "supports"
    t = tr["drone-rendezvous-N10"]
    assert t["shape"] == "threshold" and t["biggest_step"] == "w1->w0.3" and t["biggest_step_share"] >= 0.9
    assert "drone-rendezvous-N10 的落差主要出現在 M5 到 w = 0.3 這一步" in o["text"] and "QP 寫法的改變" in o["text"]
    assert any("drone-rendezvous-N10" in w for w in o["shape_warnings"])


def test_shape_note_gradual_cells_may_say_smaller_weight_fewer_failures_and_w_b_carries_the_note_too():
    prim, lab, tr, o = _shape_note(GOOD)  # GOOD falls in steps
    assert o["code"] == "W-A" and "只能用於形狀為漸變的格" in o["text"]
    gradual = [c for c in A.CELLS if tr[c]["shape"] == "gradual"]
    assert all(c in o["text"].split("只能用於形狀為漸變的格：")[1] for c in gradual)
    # W-B (two informative cells, both support) carries the same note; W-P / W-N / W-U do not
    lab_b = {c: ("supports" if c in A.CELLS[:2] else "undecidable") for c in A.CELLS}
    ob = A.overall(lab_b, [], tr)
    assert ob["code"] == "W-B" and "形狀註記" in ob["text"]
    lab_p = dict(lab_b, **{A.CELLS[0]: "partial"})
    assert "形狀註記" not in A.overall(lab_p, [], tr)["text"]


# ------------------------------------------------------------------------------------------------ validity
def _write(tmp_path, df):
    d = tmp_path / "e11"
    d.mkdir(exist_ok=True)
    plan = tmp_path / "plan.md"
    plan.write_text("x")
    frozen = tmp_path / "frozen.json"
    frozen.write_text(json.dumps(dict(kappa=0.8)))
    man = tmp_path / "man.json"
    df = df.copy()
    df["plan_sha"], df["frozen_sha"], df["analysis_sha"] = A.file_sha(plan), A.file_sha(frozen), A.analysis_sha()
    df.to_csv(d / "runs.csv", index=False)
    man.write_text(json.dumps(dict(sha256=A.A8.sha256(d / "runs.csv"), rows=len(df))))
    return d, plan, frozen, man, df


def test_analyze_end_to_end_and_invalid_gives_no_verdict(tmp_path):
    d, plan, frozen, man, df = _write(tmp_path, _df(GOOD))
    j = A.analyze(d, plan, frozen, man, git_checks=False)
    assert j["judgement_valid"] and j["verdict"] == "W-A" and len(j["primary"]) == 5
    assert "M5A fell back" in A.summary(j) and j["arm_table"][0]["cell"] == A.CELLS[0]
    # one row short, a duplicated key, a wrong seed, a dirty row: each makes the batch invalid, and then there is no verdict
    for bad in (df.iloc[1:], pd.concat([df, df.iloc[:1]]), df.assign(seed=df.seed + 1), df.assign(code_dirty=True)):
        bad.to_csv(d / "runs.csv", index=False)
        man.write_text(json.dumps(dict(sha256=A.A8.sha256(d / "runs.csv"), rows=len(bad))))
        j = A.analyze(d, plan, frozen, man, git_checks=False)
        assert not j["judgement_valid"] and j["verdict"] == "invalid" and "primary" not in j and "overall" not in j
    # a manifest that does not match the CSV also invalidates
    df.to_csv(d / "runs.csv", index=False)
    man.write_text(json.dumps(dict(sha256="0" * 64, rows=len(df))))
    assert not A.analyze(d, plan, frozen, man, git_checks=False)["judgement_valid"]


def test_invalid_when_an_arm_is_mislabelled_or_a_dose_arm_is_missing(tmp_path):
    base = _df(GOOD)
    d, plan, frozen, man, _ = _write(tmp_path, base)
    wrong_w = base.copy()
    wrong_w.loc[wrong_w.arm == "w010", "infl_weight"] = 0.3
    missing = base[base.arm != "w003"]
    for bad in (wrong_w, missing):
        d, plan, frozen, man, _ = _write(tmp_path, bad)
        j = A.analyze(d, plan, frozen, man, git_checks=False)
        assert not j["judgement_valid"] and j["verdict"] == "invalid" and "primary" not in j


def test_invariant_m5_based_arms_must_equal_m5_in_runs_without_unsolvable_ticks(tmp_path):
    base = _df(GOOD)
    quiet = base.copy()
    m5 = (quiet.arm == "M5") & (quiet.seed == 102000) & (quiet.cell == A.CELLS[0])
    quiet.loc[m5, "n_infeasible"] = 0  # M5 never had an unsolvable tick in this run: every M5-based arm must match it
    assert len(A.invariant_problems(quiet)) > 0  # the other arms still say 10 unsolvable ticks
    for arm in A.M5_BASED:
        quiet.loc[(quiet.arm == arm) & (quiet.seed == 102000) & (quiet.cell == A.CELLS[0]), "n_infeasible"] = 0
    assert A.invariant_problems(quiet) == []
    quiet.loc[(quiet.arm == "w010") & (quiet.seed == 102000) & (quiet.cell == A.CELLS[0]), "min_dist"] += 0.01
    probs = A.invariant_problems(quiet)
    assert any("w010" in p and "min_dist" in p for p in probs)
    d, plan, frozen, man, _ = _write(tmp_path, quiet)
    assert not A.analyze(d, plan, frozen, man, git_checks=False)["judgement_valid"]


def test_git_head_of_the_rows_must_match_the_tag(monkeypatch, tmp_path):
    calls = []

    def fake(*a):
        calls.append(a)
        if a[0] == "rev-parse":
            return 0, "sha"
        if a[0] == "diff":
            return 0, "experiments/e11_run.py" if len(a) > 3 and a[3] == "abcdef1234" else ""
        if a[0] == "ls-files":
            return 0, "x"
        return 0, ""

    monkeypatch.setattr(A, "_git", fake)
    man = ROOT / "docs" / "e11-plan.md"  # any tracked path will do for the fake
    assert A.git_problems(man, ["h_ok"]) == []
    probs = A.git_problems(man, ["abcdef1234"])
    assert len(probs) == 1 and "abcdef1234"[:10] in probs[0] and "differs from tag" in probs[0]


# --------------------------------------------------------------------- plan and code agree
def test_real_run_is_refused_without_the_freeze_tag(monkeypatch):
    """tag_problem is what makes `sim` refuse before the freeze; checked with a fake git so this test never starts a run."""
    monkeypatch.setattr(R.r9, "_git", lambda *a: "")
    assert "not found" in R.tag_problem()
    monkeypatch.setattr(R.r9, "_git", lambda *a: "docs/e11-plan.md" if a and a[0] == "diff" else "sha")
    assert "changed between tag" in R.tag_problem()
    assert R.FREEZE_TAG == A.FREEZE_TAG == "e11-frozen"


def test_plan_criteria_block_equals_the_code():
    plan = (ROOT / "docs" / "e11-plan.md").read_text()
    m = re.search(r"<!-- CRITERIA-BEGIN -->\s*```json\n(.*?)\n```\s*<!-- CRITERIA-END -->", plan, re.S)
    assert m, "docs/e11-plan.md must hold the machine-readable criteria block"
    assert json.loads(m.group(1)) == json.loads(json.dumps(A.CRITERIA))
    for code in A.SENTENCES:  # the plan lists every overall code
        assert f"`{code}`" in plan


def test_every_overall_sentence_is_in_the_plan_word_for_word():
    plan = (ROOT / "docs" / "e11-plan.md").read_text().replace("**", "")
    for code, text in A.SENTENCES.items():
        assert text.replace("**", "") in plan, code


def test_no_rclpy_and_core_untouched():
    for f in ("e11_run.py", "e11_analyze.py"):
        assert "rclpy" not in (ROOT / "experiments" / f).read_text()
    assert not list((ROOT / "src" / "mrdc").rglob("*e11*"))
