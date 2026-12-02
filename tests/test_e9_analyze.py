"""e9_analyze.py on SYNTHETIC data only (made up here, never E9 results): the hypothetical outcomes of the reviews
(WALK below: each with the codes it must give, checked for contradictions between rows; a scratch script printed
the same cases with every sentence), every label / guard / Part F class, the validity guards (manifest and tag
included), the exhaustive proofs that 'undecided' cannot happen and that the Y rows partition every combination, step 0,
and agreement of the constants and conditions with e9_run.py and docs/e9-plan.md."""
import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import e8_analyze as A8  # noqa: E402
import e9_analyze as A  # noqa: E402
import e9_run as E9  # noqa: E402
from motivation_lib import PLATFORMS  # noqa: E402

PLAN = ROOT / "docs" / "e9-plan.md"
PROV = dict(git="abc1234", git_head="a" * 40, code_dirty=False, code_sha="b" * 64, python="3.12.3", numpy="2.4.6",
            scipy="1.16.0", quadprog="0.1.13", qpsolvers="4.8.0", solver="quadprog")
N10 = ("amr-rendezvous-N10", "drone-rendezvous-N10")
FAIL = 60  # a failing cell: M0 5 of 100, M5 60 of 100


def pil(c, b):
    return {p: dict(crowded_end=c, below_083=b) for p in A.PLATS}


PILOT_08 = {"0.8": pil(0.9, 0.2)}
PILOT_NONE = {str(k): pil(0.1, 0.9) for k in A.PILOT_KAPPAS}
PILOT_09 = {"0.8": pil(0.1, 0.9), "0.9": pil(0.9, 0.1)}
PILOT_10 = {"0.8": pil(0.1, 0.9), "0.9": pil(0.1, 0.9), "1.0": pil(0.9, 0.1)}


def make(k=None, crowd=None, prog=None, g=True, kappa=0.8, body=None, off=None, crowd_t_on=None) -> pd.DataFrame:
    """Full set of rows. k[(cell, arm)] = number of seeds that went below 0.83 d_safe (default 5 for M0, 1 for the
    others), the seeds off[(cell, arm)] .. off + k - 1 (default off 0: events are nested, so b = kM5 - kM0 and c = 0).
    body[(cell, arm)] = the first seeds with body_contact (default = the below_083 seeds). crowd[(cell, arm)] = share of
    seeds with crowded_end (default 1.0); crowd_t_on the same for crowded_t_on at t = 8 s; prog[(cell, arm)] = share
    with P >= 0.5 (default 0.95)."""
    k, crowd, prog, body, off, ct = k or {}, crowd or {}, prog or {}, body or {}, off or {}, crowd_t_on or {}
    rows = []
    for cell in A.ALL_CELLS:
        plat, scen, n = A.parse_cell(cell)
        if scen == "lattice" and not g:
            continue
        ds = PLATFORMS[plat]["d_safe"]
        for arm in A.arms_of(cell):
            kk = k.get((cell, arm), 5 if arm == "M0" else 1)
            o = off.get((cell, arm), 0)
            kb = body.get((cell, arm))
            cr, pr, crt = crowd.get((cell, arm), 1.0), prog.get((cell, arm), 0.95), ct.get((cell, arm), 1.0)
            for i, seed in enumerate(A.SEEDS):
                below = o <= i < o + kk
                bc = below if kb is None else i < kb
                crowded_t = i < crt * 100
                ratio = 0.5 if below else 1.05
                crowded = i < cr * 100
                rows.append(dict(cell=cell, arm=arm, seed=seed, platform=plat, scenario=scen, n=n,
                                 arm_mult=A.ALL_MULT.get(arm, np.nan), extra_m=A.extra_m(arm, plat) if arm in A.ALL_MULT else np.nan,
                                 arm_kind="base" if arm in A.BASE_ARMS else "F", min_dist=ratio * ds, min_dist_over_dsafe=ratio,
                                 below_083=below, body_contact=bc, reach=True, P=0.9 if i < pr * 100 else 0.1,
                                 kappa=kappa if scen == "lattice" else np.nan, crowded_end=crowded,
                                 pairs_close_end=n if crowded else 0, max_dist_end_over_dsafe=3.0,
                                 pairs_close_t_on=n if crowded_t else 0, crowded_t_on=crowded_t, star_nbrs_t_on=3,
                                 star_nbrs_end=2, **PROV))
    return pd.DataFrame(rows)


def setk(cells, arm, kk, into=None):
    d = into if into is not None else {}
    for c in cells:
        d[(c, arm)] = kk
    return d


def failing(cells, kk=FAIL, into=None):
    return setk(cells, "M5", kk, into)


NEW = ("amr-rendezvous-N5", "amr-rendezvous-N20", "drone-rendezvous-N5", "drone-rendezvous-N20")
LAT = ("amr-lattice-N10", "drone-lattice-N10")


def run(df, tmp_path, kappa=0.8, pilot=None, set_hashes=True, plan_text="the plan", manifest=True):
    """Write rows, plan, frozen file and (manifest=True) a matching manifest into tmp_path and analyse, without the git
    checks (no tag in a scratch directory). set_hashes=False keeps the hash columns of df."""
    fz, pl, mf = tmp_path / "e9-frozen.json", tmp_path / "e9-plan.md", tmp_path / "e9-manifest.json"
    fz.write_text(json.dumps(dict(kappa=kappa, pilot=pilot or {0.8: PILOT_08, None: PILOT_NONE, 1.0: PILOT_10}.get(kappa, PILOT_09))))
    pl.write_text(plan_text)
    if set_hashes:
        df = df.assign(plan_sha=A.file_sha(pl), frozen_sha=A.file_sha(fz), analysis_sha=A.analysis_sha())
    csv = tmp_path / "l0_runs.csv"
    csv.write_text(df.to_csv(index=False))
    if manifest:
        mf.write_text(json.dumps(dict(sha256=A8.sha256(csv), rows=int(len(df)), git_head="h")))
    elif mf.exists():
        mf.unlink()
    return A.analyze(tmp_path, fz, pl, mf, git_checks=False)


def again(tmp_path):
    """Analyse what run() last wrote, again (after a test changed a file)."""
    return A.analyze(tmp_path, tmp_path / "e9-frozen.json", tmp_path / "e9-plan.md", tmp_path / "e9-manifest.json", git_checks=False)


def labels(j):
    out = {r["cell"]: r["label"] for r in j["confirmatory"]["primary_below_083"]}
    out.update({r["cell"]: r["label"] for r in j["replication_N10"]["primary_below_083"]})
    return out


def has(j, code, scope=None):
    return any(c["code"] == code and (scope is None or c["scope"] == scope) for c in j["conclusions"])


def text(j, code, scope=None):
    return next(c["text"] for c in j["conclusions"] if c["code"] == code and (scope is None or c["scope"] == scope))


def codes(j, scope=None):
    return {c["code"] for c in j["conclusions"] if scope is None or c["scope"] == scope}


# ------------------------------------------------------------------------------ sanity of the generator
def test_synthetic_default_is_valid_and_has_5800_rows(tmp_path):
    df = make()
    assert len(df) == A.N_ROWS == 5800 and A.N_ROWS_NO_G == 5000
    j = run(df, tmp_path)
    assert j["validity"]["valid"] and j["judgement_valid"], j["validity"]["problems"]
    assert j["hashes_now"]["analysis_sha"] == A.analysis_sha()


# -------------------------------------------------- the 14 hypothetical outcomes (review section 2), new design
def test_S1_only_the_two_N10_cells_and_two_lattices_appear(tmp_path):
    j = run(make(failing(N10 + LAT)), tmp_path)
    assert codes(j, "amr") >= {"N-F", "V-ok"} and codes(j, "drone") >= {"N-F", "V-ok"}
    assert has(j, "G-A") and has(j, "X-3") and not has(j, "X-1")  # NOT "both directions widened": N = 10 is not a new count
    assert "N=5：沒有出現" in text(j, "N-F", "amr") and "N=10（重現檢查）：重現" in text(j, "N-F", "amr")
    assert "不是獨立的擠壓幾何" in text(j, "G-A")


def test_S2_weaker_count_is_named_weaker_not_nothing(tmp_path):
    k = failing(["amr-rendezvous-N10"])
    k[("amr-rendezvous-N5", "M5")] = 20  # delta 0.15, Holm passes: weaker
    j = run(make(k), tmp_path)
    assert labels(j)["amr-rendezvous-N5"] == "weaker"
    t = text(j, "N-F", "amr")
    assert "N=5：較弱" in t and "N=20：沒有出現" in t
    assert has(j, "G-D") and has(j, "X-6") and not has(j, "X-4")  # a weaker cell: not "all absent"


def test_S3_amr_none_drone_both_new_counts(tmp_path):
    k = failing(N10 + ("drone-rendezvous-N5", "drone-rendezvous-N20"))
    j = run(make(k), tmp_path)
    assert has(j, "N-F", "amr") and has(j, "N-A", "drone") and has(j, "G-D") and has(j, "X-2")
    assert has(j, "V-ok", "amr") and has(j, "V-ok", "drone")


def test_S4_weaker_and_saturated_lattice_does_not_claim_not_any_squeeze(tmp_path):
    k = failing(N10 + NEW)
    k[("amr-lattice-N10", "M5")] = 20  # weaker
    k[("drone-lattice-N10", "M0")], k[("drone-lattice-N10", "M5")] = 60, 100  # M0 0.60 > 0.50: saturated
    j = run(make(k), tmp_path)
    assert labels(j)["amr-lattice-N10"] == "weaker" and labels(j)["drone-lattice-N10"] == "uninformative"
    assert has(j, "G-U") and has(j, "X-5") and not has(j, "X-2")
    t = text(j, "G-U")
    assert "倉儲車大小：較弱" in t and "小型無人機大小：不具資訊" in t  # both facts stay visible
    assert "不寫「不是任何擠壓都會」" in text(j, "X-5")


def test_S5_pattern_per_platform(tmp_path):
    k = failing(N10 + ("amr-rendezvous-N5",))
    j = run(make(k), tmp_path)
    assert has(j, "N-C", "amr") and has(j, "N-F", "drone") and has(j, "G-D") and has(j, "X-2")


def test_S6_F_S_none_and_F_L_fails_is_late_inflation(tmp_path):
    k = failing(A.ALL_CELLS)
    for c in N10:
        for arm in A.FS_ARMS:
            k[(c, arm)] = 5
        for arm, v in zip(A.FL_ARMS, (5, 5, 60, 70)):
            k[(c, arm)] = v
        for arm in A.FC_ARMS:
            k[(c, arm)] = 2
    j = run(make(k), tmp_path)
    for p in A.PLATS:
        assert has(j, "FS-none", p) and has(j, "FL-up", p) and has(j, "FC-elim", p) and has(j, "Y-late", p)
    t = text(j, "Y-late", "amr")
    assert "不需要資料是舊的" in t and "這一個時刻與時間長度" in t and "輔助（只描述" in t
    assert has(j, "G-A") and has(j, "X-1") and has(j, "R-all") and has(j, "T-same")


def test_S7_star_and_late_both_fail_at_large_x_is_Y_size(tmp_path):
    k = failing(N10)
    for c in N10:
        k.update({(c, "S70"): 5, (c, "S100"): 8, (c, "S150"): 60, (c, "S250"): 70})
        k.update({(c, "L70"): 5, (c, "L100"): 60, (c, "L150"): 60, (c, "L250"): 70})
    j = run(make(k), tmp_path)
    assert has(j, "FS-up", "amr") and has(j, "FL-up", "amr") and has(j, "Y-size", "amr") and not has(j, "Y-late")
    assert "不需要是後來才變大" in text(j, "Y-size", "amr") and "不需要" not in text(j, "FS-up", "amr")
    k2 = {key: v for key, v in k.items() if key[1] not in A.FL_ARMS}  # F-S fails, F-L has nothing: no cause is named
    assert has(run(make(k2), tmp_path), "Y-undecided", "amr")


def test_S8_repairs_back_to_M0_level_count_as_fixed_relative_to_M0(tmp_path):
    cell = "amr-lattice-N10"
    k = failing(N10)
    k.update({(cell, "M0"): 45, (cell, "M5"): 85, (cell, "M5A"): 45, (cell, "M5C"): 49})
    j = run(make(k), tmp_path)
    assert labels(j)[cell] == "appears"
    assert j["repairs"][cell]["M5A"]["status"] == "eliminates" and j["repairs"][cell]["M5C"]["status"] == "eliminates"
    k[(cell, "M5C")] = 60  # M0 + 0.5 (M5 - M0) = 0.45 + 0.20 = 0.65 >= 0.60: reduces
    assert run(make(k), tmp_path)["repairs"][cell]["M5C"]["status"] == "reduces"
    k[(cell, "M5C")] = 70  # above 0.65
    j = run(make(k), tmp_path)
    assert j["repairs"][cell]["M5C"]["status"] == "no_fix" and has(j, "R-fail") and cell in text(j, "R-fail")


def test_S9_no_kappa_part_g_not_run(tmp_path):
    k = failing(N10 + NEW)
    j = run(make(k, g=False), tmp_path, kappa=None)
    assert j["judgement_valid"] and has(j, "G-U") and has(j, "X-5") and not has(j, "X-2")
    assert "沒有跑" in text(j, "G-U") and "uninformative" in labels(j)["amr-lattice-N10"]


def test_S10_uninformative_N10_is_not_called_not_reproduced(tmp_path):
    cell = "amr-rendezvous-N10"
    k = failing(A.ALL_CELLS)
    j = run(make(k, crowd={(cell, "M0"): 0.3}), tmp_path)
    assert has(j, "V-un", "amr") and not has(j, "V-no", "amr") and has(j, "V-ok", "drone")
    assert "不具資訊" in text(j, "V-un", "amr") and "最優先" not in text(j, "V-un", "amr")
    assert all(has(j, c, "amr") for c in ("FU-moot", "FS-moot", "FL-moot", "FC-moot", "Y-moot"))


def test_S11_delta_exactly_at_the_threshold_is_appears(tmp_path):
    k = {("amr-lattice-N10", "M0"): 5, ("amr-lattice-N10", "M5"): 35}
    j = run(make(k), tmp_path)
    r = next(r for r in j["confirmatory"]["primary_below_083"] if r["cell"] == "amr-lattice-N10")
    assert r["delta"] == pytest.approx(0.30) and r["label"] == "appears" and r["delta_in_sensitive_band"]
    k[("amr-lattice-N10", "M5")] = 34
    assert labels(run(make(k), tmp_path))["amr-lattice-N10"] == "weaker"


def test_S12_drone_N10_not_reproduced_gets_its_own_code_even_if_amr_is_fine(tmp_path):
    k = failing(N10[:1] + ("amr-rendezvous-N5", "amr-rendezvous-N20"))
    j = run(make(k), tmp_path)
    assert has(j, "V-ok", "amr") and has(j, "V-no", "drone") and has(j, "N-A", "amr") and has(j, "N-F", "drone")
    assert "最優先" in text(j, "V-no", "drone")


def test_S13_nothing_appears_anywhere(tmp_path):
    j = run(make(), tmp_path)
    assert set(labels(j).values()) == {"absent", "not_reproduced"}
    for p in A.PLATS:
        assert has(j, "N-F", p) and has(j, "V-no", p) and has(j, "FU-moot", p)
    assert has(j, "G-D") and has(j, "X-4") and has(j, "R-moot") and has(j, "T-moot") and not has(j, "T-same")


def test_S14_drone_new_counts_but_N10_not_reproduced(tmp_path):
    k = failing(("amr-rendezvous-N10", "amr-rendezvous-N5", "amr-rendezvous-N20", "drone-rendezvous-N5", "drone-rendezvous-N20"))
    j = run(make(k), tmp_path)
    assert has(j, "N-A", "amr") and has(j, "N-A", "drone") and has(j, "V-no", "drone") and has(j, "V-ok", "amr")


# --------------------------------------------------------------------------- labels, guards, replication
def test_family_has_six_cells_and_N10_is_outside_it(tmp_path):
    j = run(make(failing(A.ALL_CELLS)), tmp_path)
    prim = j["confirmatory"]["primary_below_083"]
    assert [r["cell"] for r in prim] == list(A.FAMILY) and j["confirmatory"]["family_size"] == 6
    assert {r["cell"] for r in j["replication_N10"]["primary_below_083"]} == set(N10)
    assert all("p_holm" in r for r in prim) and all("p_holm" not in r for r in j["replication_N10"]["primary_below_083"])
    adj, _ = A8.holm([r["p_raw"] for r in prim])
    assert [r["p_holm"] for r in prim] == pytest.approx(adj)


def test_family_uses_the_e8_mcnemar_and_holm():
    assert A.A8 is A8 and A8.mcnemar_one_sided(5, 0) == 0.03125


def test_holm_family_stays_six_even_with_uninformative_cells():
    rs = [dict(cell=c, p_raw=0.008, informative=(i != 0), delta=0.4) for i, c in enumerate(A.FAMILY)]
    A.label_family(rs)
    # the uninformative cell enters with p = 1, so the 5 others are adjusted as members of a family of 6:
    # smallest adjusted p = 6 * 0.008 = 0.048 (a family of 5 would give 0.040)
    assert rs[0]["label"] == "uninformative" and rs[0]["p_family"] == 1.0
    assert all(r["p_holm"] == pytest.approx(0.048) and r["label"] == "appears" for r in rs[1:])
    tight = [dict(cell=c, p_raw=0.0085, informative=(i != 0), delta=0.1) for i, c in enumerate(A.FAMILY)]
    A.label_family(tight)  # 6 * 0.0085 = 0.051 > 0.05: with the family kept at 6 nothing passes (a family of 5 would pass: 0.0425)
    assert all(r["p_holm"] == pytest.approx(0.051) and r["label"] == "absent" for r in tight[1:])


def test_undecided_label_is_mathematically_impossible_with_100_pairs():
    worst = 0.0
    for c in range(0, 71):
        for b in range(c + 30, 101 - c):  # b - c >= 30, b + c <= 100
            worst = max(worst, A8.mcnemar_one_sided(b, c))
    assert worst == pytest.approx(0.001759, abs=2e-6)
    assert worst * 6 < 0.05  # even with the largest Holm factor of the 6-item family
    rs = [dict(cell=c, p_raw=0.5, informative=True, delta=0.4) for c in A.FAMILY]  # an impossible input is an error
    with pytest.raises(RuntimeError, match="impossible"):
        A.label_family(rs)


def test_saturation_boundary_is_point_five(tmp_path):
    cell = "drone-lattice-N10"
    j = run(make({(cell, "M0"): 50, (cell, "M5"): 100}), tmp_path)  # 0.50 is not > 0.50
    assert next(r for r in j["confirmatory"]["primary_below_083"] if r["cell"] == cell)["informative"]
    j = run(make({(cell, "M0"): 51, (cell, "M5"): 100}), tmp_path)
    r = next(r for r in j["confirmatory"]["primary_below_083"] if r["cell"] == cell)
    assert r["label"] == "uninformative" and r["p_family"] == 1.0 and "saturated" in r["uninformative_reasons"][0]


def test_not_crowded_is_uninformative_boundary_point_eight(tmp_path):
    cell = "amr-rendezvous-N20"
    j = run(make(failing([cell], 80), crowd={(cell, "M0"): 0.79}), tmp_path)
    r = next(r for r in j["confirmatory"]["primary_below_083"] if r["cell"] == cell)
    assert r["label"] == "uninformative" and "pressed together" in r["uninformative_reasons"][0]
    j = run(make(failing([cell], 80), crowd={(cell, "M0"): 0.80}), tmp_path)
    assert next(r for r in j["confirmatory"]["primary_below_083"] if r["cell"] == cell)["informative"]


def test_reach_no_longer_matters(tmp_path):
    df = make(failing(A.ALL_CELLS))
    df["reach"] = False  # the old guard would call every cell stuck
    j = run(df, tmp_path)
    assert set(labels(j).values()) == {"appears", "reproduced"}


def test_replication_check_rule(tmp_path):
    cell = "amr-rendezvous-N10"
    ok = run(make({(cell, "M0"): 5, (cell, "M5"): 35}), tmp_path)  # delta .30, b = 30 -> p tiny
    assert labels(ok)[cell] == "reproduced"
    no = run(make({(cell, "M0"): 5, (cell, "M5"): 34}), tmp_path)  # delta .29
    assert labels(no)[cell] == "not_reproduced"
    unadjusted = [r for r in ok["replication_N10"]["primary_below_083"] if r["cell"] == cell][0]
    assert unadjusted["p_raw"] <= A.REPRO_ALPHA and "p_holm" not in unadjusted


def test_interval_outputs_are_present_and_sane(tmp_path):
    j = run(make(failing(A.ALL_CELLS)), tmp_path)
    r = next(r for r in j["confirmatory"]["primary_below_083"] if r["cell"] == "amr-lattice-N10")
    lo, hi = r["delta_interval95_paired_wald"]
    assert lo < r["delta"] < hi and 0 < r["m0_wilson95"][0] < r["m0_rate"] < r["m0_wilson95"][1]
    assert r["delta_in_sensitive_band"] is False  # 0.55
    a = A.wilson(50, 100)
    assert a[0] == pytest.approx(0.4038, abs=1e-3) and a[1] == pytest.approx(0.5962, abs=1e-3)


# ---------------------------------------------------------------------------------------- repairs / ruler
def test_repair_status_is_relative_to_M0():
    assert A.repair_status(0.45, 0.45, 0.85) == "eliminates"
    assert A.repair_status(0.50, 0.45, 0.85) == "eliminates"  # M0 + 0.05
    assert A.repair_status(0.51, 0.45, 0.85) == "reduces"
    assert A.repair_status(0.65, 0.45, 0.85) == "reduces"  # M0 + 0.5 (M5 - M0)
    assert A.repair_status(0.66, 0.45, 0.85) == "no_fix"
    assert A.repair_status(0.05, 0.0, 0.6) == "eliminates"


def test_repairs_do_not_apply_where_nothing_failed(tmp_path):
    j = run(make(), tmp_path)
    assert all(not r["applies"] and r["M5A"]["status"] == "n/a" for r in j["repairs"].values())


def test_R_codes(tmp_path):
    cell = "amr-rendezvous-N10"
    k = failing([cell])
    k[(cell, "M5A")], k[(cell, "M5C")] = 5, 30
    j = run(make(k), tmp_path)
    assert j["repairs"][cell]["M5A"]["status"] == "eliminates" and j["repairs"][cell]["M5C"]["status"] == "reduces" and has(j, "R-part")
    assert has(run(make(failing([cell])), tmp_path), "R-all")


def test_T_codes(tmp_path):
    amr_only = make(failing(("amr-rendezvous-N10",)))
    j = run(amr_only, tmp_path)
    assert has(j, "T-same-amr") and "0.001 m" in text(j, "T-same-amr") and not has(j, "T-same")
    both = make(failing(N10))
    assert has(run(both, tmp_path), "T-same")
    df = make(failing(N10), body={("drone-rendezvous-N10", "M5"): 2, ("drone-rendezvous-N10", "M0"): 5})
    j = run(df, tmp_path)
    assert j["ruler_check"]["drone-rendezvous-N10"]["primary"] == "reproduced" and j["ruler_check"]["drone-rendezvous-N10"]["secondary"] == "not_reproduced"
    assert has(j, "T-diff") and "drone-rendezvous-N10" in text(j, "T-diff")
    assert has(run(make(), tmp_path), "T-moot")


# ------------------------------------------------------------------------------------------- Part F classes
def f_set(u=None, s=None, c=None, l=None, plat_cells=N10, into=None):
    k = failing(N10, into=into)
    for cell in plat_cells:
        for arm, v in zip(A.FU_ARMS, u or [5, 5, 5]):
            k[(cell, arm)] = v
        for arm, v in zip(A.FS_ARMS, s or [5, 5, 5, 5]):
            k[(cell, arm)] = v
        for arm, v in zip(A.FL_ARMS, l or [5, 5, 5, 5]):
            k[(cell, arm)] = v
        for arm, v in zip(A.FC_ARMS, c or [2, 2]):
            k[(cell, arm)] = v
    return k


def test_FU_codes(tmp_path):
    assert has(run(make(f_set(u=[60, 60, 60])), tmp_path), "FU-all", "amr")
    assert has(run(make(f_set(u=[5, 5, 60])), tmp_path), "FU-some", "amr")
    j = run(make(f_set(u=[5, 20, 5])), tmp_path)  # +0.15: partial, none fails
    assert has(j, "FU-part", "amr") and "0.50 倍 d_safe（0.65 m）：部分" in text(j, "FU-part", "amr")
    assert "未達失效門檻" in text(j, "FU-part", "amr") and "不失效" not in text(j, "FU-part", "amr")
    assert has(run(make(f_set(u=[5, 8, 10])), tmp_path), "FU-none")  # exactly +0.05 is no detectable difference
    t = text(run(make(f_set()), tmp_path), "FU-none", "amr")
    assert "沒有可偵測的差" in t and "不寫機制結論" in t and "沒有等級進度崩" in t


def test_FS_and_FL_codes_and_levels_text(tmp_path):
    assert has(run(make(f_set(s=[60] * 4)), tmp_path), "FS-up", "amr")  # all four failing is the "up" pattern too
    j = run(make(f_set(s=[5, 5, 60, 60])), tmp_path)
    p = j["part_f"]["amr"]
    assert p["fs_code"] == "FS-up" and "1.50 倍 d_safe（1.95 m）：失效" in text(j, "FS-up", "amr")
    assert "0.70 倍 d_safe（0.91 m）：沒有可偵測的差" in p["levels_S"]
    assert has(run(make(f_set(s=[60, 5, 5, 60])), tmp_path), "FS-mix", "amr")
    assert has(run(make(f_set(s=[5, 5, 5, 60])), tmp_path), "FS-up", "amr")
    j = run(make(f_set(s=[5, 5, 20, 5])), tmp_path)
    assert has(j, "FS-part", "amr") and has(j, "Y-undecided", "amr")
    assert has(run(make(f_set()), tmp_path), "FS-none", "amr")
    for pat, code in (([60] * 4, "FL-up"), ([5, 60, 5, 60], "FL-mix"), ([5, 5, 5, 20], "FL-part"), ([5] * 4, "FL-none")):
        j = run(make(f_set(l=pat)), tmp_path)
        assert has(j, code, "amr") and "t = 8.0 秒起 0.8 秒" in text(j, code, "amr"), pat


def test_progress_collapse_flag_and_end_distance_are_reported(tmp_path):
    cell = "amr-rendezvous-N10"
    j = run(make(f_set(), prog={(cell, "U100"): 0.2, (cell, "S250"): 0.9}), tmp_path)
    arms = {a["arm"]: a for a in j["part_f"]["amr"]["arms"]}
    assert arms["U100"]["progress_collapse"] and not arms["S250"]["progress_collapse"] and not arms["U25"]["progress_collapse"]
    assert "進度崩" in j["part_f"]["amr"]["levels_U"] and arms["U100"]["median_max_dist_end_over_dsafe"] == 3.0
    assert "mcnemar_M5_worse_than_arm_p_raw_descriptive" in arms["U25"] and "mcnemar_vs_M0_p_raw_descriptive" in arms["U25"]
    assert not any("cap_helps" in key for key in arms["U25"])


def test_F_is_moot_when_N10_is_not_reproduced(tmp_path):
    j = run(make({("drone-rendezvous-N10", "U50"): 90}), tmp_path)
    p = j["part_f"]["drone"]
    assert (p["fu_code"], p["fs_code"], p["fl_code"], p["fc_code"], p["y_code"]) == ("FU-moot", "FS-moot", "FL-moot", "FC-moot", "Y-moot")


@pytest.mark.parametrize("caps,code", [([2, 2], "FC-elim"), ([5, 5], "FC-elim"), ([20, 5], "FC-part"), ([40, 40], "FC-none")])
def test_cap_codes(tmp_path, caps, code):
    j = run(make(f_set(c=caps)), tmp_path)
    assert j["part_f"]["amr"]["fc_code"] == code  # M0 5, M5 60: eliminates <= .10, reduces <= .325


UP, NONE = [5, 5, 60, 70], [5] * 4


@pytest.mark.parametrize("s,l,c,y", [(NONE, UP, [2, 2], "Y-late"), (NONE, UP, [40, 40], "Y-late"), (UP, UP, [2, 2], "Y-size"),
                                     ([60] * 4, [60] * 4, [40, 40], "Y-size"), (NONE, NONE, [2, 2], "Y-notenough"),
                                     (NONE, NONE, [40, 40], "Y-notenough"), (UP, NONE, [2, 2], "Y-undecided"),
                                     ([60, 5, 60, 5], UP, [2, 2], "Y-undecided"), (NONE, [5, 5, 5, 20], [2, 2], "Y-undecided"),
                                     ([5, 5, 20, 5], UP, [2, 2], "Y-undecided"), (NONE, [60, 5, 5, 5], [2, 2], "Y-undecided")])
def test_Y_code_table(tmp_path, s, l, c, y):
    assert run(make(f_set(s=s, l=l, c=c)), tmp_path)["part_f"]["amr"]["y_code"] == y


# ------------------------------------------- conditions of the table vs the code, restated independently
LAB = ("appears", "weaker", "absent", "uninformative")
N_PRED = {"N-U": lambda a, b: "uninformative" in (a, b),
          "N-A": lambda a, b: "uninformative" not in (a, b) and a == b == "appears",
          "N-B": lambda a, b: "uninformative" not in (a, b) and b == "appears" and a != "appears",
          "N-C": lambda a, b: "uninformative" not in (a, b) and a == "appears" and b != "appears",
          "N-F": lambda a, b: "uninformative" not in (a, b) and "appears" not in (a, b)}


def test_N_rows_partition_all_16_label_pairs():
    for a, b in itertools.product(LAB, LAB):
        hits = [c for c, f in N_PRED.items() if f(a, b)]
        assert hits == [A.n_code(a, b)], (a, b, hits)


G_PRED = {"G-A": lambda ls: all(l == "appears" for l in ls),
          "G-B": lambda ls: sum(l == "appears" for l in ls) == 1,
          "G-U": lambda ls: "appears" not in ls and "uninformative" in ls,
          "G-C": lambda ls: "appears" not in ls and "uninformative" not in ls and "weaker" in ls,
          "G-D": lambda ls: all(l == "absent" for l in ls)}


def test_G_rows_partition_all_16_label_pairs():
    for ls in itertools.product(LAB, LAB):
        hits = [c for c, f in G_PRED.items() if f(list(ls))]
        assert hits == [A.g_code(dict(zip(A.PLATS, ls)))], (ls, hits)


def test_X_rows_partition_all_cases():
    for any_n, ga, gb, allabs in itertools.product((False, True), LAB, LAB, (False, True)):
        g = dict(zip(A.PLATS, (ga, gb)))
        g_any, g_both_abs = "appears" in g.values(), ga == gb == "absent"
        want = ("X-1" if any_n and g_any else "X-2" if any_n and g_both_abs else "X-5" if any_n else "X-3" if g_any
                else "X-4" if allabs else "X-6")
        assert A.x_code(any_n, g, allabs) == want
    # Part G without information, weaker, or not run never gives the "not any squeeze" sentence
    for ga, gb in itertools.product(("weaker", "uninformative"), LAB):
        assert A.x_code(True, dict(zip(A.PLATS, (ga, gb))), False) != "X-2"
        assert A.x_code(True, dict(zip(A.PLATS, (gb, ga))), False) != "X-2"


def test_R_and_T_codes_are_exclusive_and_total():
    def rep(statuses):
        return {f"c{i}": dict(applies=True, M5A=dict(status=s), M5C=dict(status="eliminates")) for i, s in enumerate(statuses)}
    assert A.r_code({})[0] == "R-moot" and A.r_code(rep(["eliminates"]))[0] == "R-all"
    assert A.r_code(rep(["eliminates", "reduces"]))[0] == "R-part" and A.r_code(rep(["reduces", "no_fix"]))[0] == "R-fail"
    assert A.t_code({})[0] == "T-moot" and A.t_code({"a-x": dict(applies=False, same_label=False)})[0] == "T-moot"


def test_every_code_in_the_table_is_reachable_by_the_partition_functions():
    reach = {A.n_code(a, b) for a, b in itertools.product(LAB, LAB)} | {A.g_code(dict(zip(A.PLATS, ls))) for ls in itertools.product(LAB, LAB)}
    reach |= {A.x_code(a, dict(zip(A.PLATS, (b, c))), d) for a, b, c, d in itertools.product((False, True), LAB, LAB, (False, True))}
    assert {c for c in A.CONCLUSIONS if c[:2] in ("N-", "G-", "X-") and c != "X-rep"} <= reach


# ----------------------------------------------------------------------------------------------- validity
def bad_case(tmp_path, mutate, fragment, **kw):
    df = mutate(make())
    j = run(df, tmp_path, **kw)
    assert not j["validity"]["valid"] and not j["judgement_valid"]
    assert any(fragment in p for p in j["validity"]["problems"]), j["validity"]["problems"]
    assert "confirmatory" not in j  # no judgement is made
    return j


def test_missing_row_invalidates(tmp_path):
    bad_case(tmp_path, lambda d: d.drop(d.index[1234]), "missing")


def test_duplicate_row_invalidates(tmp_path):
    bad_case(tmp_path, lambda d: pd.concat([d, d.iloc[[7]]], ignore_index=True), "share a (cell, arm, seed) key")


def test_a_duplicate_that_keeps_the_row_count_still_invalidates(tmp_path):
    def swap(d):
        d = d.copy()
        d.iloc[10] = d.iloc[11]
        return d
    j = bad_case(tmp_path, swap, "share a (cell, arm, seed) key")
    assert any("missing" in p for p in j["validity"]["problems"])


def test_seed_outside_range_invalidates(tmp_path):
    def shift(d):
        d = d.copy()
        d.loc[d.seed == 100099, "seed"] = 100100
        return d
    bad_case(tmp_path, shift, "seeds are not exactly")


@pytest.mark.parametrize("col,val", [("code_sha", "e" * 64), ("scipy", "1.0"), ("quadprog", "0.1.12"), ("qpsolvers", "4.0"),
                                     ("python", "3.11"), ("numpy", "2.5.4"), ("solver", "osqp")])
def test_mixed_single_valued_columns_invalidate(tmp_path, col, val):
    df = make()
    df.loc[df.index[100], col] = val
    j = run(df, tmp_path)
    assert not j["judgement_valid"]
    assert any(f"column {col} has 2 different values" in p for p in j["validity"]["problems"]), j["validity"]["problems"]


def test_git_and_git_head_are_recorded_not_required_single(tmp_path):
    df = make()
    df.loc[df.index[:1000], "git"] = "other-dirty"
    df.loc[df.index[:1000], "git_head"] = "f" * 40
    j = run(df, tmp_path)
    assert j["judgement_valid"], j["validity"]["problems"]  # a restart after an unrelated commit must not void the batch
    assert j["validity"]["provenance"]["git_head"] == sorted({"a" * 40, "f" * 40})


def test_dirty_unknown_and_wrong_solver_invalidate(tmp_path):
    bad_case(tmp_path, lambda d: d.assign(code_dirty=True), "uncommitted")
    bad_case(tmp_path, lambda d: d.assign(solver="osqp"), "not quadprog")
    bad_case(tmp_path, lambda d: d.assign(quadprog="unknown"), "unknown")


def test_the_frozen_files_must_still_be_the_ones_the_run_used(tmp_path):
    df = make()
    # rows recorded the hashes of the plan, frozen file and analysis code at run time; here the files changed afterwards
    j = run(df.assign(plan_sha="0" * 64, frozen_sha="1" * 64, analysis_sha="2" * 64), tmp_path, set_hashes=False)
    probs = " ".join(j["validity"]["problems"])
    assert not j["judgement_valid"] and "plan_sha" in probs and "frozen_sha" in probs and "analysis_sha" in probs
    assert "confirmatory" not in j


def test_editing_the_plan_after_the_run_invalidates(tmp_path):
    j = run(make(), tmp_path)
    assert j["judgement_valid"]
    (tmp_path / "e9-plan.md").write_text("the plan, edited after the data")
    j2 = again(tmp_path)
    assert not j2["judgement_valid"] and any("plan_sha" in p and "changed after the run started" in p for p in j2["validity"]["problems"])


def test_editing_the_analysis_thresholds_after_the_run_invalidates(tmp_path, monkeypatch):
    j = run(make(), tmp_path)
    assert j["judgement_valid"]
    monkeypatch.setattr(A, "analysis_sha", lambda: "9" * 64)  # what a hand-edited e9_analyze.py would hash to
    j2 = again(tmp_path)
    assert not j2["judgement_valid"] and any("analysis_sha" in p for p in j2["validity"]["problems"])


def test_judgement_records_the_hashes_and_head(tmp_path):
    j = run(make(), tmp_path)
    assert set(j["hashes_now"]) == {"plan_sha", "frozen_sha", "analysis_sha"} and "git_head_now" in j


def test_nan_and_inconsistent_flags_invalidate(tmp_path):
    def nan(d):
        d = d.copy()
        d.loc[d.index[5], "min_dist"] = np.nan
        return d
    bad_case(tmp_path, nan, "NaN/inf")

    def flip(d):
        d = d.copy()
        d.loc[d.index[5], "below_083"] = not d.loc[d.index[5], "below_083"]
        return d
    bad_case(tmp_path, flip, "does not equal")

    def crowd(d):
        d = d.copy()
        d.loc[d.index[5], "crowded_end"] = not d.loc[d.index[5], "crowded_end"]
        return d
    bad_case(tmp_path, crowd, "crowded_end does not equal")


def test_mislabelled_arm_or_cell_invalidates(tmp_path):
    def wrong(d):
        d = d.copy()
        d.loc[(d.cell == "amr-rendezvous-N10") & (d.arm == "S100"), "extra_m"] = 1.2
        return d
    bad_case(tmp_path, wrong, "extra_m")

    def wrong_n(d):
        d = d.copy()
        d.loc[d.cell == "amr-rendezvous-N20", "n"] = 10
        return d
    bad_case(tmp_path, wrong_n, "platform/scenario/n")

    def base_with_extra(d):
        d = d.copy()
        d.loc[(d.cell == "amr-rendezvous-N10") & (d.arm == "M0"), "extra_m"] = 0.3
        return d
    bad_case(tmp_path, base_with_extra, "base arm has an extra distance")


def test_missing_column_invalidates(tmp_path):
    j = run(make().drop(columns=["numpy"]), tmp_path)
    assert not j["judgement_valid"] and "missing columns" in j["validity"]["problems"][0]


def test_main_writes_json_and_exit_codes(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(A, "git_problems", lambda manifest: [])  # no tag in a scratch directory (tested on its own below)
    monkeypatch.setattr(A, "MANIFEST", tmp_path / "e9-manifest.json")
    run(make(failing(A.ALL_CELLS)), tmp_path)
    args = [str(tmp_path), str(tmp_path / "e9-frozen.json")]
    # main() uses the real plan file for the hash check, so the synthetic rows must carry its hash
    df = make(failing(A.ALL_CELLS)).assign(plan_sha=A.file_sha(PLAN), frozen_sha=A.file_sha(tmp_path / "e9-frozen.json"),
                                          analysis_sha=A.analysis_sha())
    (tmp_path / "l0_runs.csv").write_text(df.to_csv(index=False))
    (tmp_path / "e9-manifest.json").write_text(json.dumps(dict(sha256=A8.sha256(tmp_path / "l0_runs.csv"), rows=len(df))))
    assert A.main(args) == 0
    j = json.loads((tmp_path / "judgement.json").read_text())
    assert j["judgement_valid"] and len(j["conclusions"]) > 5 and len(j["confirmatory"]["primary_below_083"]) == 6
    assert "Conclusions" in capsys.readouterr().out
    (tmp_path / "l0_runs.csv").write_text(df.drop(index=3).to_csv(index=False))
    assert A.main(args) == 2  # missing row, and the CSV no longer matches the manifest
    assert json.loads((tmp_path / "judgement.json").read_text())["judgement_valid"] is False


# ------------------------------------------------------------------------------------------ step 0 in the analysis
def test_missing_frozen_file_invalidates(tmp_path):
    (tmp_path / "l0_runs.csv").write_text(make().assign(plan_sha="p", frozen_sha="f", analysis_sha="a").to_csv(index=False))
    j = A.analyze(tmp_path, tmp_path / "nope.json", tmp_path / "plan.md", tmp_path / "nope-manifest.json", git_checks=False)
    assert not j["judgement_valid"] and any("step 0 was not done" in p for p in j["validity"]["problems"])


def test_frozen_kappa_must_match_the_rule_for_the_stored_pilot(tmp_path):
    j = run(make(), tmp_path, kappa=0.8, pilot=PILOT_09)  # rule would give 0.9
    assert not j["judgement_valid"] and any("not what the rule gives" in p for p in j["validity"]["problems"])


def test_lattice_rows_must_carry_the_frozen_kappa(tmp_path):
    j = run(make(kappa=0.9), tmp_path, kappa=0.8)
    assert not j["judgement_valid"] and any("lattice rows were run with kappa" in p for p in j["validity"]["problems"])
    j = run(make(kappa=0.9), tmp_path, kappa=0.9)
    assert j["judgement_valid"] and j["lattice_kappa"] == 0.9


def test_no_kappa_means_no_part_g_5000_rows_and_g_is_uninformative(tmp_path):
    df = make(failing(N10 + NEW), g=False)
    assert len(df) == 5000
    j = run(df, tmp_path, kappa=None)
    assert j["judgement_valid"] and j["lattice_kappa"] is None
    prim = {r["cell"]: r for r in j["confirmatory"]["primary_below_083"]}
    assert len(prim) == 6
    for c in A.G_CELLS:
        assert prim[c]["label"] == "uninformative" and prim[c]["p_family"] == 1.0 and prim[c]["p_raw"] == 1.0
        assert "Part G was not run" in prim[c]["uninformative_reasons"][0]
    assert has(j, "G-U") and has(j, "X-5") and has(j, "N-A", "amr") and not has(j, "X-2")
    assert all(r["cell"] not in A.G_CELLS for r in j["cell_table"])


def test_no_kappa_but_lattice_rows_present_is_invalid(tmp_path):
    assert not run(make(), tmp_path, kappa=None)["judgement_valid"]


def test_part_g_rows_missing_while_kappa_is_set_is_invalid(tmp_path):
    j = run(make(g=False), tmp_path, kappa=0.8)
    assert not j["judgement_valid"] and any("missing" in p for p in j["validity"]["problems"])


# ----------------------------------------------------------------------- agreement with the runner and the plan
def pilot_cases():
    yield {0.8: pil(0.9, 0.2)}
    yield {0.8: pil(0.7, 0.2), 0.9: pil(0.8, 0.35)}
    yield {k: pil(0.1, 0.9) for k in A.PILOT_KAPPAS}
    yield {0.8: pil(0.9, 0.36), 0.9: pil(0.9, 0.36), 1.0: pil(0.85, 0.35)}


def test_constants_agree_with_the_runner():
    assert A.SEEDS == E9.real_seeds() and A.N_ROWS == len(E9.plan(E9.real_seeds()))
    assert A.N_ROWS_NO_G == len(E9.plan(E9.real_seeds(), include_g=False)) == 5000
    assert (A.PILOT_KAPPAS, A.PILOT_CROWDED_MIN, A.PILOT_BELOW_MAX) == (E9.PILOT_KAPPAS, E9.PILOT_CROWDED_MIN, E9.PILOT_BELOW_MAX)
    assert A.GAP_PAIR == E9.GAP_PAIR and A.BELOW == E9.BELOW_FRAC
    assert set(A.G_CELLS) == set(E9.PART_G_CELLS) and set(A.ALL_CELLS) == set(E9.CELLS9)
    assert set(A.FAMILY) | set(A.REPRO_CELLS) == set(E9.CELLS9) - set(E9.PART_G_CELLS) | set(A.G_CELLS) and len(A.FAMILY) == 6
    assert A.F_CELLS == E9.PART_F_CELLS and A.BASE_ARMS == E9.BASE_ARMS
    assert (A.FU_ARMS, A.FS_ARMS, A.FL_ARMS, A.FC_ARMS) == (E9.FU_ARMS, E9.FS_ARMS, E9.FL_ARMS, E9.FC_ARMS)
    assert (A.FU_MULT, A.FS_MULT, A.FL_MULT, A.FC_MULT) == (E9.FU_MULT, E9.FS_MULT, E9.FL_MULT, E9.FC_MULT)
    assert A.F_ARMS == E9.F_ARMS and A.FL_T_ON == E9.FL_T_ON == 8.0
    assert A.FREEZE_TAG == E9.FREEZE_TAG and A.MANIFEST == E9.MANIFEST
    assert A.D_SAFE == {p: PLATFORMS[p]["d_safe"] for p in A.PLATS}
    for c in A.ALL_CELLS:
        assert set(A.arms_of(c)) == set(E9.arms_of_cell(c))
    for arm in A.F_ARMS:
        for p in A.PLATS:
            assert A.extra_m(arm, p) == E9.arm_extra_m(arm, p)
    for pilot in pilot_cases():
        assert A.select_kappa(pilot) == E9.select_kappa(pilot)
    assert A.analysis_sha() == E9.analysis_sha()


def test_needed_columns_are_all_written_by_the_runner(monkeypatch):
    """Every column the analysis needs is a key of a row built by l0_task (so a rename in one file is caught)."""
    import dataclasses

    import e5_run as R5
    real = R5.make_scenario
    monkeypatch.setattr(R5, "make_scenario", lambda *a, **k: dataclasses.replace(real(*a, **k), duration=1.0))
    row = E9.l0_task(("amr-rendezvous-N5", "M5", 97000))
    row.update(E9.provenance())
    missing = [c for c in A.NEEDED_COLS if c not in row]
    assert not missing, missing


def section(text, number):
    """The text of plan section `number` ('5.3', '2.3.1', '10')."""
    m = re.search(rf"^#+ {re.escape(number)} .*?(?=^#+ \d|\Z)", text, re.S | re.M)
    assert m, number
    return m.group(0)


def test_every_conclusion_code_condition_and_sentence_is_in_the_plan_table():
    text = PLAN.read_text()
    table = section(text, "7")
    for code, (cond, sentence) in A.CONCLUSIONS.items():
        row = next((line for line in table.splitlines() if line.startswith(f"| `{code}` |")), None)
        assert row is not None, code
        cells = [c.strip() for c in row.strip("|").split(" | ")]
        assert cells[1] == cond, f"condition of {code} differs from the plan"
        assert cells[2] == sentence, f"sentence of {code} differs from the plan"
    assert f"合計 {len(A.CONCLUSIONS)} 列" in table


def test_the_plan_states_each_registered_number_in_its_own_section():
    t = PLAN.read_text()
    assert "100000–100099" in section(t, "2.1") and "99029" in section(t, "2.1")
    s51 = section(t, "5.1")
    assert "0.80" in s51 and "0.50" in s51 and "家族大小固定為 6" in s51
    s53 = section(t, "5.3")
    assert "0.30" in s53 and "0.001759" in s53 and "未定" in s53
    s54 = section(t, "5.4")
    assert "r0 + 0.05" in s54 and "0.5 ×（r5 − r0）" in s54
    s55 = section(t, "5.5")
    assert "0.05" in s55 and "0.30" in s55 and "P ≥ 0.5" in s55 and "0.5 × M0" in s55
    s02 = section(t, "2.3.1")
    for x in ("97000–97029", "0.8、0.9、1.0", "≥ 0.8", "≤ 0.35", "crowded_end", "docs/e9-frozen.json", "只跑 **M0**"):
        assert x in s02, x
    s2 = section(t, "2.4")
    for a in ("U25", "S250", "L250", "CAP92", "0.207692", "0.276923", "0.91", "3.25", "8.0", "0.8 秒", "E8 Part D"):
        assert a in s2, a
    s6 = section(t, "6")
    for x in ("code_sha", "plan_sha", "frozen_sha", "analysis_sha", "5800", "5000", "git_head", "只記錄", "e9-manifest.json",
              "e9-frozen"):
        assert x in s6, x
    s8 = section(t, "8")
    for x in ("MemoryMax=4G", "8 GB", "12", "3.26", "11.7", "E8", "E6", "900 秒", "5 個種子", "5800"):
        assert x in s8, x
    s10 = section(t, "10")
    assert "已由作者決定" in s10 and all(f"U{i}" in s10 for i in range(1, 8))
    s3 = section(t, "3")
    assert "93000、93001" in s3 and "預測" in s3 and "97000–97029" in s3 and "不會看到 M5" in s3 and "N = 3、4、5" in s3
    s9 = section(t, "9")
    assert "分不開「突然」" in s9 and "不是獨立的擠壓幾何" in s9
    assert "第 0 步" in section(t, "11")
    s23 = section(t, "2.3")
    assert "single_through" in s23 and "R4" in s23 and "設計者列的" in s23


def test_plan_has_no_leftover_old_design():
    t = PLAN.read_text()
    for old in ("M5cap03", "M5cap04", "完成率崩", "家族固定為 8", "Holm 4 項", "reach` 完成率守衛 ≥", "FIXED_ARMS", "Y-star",
                "Y-latepart", "Y-neither", "FS-all", "乘 1.5", "信心低"):
        assert old not in t, old



# ===================================================================================== Part F rules, pure functions
def test_f_class_noise_gate_boundaries():
    assert A.f_class(0.30, 1.0) == "fails"  # d >= 0.30 fails whatever p (with 100 pairs p is tiny anyway)
    assert A.f_class(0.29, 0.001) == "partial" and A.f_class(0.29, 0.05) == "nodiff"  # p must be < 0.05
    assert A.f_class(0.051, 0.049) == "partial" and A.f_class(0.05, 0.0) == "nodiff"  # d must be > 0.05
    assert A.f_class(-0.2, 0.0) == "nodiff"


def _lv(classes, collapse=()):
    return [dict(arm=f"x{i}", **{"class": c}, progress_collapse=i in collapse) for i, c in enumerate(classes)]


def test_f_category_patterns():
    F, P, O = "fails", "partial", "nodiff"
    assert A.f_category(_lv([O, O, F, F])) == "up" and A.f_category(_lv([F] * 4)) == "up" and A.f_category(_lv([P, O, O, F])) == "up"
    assert A.f_category(_lv([F, O, F, O])) == "mix" and A.f_category(_lv([F, O, O, O])) == "mix"
    assert A.f_category(_lv([O, P, O, O])) == "part" and A.f_category(_lv([O, P, O, O], collapse=(3,))) == "part"
    assert A.f_category(_lv([O] * 4, collapse=(3,))) == "collapse" and A.f_category(_lv([O] * 4)) == "none"
    assert A.f_category(_lv([O, O, F, F], collapse=(3,))) == "up"  # a collapse does not undo a failure


CATS = ("up", "mix", "part", "collapse", "none")
# The Y conditions of the plan, restated independently of e9_analyze.y_code
Y_PRED = {
    "Y-moot": lambda pr, t, fs, fl: not pr,
    "Y-late": lambda pr, t, fs, fl: pr and t and fl == "up" and fs == "none",
    "Y-size": lambda pr, t, fs, fl: pr and t and fl == "up" and fs == "up",
    "Y-notenough": lambda pr, t, fs, fl: pr and t and fl == "none" and fs == "none",
    "Y-undecided": lambda pr, t, fs, fl: pr and not (t and ((fl == "up" and fs in ("none", "up")) or (fl == fs == "none"))),
}


def test_Y_rows_partition_every_combination_and_ignore_the_caps():
    for pr, t, fs, fl in itertools.product((False, True), (False, True), CATS, CATS):
        hits = [c for c, f in Y_PRED.items() if f(pr, t, fs, fl)]
        assert hits == [A.y_code(pr, t, fs, fl)], (pr, t, fs, fl, hits)
    import inspect
    assert "fc" not in inspect.signature(A.y_code).parameters  # F-C never decides a Y row
    assert {A.y_code(*x) for x in itertools.product((False, True), (False, True), CATS, CATS)} == set(Y_PRED)
    assert {c for c in A.CONCLUSIONS if c.startswith("Y-")} == set(Y_PRED)


def test_arm_row_codes_partition():
    for cat in CATS:
        assert A.star_code("FS", True, cat) == {"up": "FS-up", "mix": "FS-mix", "part": "FS-part"}.get(cat, "FS-none")
        assert A.star_code("FL", False, cat) == "FL-moot"
    assert A.fu_code(True, "up", _lv(["fails"] * 3)) == "FU-all" and A.fu_code(True, "up", _lv(["nodiff", "fails", "fails"])) == "FU-some"
    assert A.fu_code(True, "collapse", _lv(["nodiff"] * 3, (2,))) == "FU-none" and A.fu_code(False, "none", []) == "FU-moot"


# ================================================================== the walk-through cases (review r2 + new arm)
def fk(s=None, l=None, u=None, c=None, plats=A.PLATS, base=None):
    """k with both N = 10 cells failing (unless base is given) and the Part F levels set for `plats`."""
    k = dict(base) if base is not None else failing(N10)
    for p in plats:
        cell = f"{p}-rendezvous-N10"
        for arms, vals in ((A.FS_ARMS, s), (A.FL_ARMS, l), (A.FU_ARMS, u), (A.FC_ARMS, c)):
            for arm, v in zip(arms, vals or ()):
                k[(cell, arm)] = v
    return k


LUP, SUP = [1, 1, 60, 70], [1, 1, 60, 70]
A10, D10 = "amr-rendezvous-N10", "drone-rendezvous-N10"


def _kw(k=None, **kw):
    return dict(make=dict(k=k, **kw), run={})


def C(name, desc, data, expect, absent=(), must=()):
    """A walk case: expect = [(code, scope or None)], absent = codes that must not appear, must = [(code, scope, text that
    must be in its sentence)]."""
    return dict(name=name, desc=desc, data=data, expect=list(expect), absent=list(absent), must=list(must))


both = [("V-ok", "amr"), ("V-ok", "drone")]
WALK = [
    C("W1", "只有 N=10 重現；六個新格都沒有；F-U、F-S、F-L 都和基本方法沒有可偵測的差；上限都消除", _kw(fk()),
      both + [("N-F", "amr"), ("N-F", "drone"), ("G-D", None), ("X-4", None), ("FU-none", "amr"), ("FS-none", "amr"),
              ("FL-none", "amr"), ("FC-elim", "amr"), ("Y-notenough", "amr"), ("Y-notenough", "drone"), ("R-all", None), ("T-same", None)]),
    C("W2", "倉儲車 N=5 較弱、N=20 飽和（基本方法 0.60）", _kw(fk(base={**failing(N10), ("amr-rendezvous-N5", "M5"): 20,
                                                          ("amr-rendezvous-N20", "M0"): 60, ("amr-rendezvous-N20", "M5"): 100})),
      [("N-U", "amr"), ("N-F", "drone"), ("G-D", None), ("X-6", None)], must=[("N-U", "amr", "N=5：較弱")]),
    C("W3", "第 0 步沒選出 κ（Part G 沒跑），兩機型 N=20 出現", dict(make=dict(k=failing(N10 + ("amr-rendezvous-N20", "drone-rendezvous-N20")), g=False),
                                                       run=dict(kappa=None)),
      [("N-B", "amr"), ("N-B", "drone"), ("G-U", None), ("X-5", None)], absent=["X-2"], must=[("G-U", None, "沒有跑")]),
    C("W4", "什麼都沒有，N=10 也沒重現（兩機型）", _kw(None),
      [("V-no", "amr"), ("V-no", "drone"), ("G-D", None), ("X-4", None), ("Y-moot", "amr"), ("FL-moot", "drone"), ("R-moot", None), ("T-moot", None)],
      must=[("X-4", None, "以下只當描述")]),
    C("W5", "倉儲車全部出現，無人機全部沒有（無人機 N=10 也沒重現）",
      _kw(failing(tuple(c for c in A.ALL_CELLS if c.startswith("amr")))),
      [("N-A", "amr"), ("N-F", "drone"), ("V-ok", "amr"), ("V-no", "drone"), ("G-B", None), ("X-1", None), ("T-same-amr", None)],
      must=[("N-A", "amr", "小型無人機大小十台的結果沒有重現，以下只當描述")]),
    C("W6", "倉儲車 N=5、N=20 出現，但倉儲車 N=10 沒重現", _kw(failing((D10, "amr-rendezvous-N5", "amr-rendezvous-N20"))),
      [("N-A", "amr"), ("V-no", "amr"), ("V-ok", "drone"), ("X-2", None)], must=[("N-A", "amr", "以下只當描述")]),
    C("W7", "F-S 不單調（0.7、1.5 倍失效，1.0、2.5 倍沒有）", _kw(fk(s=[60, 1, 60, 1])),
      both + [("FS-mix", "amr"), ("FL-none", "amr"), ("Y-undecided", "amr")]),
    C("W8", "F-S 只有 2.5 倍「部分」（差 +0.20），兩個上限都沒修好", _kw(fk(s=[1, 1, 1, 25], c=[40, 40])),
      both + [("FS-part", "amr"), ("FC-none", "amr"), ("Y-undecided", "amr")], must=[("FS-part", "amr", "未達失效門檻")]),
    C("W9", "F-L 1.5、2.5 倍失效、F-S 沒有差；上限一個減輕、一個沒修好", _kw(fk(l=LUP, c=[20, 40])),
      both + [("FL-up", "amr"), ("FS-none", "amr"), ("FC-part", "amr"), ("Y-late", "amr")], must=[("Y-late", "amr", "FC-part")]),
    C("W10", "F-L 上段失效、F-S 沒有差，但 F-S 2.5 倍進度崩", dict(make=dict(k=fk(l=LUP), prog={(A10, "S250"): 0.2}), run={}),
      both + [("FS-none", "amr"), ("Y-undecided", "amr"), ("Y-late", "drone")], must=[("FS-none", "amr", "2.50 倍 進度崩")]),
    C("W11", "F-L 上段失效、F-S 沒有差；倉儲車上限消除、無人機上限沒修好",
      _kw(fk(l=LUP, c=[2, 2], plats=("amr",), base=fk(l=LUP, c=[40, 40], plats=("drone",)))),
      both + [("FC-elim", "amr"), ("FC-none", "drone"), ("Y-late", "amr"), ("Y-late", "drone")],
      must=[("FC-none", "drone", "E8 沒有無人機的上限資料"), ("FC-elim", "amr", "E8 在倉儲車")]),
    C("W12", "倉儲車 N=20 出現、N=5 較弱", _kw({**failing(N10 + ("amr-rendezvous-N20",)), ("amr-rendezvous-N5", "M5"): 20}),
      both + [("N-B", "amr"), ("X-2", None)], must=[("N-B", "amr", "N=5：較弱")]),
    C("W13", "倉儲車緊隊形出現、無人機緊隊形沒擠起來、倉儲車 N=5 較弱",
      dict(make=dict(k={**failing(N10 + ("amr-lattice-N10",)), ("amr-rendezvous-N5", "M5"): 20}, crowd={("drone-lattice-N10", "M0"): 0.3}), run={}),
      both + [("N-F", "amr"), ("G-B", None), ("X-3", None)], must=[("X-3", None, "都沒有達到「出現」")]),
    C("W14", "無人機 N=10 只在 0.83 尺重現、機身接觸沒有", dict(make=dict(k=fk(), body={(D10, "M5"): 2}), run={}),
      both + [("T-diff", None)], must=[("T-diff", None, "只在0.83 尺看得到")]),
    C("W15", "無人機 N=10 飽和（基本方法 0.55）", _kw({**failing(N10), (D10, "M0"): 55, (D10, "M5"): 100}),
      [("V-ok", "amr"), ("V-un", "drone"), ("Y-moot", "drone"), ("FL-moot", "drone"), ("T-same-amr", None)],
      must=[("G-D", None, "小型無人機大小十台的重現檢查不具資訊，以下只當描述")]),
    C("W16", "無人機 N=5 較弱（基本方法 0.05、M5 0.20），M5A 停在 0.15；N=10 兩格修法都消除",
      _kw({**failing(N10), ("drone-rendezvous-N5", "M5"): 20, ("drone-rendezvous-N5", "M5A"): 15}),
      both + [("R-all", None)], absent=["R-fail"], must=[("R-all", None, "較弱")]),
    C("W17", "F-U 三級全失效，F-S、F-L 都沒有差", _kw(fk(u=[60, 60, 60])),
      both + [("FU-all", "amr"), ("Y-notenough", "amr")]),
    C("W18", "兩個緊隊形出現，兩機型 N=10 都沒重現", _kw(failing(LAT)),
      [("G-A", None), ("X-3", None), ("V-no", "amr"), ("V-no", "drone")], must=[("G-A", None, "以下只當描述")]),
    C("W19", "倉儲車 N=5：0.83 尺出現、機身接觸較弱", dict(make=dict(k=failing(N10 + ("amr-rendezvous-N5",)), body={("amr-rendezvous-N5", "M5"): 20}), run={}),
      both + [("T-diff", None)], must=[("T-diff", None, "兩把尺都看到，標籤不同")]),
    C("W20", "無人機 N=20 較弱、無人機緊隊形出現", _kw({**failing(N10 + ("drone-lattice-N10",)), ("drone-rendezvous-N20", "M5"): 20}),
      both + [("N-F", "drone"), ("X-3", None), ("G-B", None)], must=[("N-F", "drone", "N=20：較弱"), ("X-3", None, "都沒有達到「出現」")]),
    C("L1", "F-L 1.5、2.5 倍失效，F-S 全部沒有差（兩機型）", _kw(fk(l=LUP)),
      both + [("FL-up", "amr"), ("FS-none", "amr"), ("Y-late", "amr"), ("Y-late", "drone")], must=[("Y-late", "amr", "不需要資料是舊的")]),
    C("L2", "F-L 四級全失效，F-S 1.5、2.5 倍失效", _kw(fk(l=[60] * 4, s=SUP)),
      both + [("FL-up", "amr"), ("FS-up", "amr"), ("Y-size", "amr"), ("Y-size", "drone")], must=[("Y-size", "drone", "不需要是後來才變大")]),
    C("L3", "倉儲車 F-L 上段失效；無人機 F-L 沒有差；F-S 都沒有差",
      _kw(fk(l=LUP, plats=("amr",))), both + [("Y-late", "amr"), ("Y-notenough", "drone")], must=[("Y-notenough", "drone", "部分未解")]),
    C("L4", "F-L 上段失效，F-S 不單調", _kw(fk(l=LUP, s=[60, 1, 60, 1])), both + [("FS-mix", "amr"), ("Y-undecided", "amr")]),
    C("L5", "F-L 只有 2.5 倍「部分」（差 +0.20），F-S 沒有差", _kw(fk(l=[1, 1, 1, 25])), both + [("FL-part", "amr"), ("Y-undecided", "amr")]),
    C("L6", "F-S 上段失效，F-L 沒有差（與預期相反的組合）", _kw(fk(s=SUP)), both + [("FS-up", "amr"), ("FL-none", "amr"), ("Y-undecided", "amr")]),
    C("L7", "F-L 只有 0.7 倍失效（不單調）", _kw(fk(l=[60, 1, 1, 1])), both + [("FL-mix", "amr"), ("Y-undecided", "amr")]),
    C("L8", "F-L 上段失效、F-S 沒有差，但倉儲車基本方法在 t = 8 秒時只有 0.5 擠在一起",
      dict(make=dict(k=fk(l=LUP), crowd_t_on={(A10, "M0"): 0.5}), run={}),
      both + [("Y-undecided", "amr"), ("Y-late", "drone")], must=[("Y-undecided", "amr", "不算「擠在一起之後」")]),
    C("P1", "F-S 2.5 倍差剛好 +0.05（McNemar p 0.03）：不到「部分」", _kw(fk(s=[1, 1, 1, 10])),
      both + [("FS-none", "amr"), ("Y-notenough", "amr")]),
    C("P2", "F-S 2.5 倍差 +0.06（p 0.016）：剛過「部分」", _kw(fk(s=[1, 1, 1, 11])), both + [("FS-part", "amr"), ("Y-undecided", "amr")]),
    C("P3", "無人機 F-S 2.5 倍差 +0.10，McNemar b = 20、c = 10（p 0.049）：「部分」",
      dict(make=dict(k=fk(s=[1, 1, 1, 20], plats=("drone",), base={**failing(N10), (D10, "M0"): 10}), off={(D10, "S250"): 10}), run={}),
      both + [("FS-part", "drone"), ("Y-undecided", "drone")]),
    C("P4", "無人機 F-S 2.5 倍差 +0.10，McNemar b = 21、c = 11（p 0.055）：沒有可偵測的差",
      dict(make=dict(k=fk(s=[1, 1, 1, 21], plats=("drone",), base={**failing(N10), (D10, "M0"): 11}), off={(D10, "S250"): 11}), run={}),
      both + [("FS-none", "drone"), ("Y-notenough", "drone")]),
    C("P5", "F-S 1.5 倍差 +0.29（部分）、2.5 倍差 +0.30（失效）", _kw(fk(s=[1, 1, 34, 35])),
      both + [("FS-up", "amr"), ("Y-undecided", "amr")], must=[("FS-up", "amr", "1.50 倍 d_safe（1.95 m）：部分")]),
    C("C1", "F-U 1.0 倍進度崩，其他都沒有差", dict(make=dict(k=fk(), prog={(A10, "U100"): 0.2}), run={}),
      both + [("FU-none", "amr"), ("Y-notenough", "amr")], must=[("FU-none", "amr", "不能寫成安全")]),
    C("C2", "F-L 2.5 倍進度崩，F-L、F-S 都沒有差", dict(make=dict(k=fk(), prog={(A10, "L250"): 0.2}), run={}),
      both + [("FL-none", "amr"), ("Y-undecided", "amr"), ("Y-notenough", "drone")], must=[("Y-undecided", "amr", "有等級進度崩")]),
    C("K1", "κ = 1.0 時兩個緊隊形都出現", dict(make=dict(k=failing(N10 + LAT), kappa=1.0), run=dict(kappa=1.0)),
      both + [("G-A", None)], must=[("G-A", None, "排在安全距離邊上")]),
]

ONE_PER_PLAT = ("N-", "V-", "FU-", "FS-", "FL-", "FC-", "Y-")
ONE_OVERALL = ("G-", "X-", "R-", "T-")
BANNED_IN_ARM_ROWS = ("不失效", "不會出事", "偏向", "就足以", "主因是", "不需要突然", "安全距離邊上")


def walk_problems(j) -> list:
    """Contradictions between rows of ONE output (AI review round 2, must-fix 1 and 3): returns what is wrong, [] if nothing."""
    prob = []
    cs = j["conclusions"]
    for pre in ONE_PER_PLAT:
        for p in A.PLATS:
            n = sum(c["code"].startswith(pre) and c["scope"] == p for c in cs)
            if n != 1:
                prob.append(f"{n} rows {pre}* for {p}")
    for pre in ONE_OVERALL:
        if sum(c["code"].startswith(pre) for c in cs) != 1:
            prob.append(f"not exactly one {pre}* row")
    code = {(c["code"][:c["code"].index("-") + 1], c["scope"]): c["code"] for c in cs}
    for p in A.PLATS:
        y, fs, fl = code[("Y-", p)], code[("FS-", p)], code[("FL-", p)]
        need = {"Y-late": ("FS-none", "FL-up"), "Y-size": ("FS-up", "FL-up"), "Y-notenough": ("FS-none", "FL-none")}
        if y in need and (fs, fl) != need[y]:
            prob.append(f"{p}: {y} with {fs}, {fl}")
        if (y == "Y-moot") != (code[("V-", p)] != "V-ok"):
            prob.append(f"{p}: {y} with {code[('V-', p)]}")
        pf = j["part_f"][p]
        if y in ("Y-late", "Y-notenough") and any(a["progress_collapse"] for a in pf["arms"] if a["arm"] in A.FS_ARMS):
            prob.append(f"{p}: {y} although an F-S level has a progress collapse")
    for c in cs:
        if c["code"].startswith(ARM_ROW_CODES_T):
            hit = [b for b in BANNED_IN_ARM_ROWS if b in c["text"]]
            if hit:
                prob.append(f"{c['code']}/{c['scope']}: arm row says {hit}")
    degrade = any(c["code"] in ("V-no", "V-un") for c in cs)
    for c in cs:
        if not c["code"].startswith("V-") and ("以下只當描述" in c["text"]) != degrade:
            prob.append(f"{c['code']}: degrade prefix {'missing' if degrade else 'present without V-no / V-un'}")
    if any(c["code"] == "X-3" and "都沒有出現" in c["text"] for c in cs):
        prob.append("X-3 says the new counts are all absent")
    return prob


ARM_ROW_CODES_T = A.ARM_ROW_CODES


def walk_run(case, tmp_path):
    return run(make(**case["data"]["make"]), tmp_path, **case["data"]["run"])


def test_walk_has_at_least_28_cases_and_covers_every_Y_row():
    assert len(WALK) >= 28 and len({c["name"] for c in WALK}) == len(WALK)
    assert {code for c in WALK for code, _ in c["expect"] if code.startswith("Y-")} == set(Y_PRED)


@pytest.mark.parametrize("case", WALK, ids=[c["name"] for c in WALK])
def test_walk_case(case, tmp_path):
    j = walk_run(case, tmp_path)
    assert j["judgement_valid"], j["validity"]["problems"]
    for code, scope in case["expect"]:
        assert has(j, code, scope), (code, scope, sorted((c["code"], c["scope"]) for c in j["conclusions"]))
    for code in case["absent"]:
        assert not has(j, code), code
    for code, scope, frag in case["must"]:
        assert frag in text(j, code, scope), (code, scope, frag, text(j, code, scope))
    assert walk_problems(j) == []


def test_walk_p3_p4_sit_on_both_sides_of_p_005():
    assert A8.mcnemar_one_sided(20, 10) < 0.05 <= A8.mcnemar_one_sided(21, 11)
    assert A8.mcnemar_one_sided(6, 0) < 0.05 and A8.mcnemar_one_sided(5, 0) < 0.05  # P1 fails on d (= 0.05), not on p


# ========================================================================= manifest, tag, degrade, kappa wording
def test_manifest_is_required_and_must_match_the_csv(tmp_path):
    j = run(make(), tmp_path, manifest=False)
    assert not j["judgement_valid"] and any("e9-manifest.json" in p and "not found" in p for p in j["validity"]["problems"])
    run(make(), tmp_path)
    mf = tmp_path / "e9-manifest.json"
    m = json.loads(mf.read_text())
    mf.write_text(json.dumps(dict(m, sha256="0" * 64)))
    j = again(tmp_path)
    assert not j["judgement_valid"] and any("sha256 is not the one in the manifest" in p for p in j["validity"]["problems"])
    mf.write_text(json.dumps(dict(m, rows=1)))
    assert any("manifest says 1 rows" in p for p in again(tmp_path)["validity"]["problems"])
    mf.write_text(json.dumps(m))
    assert again(tmp_path)["judgement_valid"]


def test_git_problems_need_the_tag_same_files_and_a_committed_manifest(monkeypatch):
    answers = {}

    def fake(*args):
        return answers.get(args[0], (0, ""))
    monkeypatch.setattr(A, "_git", fake)
    mf = A.MANIFEST
    assert A.git_problems(mf) == []
    answers["rev-parse"] = (1, "")
    assert any("tag e9-frozen not found" in p for p in A.git_problems(mf))
    answers["rev-parse"] = (0, "abc")
    answers["diff"] = (0, "docs/e9-plan.md")
    assert any("differ from tag" in p for p in A.git_problems(mf))
    answers["diff"] = (0, "")
    answers["ls-files"] = (1, "")
    assert any("is not committed" in p for p in A.git_problems(mf))
    answers["ls-files"] = (0, "docs/e9-manifest.json")
    answers["status"] = (0, " M docs/e9-manifest.json")
    assert any("uncommitted changes" in p for p in A.git_problems(mf))
    assert any("outside the repository" in p for p in A.git_problems(Path("/nonexistent/m.json")))


def test_main_always_runs_the_git_checks(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(A, "git_problems", lambda manifest: seen.append(manifest) or ["tag missing (fake)"])
    monkeypatch.setattr(A, "MANIFEST", tmp_path / "e9-manifest.json")
    run(make(), tmp_path)
    assert A.main([str(tmp_path), str(tmp_path / "e9-frozen.json")]) == 2 and seen == [tmp_path / "e9-manifest.json"]


def test_degrade_prefix_names_the_platforms():
    assert A.degrade_prefix({"amr": "reproduced", "drone": "reproduced"}) == ""
    t = A.degrade_prefix({"amr": "not_reproduced", "drone": "uninformative"})
    assert t.startswith("（") and "倉儲車大小十台的結果沒有重現" in t and "小型無人機大小十台的重現檢查不具資訊" in t and "以下只當描述" in t


def test_squeeze_wording_follows_kappa():
    assert "被壓" in A.squeeze_text(0.8) and "0.8 倍" in A.squeeze_text(0.8) and "被壓" in A.squeeze_text(0.9)
    assert "排在安全距離邊上" in A.squeeze_text(1.0) and "被壓" not in A.squeeze_text(1.0)


def test_crowded_t_on_must_agree_with_its_pair_count(tmp_path):
    def flip(d):
        d = d.copy()
        d.loc[d.index[7], "crowded_t_on"] = not d.loc[d.index[7], "crowded_t_on"]
        return d
    bad_case(tmp_path, flip, "crowded_t_on does not equal")


def test_t_detail_says_only_one_ruler_only_when_the_other_sees_nothing():
    r = {"a": dict(primary="reproduced", secondary="not_reproduced"), "b": dict(primary="appears", secondary="weaker"),
         "c": dict(primary="absent", secondary="weaker")}
    t = A.t_detail(r, ["a", "b", "c"])
    assert "a（0.83 尺：重現；機身接觸：沒有重現；只在0.83 尺看得到）" in t
    assert "b（0.83 尺：出現；機身接觸：較弱；兩把尺都看到，標籤不同）" in t and "c（0.83 尺：沒有出現；機身接觸：較弱；只在機身接觸看得到）" in t
