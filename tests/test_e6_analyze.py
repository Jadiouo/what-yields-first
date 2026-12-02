"""e6_analyze.py on SYNTHETIC data (known effects). Nothing here uses real E6 data."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import e6_analyze as A  # noqa: E402
import e6_run as R  # noqa: E402

N = 100
B = 1000


def synth(rates, prog=None, n=N, seed0=93000, rng_seed=0, extra=None):
    """rates: arm -> {cell: p} (or float). Paired: one latent U per (cell, seed) shared by all arms, collided = U < p."""
    rng = np.random.default_rng(rng_seed)
    prog = prog or {}
    rows = []
    for c in A.CELLS8:
        for s in range(seed0, seed0 + n):
            u, w = rng.random(), rng.normal(0, 0.02)
            for a in A.ARMS:
                p = rates[a][c] if isinstance(rates[a], dict) else rates[a]
                pr = (prog.get(a, {}).get(c, prog.get(a, 0.6)) if isinstance(prog.get(a, 0.6), dict) else prog.get(a, 0.6)) + w
                rows.append(dict(cell=c, variant="main", arm=a, seed=s, collided=bool(u < p), P=pr, stall_frac=0.1, clean=False,
                                 n_solves=1000, n_infeasible=10, n_layer_slack=1 if a.endswith("A") and u < 0.1 else 0))
    return pd.DataFrame(rows)


def rate_map(rdv, other, m0=0.2):
    r = {c: (rdv if c in A.RDV else other) for c in A.CELLS8}
    return r


def base_rates(m5a_other=0.05):
    return {"M0": 0.2, "M0C": 0.2, "M5": rate_map(0.6, 0.05), "M5A": rate_map(0.02, m5a_other),
            "M5C": rate_map(0.02, 0.05), "M6A": 0.02, "M5M6A": 0.02}


def run(df, **kw):
    return A.analyse(df, None, B, decision=False, n_expected=N, **kw)


def test_everything_passes_with_clear_effects_and_no_progress_loss():
    rep = run(synth(base_rates()))
    assert rep["decision_valid"], rep["problems"]
    st = {k: v["status"] for k, v in rep["items"].items()}
    # H1 and H3 clear; H2: M5A == M5 in the 6 other cells (diff 0, margin 1 pp) with n=150 SE is ~0 (paired)
    assert st["H1a"] == "通過" and st["H1b"] == "通過", st
    assert st["H3a"] == "通過" and st["H3b"] == "通過", st
    assert st["H2a"].startswith("通過") and st["H2b"].startswith("通過"), st
    assert all(g["passed"] for g in rep["guards"].values())


def test_noninferiority_fails_when_A_is_clearly_worse_in_other_cells():
    rep = run(synth(base_rates(m5a_other=0.20)))
    assert rep["items"]["H2a"]["status"] == "非劣未成立"
    assert rep["items"]["H2b"]["status"].startswith("通過")
    assert rep["items"]["H2a"]["theta"] > 0.05


def test_H1_not_rejected_when_A_equals_M5():
    r = base_rates()
    r["M5A"] = r["M5"]
    rep = run(synth(r))
    assert not rep["items"]["H1a"]["holm_reject"] and rep["items"]["H1a"]["status"] == "不確定"
    assert rep["items"]["H1b"]["status"] == "通過"


def test_H1_reports_worse_when_A_has_more_collisions():
    r = base_rates()
    r["M5A"] = rate_map(0.9, 0.05)
    rep = run(synth(r))
    assert rep["items"]["H1a"]["status"] == "較差（描述）"


def test_H3_passes_but_progress_guard_fails_gets_the_wording():
    prog = {"M0": 0.7, "M5A": {c: 0.7 for c in A.CELLS8}, "M5C": 0.7}
    prog["M5A"] = {c: (0.35 if c in A.RDV else 0.7) for c in A.CELLS8}  # pooled -8.75 pp, lower bound < -5 pp
    prog["M5A"] = {c: (0.2 if c in A.RDV else 0.7) for c in A.CELLS8}  # pooled -12.5 pp
    rep = run(synth(base_rates(), prog=prog))
    assert rep["items"]["H3a"]["holm_reject"]
    assert "以進度換得" in rep["items"]["H3a"]["status"]
    assert "以進度換得" not in rep["items"]["H3b"]["status"]
    assert not rep["guards"]["M5A"]["passed"] and rep["guards"]["M5C"]["passed"]
    flagged = [c for c, v in rep["guards"]["M5A"]["per_cell"].items() if v["flagged"]]
    assert set(flagged) == set(A.RDV)
    md = A.to_markdown(rep)
    assert "以進度換得" in md and "drone-rendezvous" in md


def test_per_cell_flag_does_not_change_status_when_pooled_guard_passes():
    prog = {"M0": 0.7, "M5A": {c: (0.45 if c == "drone-rendezvous" else 0.7) for c in A.CELLS8}, "M5C": 0.7}  # -3.1 pp pooled
    rep = run(synth(base_rates(), prog=prog))
    assert rep["guards"]["M5A"]["passed"]
    assert rep["guards"]["M5A"]["per_cell"]["drone-rendezvous"]["flagged"]
    assert rep["items"]["H3a"]["status"] == "通過"
    assert any("drone-rendezvous" in n for n in rep["items"]["H3a"]["notes"])


def test_holm_uses_six_items_and_alpha_over_six_for_the_smallest():
    rep = run(synth(base_rates()))
    thr = sorted(v["holm_threshold"] for v in rep["items"].values())
    assert thr[0] == pytest.approx(0.05 / 6) and thr[-1] == pytest.approx(0.05)
    assert len(rep["items"]) == 6


def test_p_noninferior_edge_cases():
    b = A.Boot(0.0, 0.0, 0.0, np.zeros(10), 1.0, 1.0, 0.0, 0.0)
    assert A.p_noninferior(b) == 0.0  # identical arms, theta 0 < +1 pp
    b2 = A.Boot(0.02, 0.0, 0.0, np.zeros(10), 1.0, 1.0, 0.02, 0.02)
    assert A.p_noninferior(b2) == 1.0
    ts = np.linspace(-3, 3, 1001)
    b3 = A.Boot(0.01, 0.005, 2.0, ts, 0, 0, 0, 0)  # theta exactly at the margin: t_shift = 0 -> p ~ 0.5
    assert A.p_noninferior(b3) == pytest.approx(0.5, abs=0.01)
    b4 = A.Boot(-0.01, 0.005, -2.0, ts, 0, 0, 0, 0)  # theta - margin = -2 SE -> p ~ P(t* <= -4) = 0
    assert A.p_noninferior(b4) == 0.0


def test_design_problems_detect_missing_seeds_duplicates_and_range():
    df = synth(base_rates())
    assert A.design_problems(df, N) == []
    assert A.design_problems(df, N + 1)  # wrong expected n
    miss = df[~((df.cell == "amr-swap") & (df.arm == "M5") & (df.seed == 93000))]
    assert any("amr-swap/M5" in p for p in A.design_problems(miss, N))
    assert any("duplicate" in p for p in A.design_problems(pd.concat([df, df.iloc[:1]]), N))
    assert A.seeds_problems(df, "E6 decision") == []
    assert A.seeds_problems(df.assign(seed=df.seed + 5000), "E6 decision")
    full_rep = A.analyse(df.assign(seed=df.seed - 93000 + 1), None, 500, decision=True, n_expected=N)
    assert not full_rep["decision_valid"]  # seeds outside the registered range


def test_descriptive_and_sensitivity_sections_run_and_layered_counts():
    df = synth(base_rates())
    sens = synth(base_rates(), seed0=94000, rng_seed=3, n=50).assign(variant="dur1000")
    rep = A.analyse(df, sens, 1000, decision=False, n_expected=N)
    d = rep["descriptive"]
    assert set(d["layered"]) == {"M5A", "M6A", "M5M6A"}
    assert d["layered"]["M5A"]["n_infeasible"] == 10 * N * 8
    assert d["layered"]["M5A"]["n_layer_slack"] == int(((df.arm == "M5A") & (df.n_layer_slack > 0)).sum())
    assert abs(d["A_vs_C"]["collided"]["theta"]) < 0.05
    assert "dur1000" in d["sens"]
    md = A.to_markdown(rep)
    assert "## 4. 敏感度" in md and "layered 退回全列 slack" in md


def test_bootstrap_is_deterministic():
    df = synth(base_rates())
    a, b = run(df), run(df)
    assert a["items"]["H1a"]["p_raw"] == b["items"]["H1a"]["p_raw"]
    assert a["items"]["H3b"]["se"] == b["items"]["H3b"]["se"]


def test_constants_match_the_frozen_params_file():
    fp = json.loads((Path(__file__).resolve().parents[1] / "docs" / "e6-frozen-params.json").read_text())
    assert fp["bootstrap"]["B"] == A.B_DEFAULT and fp["bootstrap"]["seed"] == A.BOOT_SEED
    assert fp["holm"]["alpha"] == A.ALPHA and fp["holm"]["m"] == A.FAMILY and set(fp["holm"]["items"]) == set(A.FAMILY_ITEMS)
    assert fp["non_inferiority_margin"] == A.NI_MARGIN and fp["progress_guard"]["lower95_min"] == A.GUARD_MARGIN
    assert tuple(fp["cells"]) == A.CELLS8 and tuple(fp["cells_rendezvous"]) == A.RDV and tuple(fp["cells_other"]) == A.OTHER6
    assert set(fp["arms"]) == set(A.ARMS) == set(R.ARMS)
    assert fp["stall_threshold_vmax_fraction"] == R.STALL_THR
    assert fp["seeds"]["decision_per_cell"] == A.N_EXPECTED and fp["seeds"]["sensitivity_per_cell"] == A.N_EXPECTED_SENS
    s = R.SETS
    assert [s["main"][1], s["main"][1] + s["main"][2] - 1] == fp["seeds"]["decision"]
    assert [s["sens"][1], s["sens"][1] + s["sens"][2] - 1] == fp["seeds"]["sensitivity"]
    assert list(s["sens"][3]) == fp["seeds"]["sensitivity_variants"]


def test_guard_uses_only_seeds_where_neither_arm_collided_and_flags_insufficient_cells():
    r = base_rates()
    r["M0"] = {c: (0.97 if c == "amr-swap" else 0.2) for c in A.CELLS8}  # amr-swap: ~3 both-clean seeds -> insufficient
    df = synth(r)
    # make colliding runs of M0 look bad in P: guard must ignore them
    df.loc[(df.arm == "M0") & df.collided, "P"] = 0.0
    rep = run(df)
    g = rep["guards"]["M5A"]
    assert g["per_cell"]["amr-swap"]["insufficient"] and "amr-swap" not in g["cells_used"]
    assert len(g["cells_used"]) == 7 and abs(g["theta"]) < 0.02  # P equal on clean seeds
    assert g["all_seeds"]["theta"] > 0.05  # all-seed version is biased in M5A's favour (descriptive only)

    assert "樣本不足" in A.to_markdown(rep)


def test_collisions_turned_into_stalling_pass_h3_and_guard_but_new_tables_show_it():
    df = synth(base_rates())
    hard_m0 = df[(df.arm == "M0") & df.collided][["cell", "seed"]]
    key = df.set_index(["cell", "seed"]).index
    is_hard = key.isin(hard_m0.set_index(["cell", "seed"]).index)
    m = (df.arm == "M5C").to_numpy() & is_hard  # M5C: no collisions at all, but stalls on exactly the seeds where M0 collides
    df.loc[m, "stall_frac"] = 0.9
    rep = run(df)
    assert rep["items"]["H3b"]["status"] == "通過" and rep["guards"]["M5C"]["passed"]  # rules cannot see it
    hs = rep["descriptive"]["hard_seeds"]
    assert hs["M5C"]["pooled"]["stall_frac"] > 0.85 and hs["M5A"]["pooled"]["stall_frac"] < 0.15
    assert hs["M0"]["pooled"]["collided"] == 1.0 and hs["M5C"]["pooled"]["clean"] == 0.0
    assert rep["descriptive"]["M5C_vs_M0"]["stall_frac"]["theta"] > 0.1
    md = A.to_markdown(rep)
    assert "難 seed" in md and "H2 逐格差" in md and "M5+C − M0" in md


def test_h2_cell_report_has_all_other_six_cells():
    rep = run(synth(base_rates(m5a_other=0.20)))
    h = rep["descriptive"]["h2_cells"]
    assert set(h["M5A"]) == set(A.OTHER6) and all(v["upper95"] >= v["theta"] for v in h["M5A"].values())
    assert all(v["theta"] > 0.05 for v in h["M5A"].values())


def test_zero_se_decisions():
    """Two identical arms in every cell (SE = 0): H1/H3 not rejected ('不確定'), H2 passes (diff 0 < +1 pp)."""
    r = {a: 0.1 for a in A.ARMS}
    rep = run(synth(r))
    st = {k: v["status"] for k, v in rep["items"].items()}
    assert st["H1a"] == st["H3a"] == "不確定" and st["H2a"].startswith("通過"), st


def test_guard_min_n_matches_frozen_params():
    fp = json.loads((Path(__file__).resolve().parents[1] / "docs" / "e6-frozen-params.json").read_text())
    assert fp["progress_guard"]["min_seeds_per_cell"] == A.GUARD_MIN_N and fp["code_frozen_since_tag"] == "e6-frozen"


def test_markdown_lists_m5_vs_m0_layered_per_cell_and_excluded_guard_cells_and_sens_range():
    r = base_rates()
    r["M0"] = {c: (0.97 if c == "amr-swap" else 0.2) for c in A.CELLS8}
    sens = synth(base_rates(), seed0=94000, rng_seed=3, n=50).assign(variant="dur1000")
    rep = A.analyse(synth(r), sens, 500, decision=False, n_expected=N)
    md = A.to_markdown(rep)
    assert "M5 − M0" in md and "layered 退回全列 slack 次數（逐格）" in md and "樣本不足" in md and "碰撞 " in md
    bad = A.analyse(synth(base_rates()), sens.assign(seed=sens.seed + 1000), 500, decision=True, n_expected=N)
    assert any("outside" in p for p in bad["sens_problems"])
    assert not hasattr(A, "frozen_params")
