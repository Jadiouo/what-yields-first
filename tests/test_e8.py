"""E8 plumbing (no rclpy): margin_cap, the deterministic single outage on both layers, the seed ranges, the plan."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ros2_ws" / "src" / "mrdc_ros"))
sys.path.insert(0, str(ROOT / "experiments"))
import e5_run as R5  # noqa: E402
import e6_run as R6  # noqa: E402
import e7_ros_run as E7  # noqa: E402
import e8_run as E8  # noqa: E402
from mrdc.controllers.cbf import M5  # noqa: E402
from mrdc.e5_channels import S2_OUTAGE_FRAC, single_outage_robot, single_outage_table  # noqa: E402
from mrdc.messages import NeighborMsg  # noqa: E402
from mrdc_ros.common import Config, build_controller, build_scenario, is_bad, outage_table  # noqa: E402

CELL = E8.CELLS["amr-rendezvous"]
N = E8.N


def msg(age, t=5.0, t_rep=True, a_rep=0.05, j=1):
    """A neighbour message of the given age at time t (with an M5 report unless t_rep=False)."""
    kw = dict(t_rep=t - age, a_ji_rep=a_rep) if t_rep else {}
    return NeighborMsg(j, np.array([2.0, 0.0]), np.zeros(2), t - age, **kw)


# ------------------------------------------------------------------------------ margin_cap
def test_margin_cap_none_is_bit_identical():
    a, b = M5(1.5, 0.1, 0.5), M5(1.5, 0.1, 0.5, margin_cap=None)
    msgs = [msg(age) for age in (0.01, 0.1, 0.4, 0.9, 3.0)] + [msg(0.3, t_rep=False)]
    pa = a.prepare(np.zeros(2), msgs, 5.0, 1.3)
    pb = b.prepare(np.zeros(2), msgs, 5.0, 1.3)
    assert pa.d_safe.tobytes() == pb.d_safe.tobytes()
    assert pa.positions.tobytes() == pb.positions.tobytes()
    assert (pa.n_rep_missing, pa.n_never_heard) == (pb.n_rep_missing, pb.n_never_heard)


def test_margin_cap_bounds_only_the_big_margins():
    free = M5(1.5, 0.1, 0.5).prepare(np.zeros(2), [msg(a) for a in (0.02, 0.9)], 5.0, 1.3).d_safe
    cap = 0.9
    capped = M5(1.5, 0.1, 0.5, margin_cap=cap).prepare(np.zeros(2), [msg(a) for a in (0.02, 0.9)], 5.0, 1.3).d_safe
    assert free[0] - 1.3 < cap and capped[0] == free[0]  # small margin: untouched
    assert free[1] - 1.3 > cap  # the old message would inflate by more than the cap
    assert capped[1] == pytest.approx(1.3 + cap)  # ... and is cut exactly at it
    with pytest.raises(ValueError):
        M5(1.5, 0.1, 0.5, margin_cap=-0.1)


def test_margin_cap_zero_means_no_margin():
    p = M5(1.5, 0.1, 0.5, margin_cap=0.0).prepare(np.zeros(2), [msg(0.9)], 5.0, 1.3)
    assert p.d_safe[0] == 1.3


def test_ros_controller_gets_the_cap_like_the_sim_arm():
    for arm, (e6arm, cap) in E8.ARMS.items():
        mit, fb = E7.ARMS[e6arm]
        cfg = Config(n=N, scenario=CELL.scenario, seed=99000, t_c=CELL.t_c, gamma=CELL.gamma, d_safe=CELL.d_safe,
                     v_max=CELL.v_max, mitigation=mit, fallback=fb, margin_cap=cap)
        ctrl = build_controller(cfg, build_scenario(cfg), 0)
        _, _, meters, _ = E8.build_arm_l0(CELL, arm, 99000, 0.0, 30.0)
        sim = meters[0].inner
        assert type(ctrl) is type(sim)
        assert getattr(ctrl.mitigation, "margin_cap", None) == getattr(sim.mitigation, "margin_cap", None) == cap
    bad = Config(n=N, scenario=CELL.scenario, mitigation="M0", margin_cap=0.9)
    with pytest.raises(ValueError):
        build_controller(bad, build_scenario(bad), 0)


# ---------------------------------------------------------------------- deterministic outage
def test_single_outage_robot_is_seed_mod_n():
    assert [single_outage_robot(s, 10) for s in (99000, 99001, 99029, 97003)] == [0, 1, 9, 3]


@pytest.mark.parametrize("seed", [99000, 99007, 97012])
@pytest.mark.parametrize("d", [0.5, 0.8])
def test_outage_schedule_same_on_both_layers(seed, d):
    cfg = Config(n=N, seed=seed, det_out_start=E8.D_START_S, det_out_dur=d)
    ros = outage_table(cfg)
    _, _, _, s2 = E8.build_arm_l0(CELL, "M5", seed, d, 30.0)
    sim = s2.outage.table
    v = single_outage_robot(seed, N)
    assert len(ros) == len(sim) == N
    for r in range(N):
        (a, b), (c, e) = ros[r], sim[r]
        assert np.array_equal(a, c) and np.array_equal(b, e)
        assert len(a) == (1 if r == v else 0)
    assert ros[v][0][0] == E8.D_START_S and ros[v][1][0] == pytest.approx(E8.D_START_S + d)
    # the L2 node test and the L0 link test agree on every instant, and only robot v is ever cut
    for t in np.arange(0.0, 15.0, 0.0173):
        want = s2.outage.bad_at(float(t))
        got = np.array([is_bad(ros, r, float(t)) for r in range(N)])
        assert np.array_equal(want, got)
        assert not want[np.arange(N) != v].any()


def test_outage_off_cases():
    assert all(len(a) == 0 for a, _ in single_outage_table(N, 3, 8.0, 0.0))
    assert outage_table(Config(n=N, seed=1)) is None  # nothing set: E5-E7 behaviour
    with pytest.raises(ValueError):  # two outage models at once is a mistake
        outage_table(Config(n=N, seed=1, det_out_dur=0.5, outage_frac=0.02))


def test_old_config_without_e8_fields_loads(tmp_path):
    import json

    c = Config(n=N)
    c.save(tmp_path / "c.json")
    raw = json.loads((tmp_path / "c.json").read_text())
    for k in ("margin_cap", "det_out_start", "det_out_dur"):
        raw.pop(k)
    (tmp_path / "old.json").write_text(json.dumps(raw))
    d = Config.load(tmp_path / "old.json")
    assert (d.margin_cap, d.det_out_dur) == (None, 0.0)


def test_part_d_sim_runs_only_cut_the_one_robot():
    """A short real L0 run: the cut robot sends/receives nothing in [8, 8 + D), everybody else is untouched."""
    _, _, _, s2 = E8.build_arm_l0(CELL, "M5", 99003, 0.6, 30.0)
    for t in (7.99, 8.0, 8.3, 8.59, 8.61, 9.0):
        bad = s2.outage.bad_at(t)
        assert bad.tolist() == [r == 3 and 8.0 <= t < 8.6 for r in range(N)], t


# ------------------------------------------------------------------------- cap arms in the sim
def test_cap_arms_are_m5_with_a_cap_and_others_unchanged():
    for arm, cap in (("M5", None), ("M5cap09", 0.9), ("M5cap12", 1.2), ("M5A", None)):
        _, _, meters, _ = E8.build_arm_l0(CELL, arm, 99000, 0.0, 30.0)
        mit = meters[0].inner.mitigation
        assert isinstance(mit, M5) and mit.margin_cap == cap
        assert (mit.v_max, mit.a_max, mit.a_cap) == (CELL.v_max, CELL.a_max, CELL.a_cap)
    # the arms without a cap are E6's own build
    _, _, m_e6, _ = R6.build_arm(CELL, "M5", 99000, "main", 30.0)
    _, _, m_e8, _ = E8.build_arm_l0(CELL, "M5", 99000, 0.0, 30.0)
    assert vars(m_e6[0].inner.mitigation) == vars(m_e8[0].inner.mitigation)


def test_e8_arms_agree_with_e7_arms():
    for arm in E8.PART_S_ARMS:
        assert E8.ARMS[arm][1] is None and E8.ARMS[arm][0] == arm and arm in E7.ARMS


# ------------------------------------------------------------------------------------ seeds
def test_e8_seeds_do_not_overlap_anything_used():
    E8.check_seeds(range(99000, 99030))
    for bad in ([98999, 99000], [99030], [97000], [95005], [94199, 99000]):
        with pytest.raises(RuntimeError):
            E8.check_seeds(bad)
    lo, hi = E8.E8_SEEDS[1:]
    for a, b in E8.TRIAL_USED + [(E7.SEED0, E7.SEED0 + 29)] + [x[1:3] for x in E8.sc6.ALL]:
        assert b < lo or a > hi, (a, b)


def test_smoke_seeds_only_from_trial_ranges():
    E8.check_seeds([97000], smoke=True)
    E8.check_seeds([98011], smoke=True)
    for bad in ([99000], [98012], [96999]):
        with pytest.raises(RuntimeError):
            E8.check_seeds(bad, smoke=True)


def test_smoke_output_is_confined():
    ap_args = lambda **kw: type("A", (), {"seed0": None, "n_seeds": 1, "out": None, **kw})()  # noqa: E731
    out, seeds, smoke = E8.paths_and_seeds(ap_args(seed0=97000))
    assert smoke and out == ROOT / "results" / "e8_smoke" and seeds == [97000]
    out, seeds, smoke = E8.paths_and_seeds(ap_args())
    assert not smoke and out == ROOT / "results" / "e8" and seeds == [99000]
    with pytest.raises(RuntimeError):
        E8.paths_and_seeds(ap_args(seed0=97000, out="results/e8"))
    with pytest.raises(RuntimeError):
        E8.paths_and_seeds(ap_args(out="results/e8_smoke"))


# -------------------------------------------------------------------------------------- plan
def test_plan_sizes_and_keys():
    seeds = list(range(99000, 99030))
    pd_, ps = E8.plan("D", seeds), E8.plan("S", seeds)
    assert len(pd_) == 30 * 3 * 4 == 360 and len(ps) == 30 * 3 * 4 == 360
    assert len({E8.key_of(t) for t in pd_}) == 360 and len({E8.key_of(t) for t in ps}) == 360
    assert {t[1] for t in pd_} == {"amr-rendezvous"} and {t[2] for t in pd_} == set(E8.D_VALUES_S)
    assert {t[1] for t in ps} == set(E8.PART_S_CELLS) and {t[2] for t in ps} == {0.0}
    # every (cell, D, seed) has every arm exactly once, and the arm order rotates with the seed
    for s in seeds[:2]:
        assert sorted(t[3] for t in pd_ if t[2] == 0.5 and t[4] == s) == sorted(E8.PART_D_ARMS)
    first = lambda s: [t[3] for t in pd_ if t[2] == 0.5 and t[4] == s][0]  # noqa: E731
    assert first(99000) != first(99001)
    with pytest.raises(ValueError):
        E8.plan("D", seeds, arms=["M7"])


def test_done_set_resume(tmp_path):
    import pandas as pd

    f = tmp_path / "l2_runs.csv"
    assert E8.done_set(f) == set()
    t = ("D", "amr-rendezvous", 0.6, "M5cap09", 99002)
    E7.append_row(f, dict(part="D", cell="amr-rendezvous", D=0.6, arm="M5cap09", seed=99002, outage_frac=0.0))
    assert E8.key_of(t) in E8.done_set(f)
    assert pd.read_csv(f).shape[0] == 1


def test_l2_command_line(tmp_path):
    runs = tmp_path / "runs"
    flag = lambda c, n: c[c.index(n) + 1]  # noqa: E731
    d = E8.build_cmd(("D", "amr-rendezvous", 0.6, "M5cap12", 99003), 20.0, "x", runs)
    assert flag(d, "--mitigation") == "M5" and flag(d, "--fallback") == "slack"
    assert float(flag(d, "--margin-cap")) == 1.2 and float(flag(d, "--det-out-dur")) == 0.6
    assert float(flag(d, "--det-out-start")) == E8.D_START_S and float(flag(d, "--outage-frac")) == 0.0
    s = E8.build_cmd(("S", "drone-rendezvous", 0.0, "M5A", 99003), 20.0, "x", runs)
    assert flag(s, "--fallback") == "layered" and float(flag(s, "--outage-frac")) == S2_OUTAGE_FRAC
    assert "--margin-cap" not in s and "--det-out-dur" not in s
    assert flag(s, "--scenario") == "rendezvous" and float(flag(s, "--d-safe")) == 0.3
    assert flag(s, "--t-c") == "0.02"


def test_extra_columns_thresholds():
    c = E8.CELLS["drone-rendezvous"]
    lo = E8.extra_cols(c, "S", 0.0, "M5", 99000, 0.82 * c.d_safe)
    hi = E8.extra_cols(c, "S", 0.0, "M5", 99000, 0.84 * c.d_safe)
    assert lo["below_083"] and not hi["below_083"] and lo["out_robot"] == -1
    d = E8.extra_cols(CELL, "D", 0.6, "M5cap09", 99013, 1.3 * 0.9)
    assert d["out_robot"] == 3 and d["cap"] == 0.9 and d["min_dist_over_dsafe"] == pytest.approx(0.9)
