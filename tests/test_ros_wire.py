"""ROS 2 layer plumbing without rclpy: wire format, build_controller == the simulator's arm, outage table == L0's.

The node code (robot_node.py) only calls these pure functions, so pinning them here pins what L2 sends and runs.
"""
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
from mrdc.e5_channels import S2_OUTAGE_FRAC, S2_OUTAGE_MEAN_S, make_s2_channel  # noqa: E402
from mrdc.messages import NeighborMsg  # noqa: E402
from mrdc_ros.common import (NS, Config, build_controller, build_scenario, decode, encode, is_bad,  # noqa: E402
                             outage_table)

CELL = E7.CELL
SEED = 95003
N = 10
T0 = 123_456_789_000  # arbitrary monotonic t0 [ns]


def cfg_of(arm, seed=SEED, outage=True):
    mit, fb = E7.ARMS[arm]
    return Config(n=N, scenario=CELL.scenario, seed=seed, t_c=CELL.t_c, gamma=CELL.gamma, d_safe=CELL.d_safe,
                  v_max=CELL.v_max, duration=20.0, mitigation=mit, fallback=fb,
                  outage_mean_s=S2_OUTAGE_MEAN_S, outage_frac=S2_OUTAGE_FRAC if outage else 0.0)


def params(o, depth=0):
    """Comparable snapshot of an object's configuration (not its run-time stats / memory)."""
    skip = {"stats", "_report", "solve_times", "log"}
    out = {"__type__": type(o).__name__}
    for k, v in sorted(vars(o).items()):
        if k in skip:
            continue
        if isinstance(v, np.ndarray):
            v = tuple(v.ravel().tolist())
        elif hasattr(v, "__dict__") and depth < 3 and not callable(v):
            v = params(v, depth + 1)
        elif callable(v):
            v = getattr(v, "__name__", type(v).__name__)
        out[k] = v
    return out


def sim_controller(arm, seed, rid=0):
    _, _, meters, _ = R6.build_arm(CELL, arm, seed, "main", 30.0)
    return meters[rid].inner  # Meter is a transparent wrapper


# ------------------------------------------------------------------------------ wire format
def msg_list(rid=3, seq=17, stamp_s=2.5, pos=(1.0, -2.0), u=(0.3, -0.4), report=None):
    stamp_ns = T0 + round(stamp_s * NS)
    return encode(rid, seq, stamp_ns, stamp_ns + 1000, pos, u, N, T0, report)


def test_roundtrip_with_report():
    ages = {0: 0.05, 2: 0.4, 7: 1.25}  # robots 1, 3.. not heard by the sender
    t_rep = 2.45
    d = msg_list(report=(t_rep, ages))
    assert len(d) == 9 + N
    m0 = decode(d, 0, T0)
    assert (m0.id, m0.stamp, m0.t_rep, m0.a_ji_rep) == (3, 2.5, t_rep, 0.05)
    assert np.array_equal(m0.state, [1.0, -2.0]) and np.array_equal(m0.u_prev, [0.3, -0.4])
    assert decode(d, 2, T0).a_ji_rep == 0.4 and decode(d, 7, T0).a_ji_rep == 1.25
    # sender computed but never heard receiver 1: t_rep present, a_ji_rep None (M5 rule 4)
    m1 = decode(d, 1, T0)
    assert m1.t_rep == t_rep and m1.a_ji_rep is None
    # encode(decode) is the identity on the wire
    again = encode(m0.id, 17, T0 + round(m0.stamp * NS), T0 + round(m0.stamp * NS) + 1000, m0.state, m0.u_prev,
                   N, T0, (m0.t_rep, ages))
    assert np.array_equal(again, d, equal_nan=True)


def test_old_eight_field_message_has_no_report():
    d = msg_list()
    assert len(d) == 8
    m = decode(d, 0, T0)
    assert m.t_rep is None and m.a_ji_rep is None and m.stamp == 2.5


def test_nan_t_rep_means_no_report():
    d = msg_list(report=(1.0, {}))
    d[8] = float("nan")
    assert decode(d, 0, T0).t_rep is None


def test_time_axis_of_t_rep_and_stamp_agree():
    """t_rep (computation instant) and stamp are on the same axis: a report made at the stamp instant decodes equal."""
    d = msg_list(stamp_s=4.0, report=(4.0, {0: 0.1}))
    m = decode(d, 0, T0)
    assert m.t_rep == m.stamp == 4.0


# ------------------------------------------------------------------------- build_controller
@pytest.mark.parametrize("arm", list(E7.ARMS))
def test_build_controller_matches_sim_arm(arm):
    sc = build_scenario(cfg_of(arm))
    ros = build_controller(cfg_of(arm), sc, 0)
    sim = sim_controller(arm, SEED)
    assert type(ros) is type(sim)
    assert params(ros) == params(sim)
    assert ros.reports_ages == (arm != "M0")
    if arm in ("M5A", "M5C"):
        assert ros.fallback_e6 == ("layered" if arm == "M5A" else None)
        assert ros.fallback == ("slack" if arm == "M5A" else "stop")


def test_e7_arms_are_e6_arms():
    for arm, (mit, fb) in E7.ARMS.items():
        base, e6fb = R6.ARMS[arm]
        assert base == mit and (e6fb or "slack") == fb


def test_bad_names_raise():
    sc = build_scenario(cfg_of("M0"))
    for kw in (dict(mitigation="M9"), dict(fallback="weighted")):
        c = cfg_of("M0")
        for k, v in kw.items():
            setattr(c, k, v)
        with pytest.raises(ValueError):
            build_controller(c, sc, 0)


def inputs(sc):
    """Fixed controller inputs (several situations), as (self_state, [wire lists], t)."""
    x = sc.x0[0]
    out = []
    for dist, trep_age in ((6.0, 0.05), (2.0, 0.3), (0.9, 0.5), (0.9, None)):
        lists = []
        for k, j in enumerate((1, 2, 3)):
            pos = x + np.array([dist * (1 + 0.3 * k), 0.4 * k - 0.2])
            rep = None if (j == 3 and trep_age is None) else (1.95, {0: trep_age if j != 2 else 0.05})
            if j == 2 and trep_age is not None:
                rep = (1.95, {5: 0.1})  # sender never heard robot 0 -> a_ji_rep None
            lists.append(msg_list(rid=j, stamp_s=1.9 - 0.04 * k, pos=pos, u=(-0.5, 0.1 * k), report=rep))
        out.append((x + 0.01, lists, 2.0))
    return out


@pytest.mark.parametrize("arm", list(E7.ARMS))
def test_same_inputs_same_u_bitwise(arm):
    sc = build_scenario(cfg_of(arm))
    ros = build_controller(cfg_of(arm), sc, 0)
    sim = sim_controller(arm, SEED)
    n_inf = 0
    for state, lists, t in inputs(sc):
        wire = [decode(d, 0, T0) for d in lists]  # what the node feeds the controller
        direct = [NeighborMsg(m.id, m.state.copy(), m.u_prev.copy(), m.stamp, m.a_ji_rep, m.t_rep) for m in wire]
        u_ros = ros.compute(0, state.copy(), wire, t)
        u_sim = sim.compute(0, state.copy(), direct, t)
        assert np.array_equal(u_ros, u_sim), (arm, u_ros, u_sim)
        assert ros.report() == sim.report()
        n_inf = max(n_inf, ros.stats.n_infeasible)
    assert ros.stats.n_infeasible == sim.stats.n_infeasible
    if arm == "M5":
        assert ros.stats.n_infeasible > 0  # the inputs do reach the fallback branch


def test_report_is_read_after_compute():
    """M5 publishes the report of the previous compute: None before the first one, then (t, {id: age})."""
    sc = build_scenario(cfg_of("M5"))
    c = build_controller(cfg_of("M5"), sc, 0)
    assert c.report() is None
    state, lists, t = inputs(sc)[0]
    c.compute(0, state, [decode(d, 0, T0) for d in lists], t)
    t_rep, ages = c.report()
    assert t_rep == t and set(ages) == {1, 2, 3}
    d = encode(0, 5, T0, T0, state, (0.0, 0.0), N, T0, c.report())
    assert len(d) == 9 + N and decode(d, 1, T0).t_rep == t
    assert build_controller(cfg_of("M0"), sc, 0).report() is None


# --------------------------------------------------------------------------------- outage
def test_outage_table_equals_sim_table_same_seed():
    cfg = cfg_of("M5")
    ros = outage_table(cfg)
    sim = make_s2_channel(SEED, N, CELL.t_c, horizon=30.0).outage.table  # L0: horizon = scenario duration + 10
    assert len(ros) == len(sim) == N
    n_events = 0
    for (a, b), (c, d) in zip(ros, sim):
        n = min(len(a), len(c))  # different horizons only extend the table (prefix property)
        assert np.array_equal(a[:n], c[:n]) and np.array_equal(b[:n], d[:n])
        n_events += n
    assert n_events > 0
    assert outage_table(cfg_of("M5", outage=False)) is None


def test_is_bad_equals_outagelink_bad_at():
    cfg = cfg_of("M5")
    table = outage_table(cfg)
    link = make_s2_channel(SEED, N, CELL.t_c, horizon=30.0).outage
    ts = np.concatenate([np.arange(0, 20, 0.0137), [e for _, en in table for e in en[:5]],
                         [s for st, _ in table for s in st[:5]]])
    n_bad = 0
    for t in ts:
        want = link.bad_at(float(t))
        got = np.array([is_bad(table, r, float(t)) for r in range(N)])
        assert np.array_equal(want, got), t
        n_bad += int(want.sum())
    assert n_bad > 0
    assert not is_bad(table, 0, -1.0) and not is_bad(None, 0, 1.0)


def test_config_roundtrip_and_old_config_loads(tmp_path):
    c = cfg_of("M5A")
    c.save(tmp_path / "c.json")
    d = Config.load(tmp_path / "c.json")
    assert (d.mitigation, d.fallback, d.outage_frac) == ("M5", "layered", S2_OUTAGE_FRAC)
    old = Config()  # defaults = E4 behaviour: M0, slack, no outage
    assert (old.mitigation, old.fallback, old.outage_frac) == ("M0", "slack", 0.0)


def test_e7_seeds_do_not_overlap_earlier_ranges():
    E7.check_seeds(range(E7.SEED0, E7.SEED0 + 30))
    with pytest.raises(RuntimeError):
        E7.check_seeds([94199, 95000])
    with pytest.raises(RuntimeError):
        E7.check_seeds([95030])


def _flag(cmd, name):
    return cmd[cmd.index(name) + 1]


def test_e7_outage_frac_default_and_zero(tmp_path):
    runs = tmp_path / "runs"
    name = E7.run_name(E7.SEED0, "M5")
    dflt = E7.build_cmd(E7.SEED0, "M5", 10.0, S2_OUTAGE_FRAC, name, runs)
    zero = E7.build_cmd(E7.SEED0, "M5", 10.0, 0.0, name, runs)
    assert float(_flag(dflt, "--outage-frac")) == S2_OUTAGE_FRAC
    assert float(_flag(zero, "--outage-frac")) == 0.0
    assert _flag(zero, "--run-id") == name  # run dir name does not depend on the outage setting
    strip = lambda c: [x for i, x in enumerate(c) if c[max(i - 1, 0)] != "--outage-frac" and x != "--outage-frac"]  # noqa: E731
    assert strip(dflt) == strip(zero)  # nothing else differs


def test_e7_csv_append_keeps_old_header(tmp_path):
    f = tmp_path / "l2_runs.csv"
    f.write_text("seed,arm\n1,M0\n")
    E7.append_row(f, dict(seed=2, arm="M5", outage_frac=S2_OUTAGE_FRAC))
    assert E7.done_set(f) == {(1, "M0"), (2, "M5")}
    with pytest.raises(RuntimeError):
        E7.append_row(f, dict(seed=3, arm="M5", outage_frac=0.0))
    g = tmp_path / "new.csv"
    E7.append_row(g, dict(seed=3, arm="M5", outage_frac=0.0))
    assert "outage_frac" in g.read_text().splitlines()[0]
