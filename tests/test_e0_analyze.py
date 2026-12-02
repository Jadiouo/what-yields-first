"""experiments/e0_analyze.py on synthetic logs (no rclpy needed)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

SPEC = importlib.util.spec_from_file_location(
    "e0_analyze", Path(__file__).resolve().parents[1] / "experiments" / "e0_analyze.py")
e0 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(e0)

MS = 10**6
TC = 50 * MS


def fake(phases_ms, transport_ms=1.0, drop=(), n_ticks=40, t_start=10**12):
    """Robots publish at their tick (stamp = send = tick time), then compute. A message arrives
    ``transport_ms`` after sending (or never, for (sender, seq) in ``drop``). The receiver uses
    the newest ARRIVED message of each neighbour."""
    n = len(phases_ms)
    ticks = {i: t_start + int(phases_ms[i] * MS) + np.arange(n_ticks) * TC for i in range(n)}
    pub = {i: np.column_stack([np.arange(n_ticks), ticks[i], ticks[i], ticks[i], ticks[i]]).astype(float)
           for i in range(n)}
    tick_log, use = {}, {}
    for i in range(n):
        tick_log[i] = np.column_stack([np.arange(n_ticks), ticks[i], ticks[i], ticks[i], np.full(n_ticks, n - 1),
                                       np.zeros(n_ticks), ticks[i], np.zeros(n_ticks), np.zeros(n_ticks)]).astype(float)
        rows = []
        for k, tk in enumerate(ticks[i]):
            for j in range(n):
                if j == i:
                    continue
                arrived = [(s, p) for s, p in enumerate(ticks[j]) if (j, s) not in drop and p + transport_ms * MS <= tk]
                if arrived:
                    s, p = arrived[-1]
                    rows.append([k, j, s, p, p, p + transport_ms * MS, tk, tk + 2 * MS])  # qp_end = tick + 2 ms
        use[i] = np.array(rows, float)
    return pub, tick_log, use


def fake_states(pub, n_ticks_u=None):
    """State logs: every robot holds u = (1, 0) m/s from its first tick; rows (t, x, y, ux, uy)."""
    out = {}
    for i, p in pub.items():
        t = p[:, 2]
        out[i] = np.column_stack([t, 10.0 * i + (t - t[0]) / 1e9, np.zeros(len(t)), np.ones(len(t)), np.zeros(len(t))])
    return out


def table(pub, use):
    return e0.concat_tables([e0.age_table(use[i], pub, i) for i in use])


def test_phase_complement_and_zero_extra():
    pub, tick, use = fake([0, 20])
    tab = table(pub, use)
    assert np.all(tab["extra"] >= -1e-12) and np.allclose(tab["extra"], 0)
    assert tab["ordered"].all()
    sums = e0.pair_phase_sums(tick, tab, 0.05)
    assert len(sums) > 30 and np.allclose(sums, 0.05, atol=1e-9)  # a0_ij + a0_ji = T_c


def test_age_equals_phase_offset():
    pub, tick, use = fake([0, 20], transport_ms=1.0)
    tab = table(pub, use)
    m = (tab["i"] == 1) & (tab["j"] == 0)
    assert np.allclose(tab["A"][m], 0.020)  # i=1 ticks 20 ms after j's publish
    m = (tab["i"] == 0) & (tab["j"] == 1)
    assert np.allclose(tab["A"][m], 0.030)


def test_late_message_gives_extra_age_of_one_period():
    # transport slower than the 20 ms phase gap: robot 1 misses robot 0's newest message
    pub, tick, use = fake([0, 20], transport_ms=25.0)
    tab = table(pub, use)
    m = (tab["i"] == 1) & (tab["j"] == 0)
    assert np.allclose(tab["a0"][m], 0.020)  # counterfactual: instantaneous transport
    assert np.allclose(tab["extra"][m], 0.050)  # one T_c extra, not 25 ms
    assert np.allclose(tab["A"][m], 0.070)


def test_dropped_message_adds_period():
    pub, tick, use = fake([0, 20], drop={(0, 10)})
    tab = table(pub, use)
    m = (tab["i"] == 1) & (tab["j"] == 0) & (tab["k"] == 10)
    assert np.allclose(tab["extra"][m], 0.050)


def test_grid_spread_and_quantiles():
    pub = {0: np.array([[0, 0, 100, 0, 0], [1, 50 * MS, 50 * MS + 300, 0, 0]], float),
           1: np.array([[0, 0, 400, 0, 0], [1, 50 * MS, 50 * MS + 100, 0, 0]], float)}
    sp = e0.grid_spread(pub, 0, 0.05, 0, 10**9)
    assert np.allclose(sp, [300e-9, 200e-9])
    assert e0.q([1, 2, 3, np.nan])["n"] == 3


def test_phase_drift_detects_slide():
    k = np.arange(200)
    planned = k * TC
    actual = planned + (k * 0.01 * MS).astype(int)  # slides 10 us per tick
    tick = np.column_stack([k, planned, actual, np.zeros(200)]).astype(float)
    d = e0.phase_drift(tick, 0.05, ref_s=1.0)
    assert d["max_abs_drift"] == pytest.approx(199 * 0.01e-3, rel=0.05)


def test_a_qp_and_ordering_include_qp_end():
    pub, tick, use = fake([0, 20])
    tab = table(pub, use)
    assert np.allclose(tab["A_qp"] - tab["A"], 0.002)
    assert tab["ordered"].all()


def test_extra_positive_fraction_and_per_pair():
    pub, tick, use = fake([0, 20], drop={(0, 10), (0, 11)})
    tab = table(pub, use)
    pp = e0.per_pair(tab, 2)
    r10 = (pp["i"] == 1) & (pp["j"] == 0)
    r01 = (pp["i"] == 0) & (pp["j"] == 1)
    assert pp["extra_pos"][r01][0] == 0.0  # the other direction is untouched
    assert 0 < pp["extra_pos"][r10][0] < 0.2  # two dropped messages -> a few late ticks only
    assert pp["A_mean"][r10][0] > pp["A_mean"][r01][0] - 0.011  # age 0.020+ vs 0.030: sanity of grouping
    assert pp["count"].sum() == len(tab["A"])
    assert (tab["extra"] > e0.EXTRA_EPS).mean() > 0


def test_aligned_zero_extra_when_delta_exceeds_transport():
    # aligned: all publish at the grid, compute at grid + 10 ms; transport 1 ms -> never late
    n_ticks, t_start = 30, 10**12
    grid = t_start + np.arange(n_ticks) * TC
    pub = {i: np.column_stack([np.arange(n_ticks), grid, grid, grid, grid + 20_000]).astype(float) for i in range(2)}
    rows = []
    for k, g in enumerate(grid):
        rows.append([k, 0, k, g, g + 20_000, g + 1 * MS, g + 10 * MS, g + 12 * MS])
    tab = e0.age_table(np.array(rows, float), pub, 1)
    assert np.allclose(tab["a0"], 0.010) and np.allclose(tab["extra"], 0) and np.allclose(tab["A"], 0.010)
    # transport longer than delta -> the receiver still holds the previous message (extra = T_c)
    rows = [[k, 0, k - 1, g - TC, g - TC + 20_000, g - TC + 15 * MS, g + 10 * MS, g + 12 * MS] for k, g in enumerate(grid) if k]
    tab = e0.age_table(np.array(rows, float), pub, 1)
    assert np.allclose(tab["extra"], 0.050)


def test_reconstruct_positions_matches_piecewise_linear_truth():
    # robot 0 holds (1,0) from t=0, then (0,1) from t=1 s; robot 1 breakpoints at 0.5 s
    t0 = 10**12
    s0 = np.array([[t0, 0, 0, 1, 0], [t0 + 1e9, 1, 0, 0, 1]], float)
    s1 = np.array([[t0, 5, 5, 0, 0], [t0 + 0.5e9, 5, 5, -1, 0]], float)
    times, pos = e0.reconstruct_positions({0: s0, 1: s1}, t0, t0 + 2e9)
    assert np.allclose(times - t0, [0, 0.5e9, 1e9, 2e9])  # union of break points + end
    assert np.allclose(pos[:, 0], [[0, 0], [0.5, 0], [1, 0], [1, 1]])  # holds last command to t_end
    assert np.allclose(pos[:, 1], [[5, 5], [5, 5], [4.5, 5], [3.5, 5]])


def test_reconstruct_then_safety_finds_pass_through_between_ticks():
    # two robots swap sides within one segment: far apart at both samples, collide in between
    t0 = 10**12
    s0 = np.array([[t0, -1, 0, 2, 0]], float)  # moves +x at 2 m/s
    s1 = np.array([[t0, 1, 0, -2, 0]], float)
    times, pos = e0.reconstruct_positions({0: s0, 1: s1}, t0, t0 + 1e9)
    from mrdc.metrics import safety_report
    assert len(times) == 2 and np.linalg.norm(pos[0, 0] - pos[0, 1]) == pytest.approx(2.0)
    assert safety_report(pos, 0.5)["min_distance"] == pytest.approx(0.0, abs=1e-12)


def test_safety_from_run_logs_uses_scenario_d_safe():
    from mrdc.scenarios import make_scenario

    sc = make_scenario("swap", 3, 0, d_safe=0.4)
    t0 = 10**12
    states = {i: np.array([[t0, *sc.x0[i], 0.0, 0.0]], float) for i in range(3)}
    cfg = dict(scenario="swap", n=3, seed=0, d_safe=0.4, v_max=None, t0_ns=t0, duration=1.0)
    res = e0.safety({i: dict(state=states[i]) for i in states}, cfg)
    assert res["d_safe"] == 0.4 and res["penetration_max"] == 0.0 and res["min_distance"] > 0.4


def test_expected_ticks_and_flat_summary_keys():
    cfg = dict(n=2, duration=1.0, t_c=0.05, phase_mode="random", phases=[0.0, 0.025])
    assert e0.expected_ticks(cfg) == 20 + 20
    assert e0.expected_ticks(dict(cfg, phase_mode="aligned")) == 40


def test_link_loss_counts_gaps_and_dead_links():
    # 3 robots publish seq 0..9 at t = 1..10 ms; robot 1 misses seq 4 of robot 0; robot 2 never hears robot 0
    pubs = {i: np.column_stack([np.arange(10), np.zeros(10), np.zeros(10), np.zeros(10), np.arange(1, 11) * MS]).astype(float)
            for i in range(3)}

    def recv(sender, skip=()):
        return np.array([[sender, s, 0, 0, 0] for s in range(10) if s not in skip], float).reshape(-1, 5)

    robots = {
        0: dict(pub=pubs[0], recv=np.vstack([recv(1), recv(2)])),
        1: dict(pub=pubs[1], recv=np.vstack([recv(0, skip=(4,)), recv(2)])),
        2: dict(pub=pubs[2], recv=recv(1)),
    }
    r = e0.link_loss(robots, 0, 1e9)
    assert r["links"] == 6 and r["expected"] == 60
    assert r["dead_links"] == 1  # 0 -> 2
    assert r["missing"] == 10 + 1  # whole dead link + one dropped message
    assert r["lossy_links"] == 2
