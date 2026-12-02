"""E5 remedies: M2, M1-p99, D, M5 (bidirectional), M6, M5+M6, P (docs/e5-additions-draft.md s2).
Hand-made messages use dyadic numbers so that exact equality (not allclose) is meaningful."""
import numpy as np
import pytest

from mrdc.comm import DelayChannel, LogNormal, compose
from mrdc.controllers.base import Controller
from mrdc.controllers.cbf import D, M0, M1, M1P99, M2, M5, M6, SafetyFilter
from mrdc.e5_channels import aligned_channel
from mrdc.graph import disk_graph
from mrdc.messages import NeighborMsg
from mrdc.scenarios import make_scenario
from mrdc.sim import Simulation, channel_probe

D_SAFE, V_MAX, GAMMA = 0.5, 1.0, 2.0


class GoTo(Controller):
    def __init__(self, goal):
        self.goal = np.asarray(goal, float)

    def compute(self, self_id, self_state, neighbor_msgs, t):
        return 1.0 * (self.goal - np.asarray(self_state, float)[:2])


def mk(j, p, stamp, u=(0.0, 0.0), a_rep=None, t_rep=None):
    return NeighborMsg(id=j, state=np.asarray(p, float), u_prev=np.asarray(u, float), stamp=stamp,
                       a_ji_rep=a_rep, t_rep=t_rep)


def filt(mitigation, goal=(2.0, 0.0), **kw):
    return SafetyFilter(GoTo(goal), D_SAFE, V_MAX, gamma=GAMMA, mitigation=mitigation, **kw)


# ============================================================================== M2
def test_m2_extrapolates_exactly_with_dyadic_numbers():
    m = mk(1, [1.0, 2.0], stamp=0.5, u=[0.5, -0.25])
    prep = M2().prepare(np.zeros(2), [m], 1.5, D_SAFE)  # age 1.0
    assert np.array_equal(prep.positions, [[1.5, 1.75]])
    assert np.array_equal(prep.d_safe, [D_SAFE])


def test_m2_error_is_zero_for_constant_velocity_neighbours_with_known_age():
    """(e) Two robots keep a constant velocity; after the first held control every message extrapolated
    to the receiver's clock equals the neighbour's true position (error 0 up to round-off)."""
    v = np.array([[0.3, 0.1], [-0.2, 0.4], [0.1, -0.3]])
    x0 = np.array([[0.0, 0.0], [5.0, 0.0], [0.0, 5.0]])
    errs, spy_log = [], []

    class Const(Controller):
        def __init__(self, vel):
            self.vel = vel

        def compute(self, self_id, self_state, neighbor_msgs, t):
            spy_log.append((self_id, t, list(neighbor_msgs)))
            return self.vel

    t_c = 0.05
    sim = Simulation(x0, lambda i: Const(v[i]), lambda p: disk_graph(p, 100.0),
                     channel=compose(DelayChannel(LogNormal(0.004, 0.6), prime_initial=True)),
                     dt_sim=0.001, control_period=t_c, phase="random", v_max=None, seed=4)
    sim.run(40)
    ph = sim.phase
    n_checked = 0
    for i, t, msgs in spy_log:
        pos = M2().prepare(x0[i], msgs, t, D_SAFE).positions
        for k, m in enumerate(msgs):
            if m.stamp < ph[m.id] + t_c - 1e-9:  # before sender's first held control: u_prev is still 0
                continue
            truth = x0[m.id] + v[m.id] * (t - ph[m.id])
            errs.append(np.abs(pos[k] - truth).max())
            n_checked += 1
    assert n_checked > 100 and max(errs) < 1e-12


def test_m2_differs_from_m0_when_neighbour_is_moving():
    msgs = [mk(1, [0.9, 0.0], stamp=0.0, u=[-2.0, 0.0])]
    p0 = M0().prepare(np.zeros(2), msgs, 0.2, D_SAFE).positions
    p2 = M2().prepare(np.zeros(2), msgs, 0.2, D_SAFE).positions
    assert p0[0, 0] == 0.9 and p2[0, 0] == pytest.approx(0.5)


# =========================================================================== M1-p99 / D
def test_m1_p99_margin_is_two_vmax_p99():
    prep = M1P99(V_MAX, 0.07).prepare(np.zeros(2), [mk(1, [1, 0], 0.0)], 0.0, D_SAFE)
    assert prep.d_safe[0] == D_SAFE + 2.0 * V_MAX * 0.07
    assert M1P99(V_MAX, 0.07).name == "M1-p99"
    assert np.array_equal(prep.d_safe, M1(V_MAX, 0.07).prepare(np.zeros(2), [mk(1, [1, 0], 0.0)], 0.0, D_SAFE).d_safe)


def test_d_only_inflates_d_safe_and_equals_a_bigger_filter_d_safe_bitwise():
    delta = 0.125
    msgs = [mk(1, [0.7, 0.1], 0.0), mk(2, [-0.2, 0.8], 0.0)]
    prep = D(delta).prepare(np.zeros(2), msgs, 0.3, D_SAFE)
    assert np.array_equal(prep.d_safe, [D_SAFE + delta] * 2)
    assert np.array_equal(prep.positions, M0().prepare(np.zeros(2), msgs, 0.3, D_SAFE).positions)
    a = filt(D(delta)).compute(0, np.zeros(2), msgs, 0.3)
    b = SafetyFilter(GoTo((2.0, 0.0)), D_SAFE + delta, V_MAX, gamma=GAMMA).compute(0, np.zeros(2), msgs, 0.3)
    assert np.array_equal(a, b)
    with pytest.raises(ValueError):
        D(-0.1)


# ================================================================================ M5
M5_KW = dict(v_max=V_MAX, a_max=0.1, a_cap=0.5)


def _d(msgs, t, **kw):
    return M5(**{**M5_KW, **kw}).prepare(np.zeros(2), msgs, t, D_SAFE)


def test_m5_rule1_normal():
    p = _d([mk(1, [1, 0], stamp=0.5, a_rep=0.25, t_rep=0.4)], 0.75, a_max=1.0)
    assert p.d_safe[0] == D_SAFE + V_MAX * (0.25 + 0.25) and p.n_rep_missing == p.n_never_heard == 0


def test_m5_rule2_stale_report_adds_the_age():
    p = _d([mk(1, [1, 0], stamp=0.5, a_rep=0.0625, t_rep=0.25)], 0.75)  # A_ij = 0.25 > a_max = 0.1
    assert p.d_safe[0] == D_SAFE + V_MAX * (0.25 + (0.0625 + 0.25))


def test_m5_rule3_missing_fields_fall_back_to_symmetric_and_are_counted():
    p = _d([mk(1, [1, 0], stamp=0.5)], 0.75, a_max=1.0)
    assert p.d_safe[0] == D_SAFE + V_MAX * (0.25 + 0.25) and p.n_rep_missing == 1
    # a_ji_rep without t_rep is not a report either
    p = _d([mk(1, [1, 0], stamp=0.5, a_rep=0.0625)], 0.75, a_max=1.0)
    assert p.d_safe[0] == D_SAFE + V_MAX * (0.25 + 0.25) and p.n_rep_missing == 1


def test_m5_rule4_neighbour_never_heard_us_gets_a_cap_and_is_counted_apart():
    p = _d([mk(1, [1, 0], stamp=0.5, a_rep=None, t_rep=0.4)], 0.75, a_max=1.0)
    assert p.d_safe[0] == D_SAFE + V_MAX * (0.25 + 0.5) and p.n_never_heard == 1 and p.n_rep_missing == 0


def test_m5_filter_counts_go_to_stats_not_to_n_infeasible():
    f = filt(M5(**M5_KW))
    f.compute(0, np.zeros(2), [mk(1, [3, 0], stamp=0.0), mk(2, [0, 3], 0.0, a_rep=None, t_rep=0.0)], 0.0)
    assert f.stats.n_rep_missing == 1 and f.stats.n_never_heard == 1 and f.stats.n_infeasible == 0


def test_m5_with_fixed_age_equals_the_matching_fixed_margin_bitwise():
    """(c) A_ij = A_ji = A for every neighbour: d_ij = d_safe + v_max*2A = M1 with tau_hat = A."""
    A = 0.0625
    msgs = [mk(1, [0.75, 0.125], stamp=1.0 - A, a_rep=A, t_rep=0.9), mk(2, [-0.5, 0.75], stamp=1.0 - A, a_rep=A, t_rep=0.9)]
    pa = M5(V_MAX, a_max=1.0, a_cap=2.0).prepare(np.zeros(2), msgs, 1.0, D_SAFE)
    pb = M1(V_MAX, A).prepare(np.zeros(2), msgs, 1.0, D_SAFE)
    assert np.array_equal(pa.d_safe, pb.d_safe) and np.array_equal(pa.positions, pb.positions)
    ua, ub = filt(M5(V_MAX, 1.0, 2.0)), filt(M1(V_MAX, A))
    for f in (ua, ub):
        f.u = f.compute(0, np.zeros(2), msgs, 1.0)
    assert np.array_equal(ua.u, ub.u)
    assert (ua.stats.n_solves, ua.stats.n_infeasible, ua.stats.n_modified) == \
           (ub.stats.n_solves, ub.stats.n_infeasible, ub.stats.n_modified)


def _full_graph_sim(mitigation_for, channel, phase, seed=3, n=6, steps=80, t_c=0.05, record=None):
    sc = make_scenario("swap", n, seed, d_safe=D_SAFE, v_max=V_MAX)
    filters = []

    def factory(i):
        f = SafetyFilter(sc.nominal(i), D_SAFE, V_MAX, gamma=5.0, mitigation=mitigation_for(i))
        filters.append(f)
        return f

    sim = Simulation(sc.x0, factory, lambda p: disk_graph(p, 100.0), channel=channel, dt_sim=0.001,
                     control_period=t_c, phase=phase, v_max=V_MAX, seed=seed)
    return sim.run(steps), filters


def test_m5_at_age_zero_equals_m0_with_reports_flowing_bitwise():
    """(c) Sync clocks, zero delay: every age is 0, reports are 0, static complete graph -> M5 == M0 exactly."""
    ref, fr = _full_graph_sim(lambda i: M0(), DelayChannel(0.0, prime_initial=True), None)
    out, fo = _full_graph_sim(lambda i: M5(V_MAX, 0.1, 0.5), DelayChannel(0.0, prime_initial=True), None)
    assert np.array_equal(out.states, ref.states)
    assert [(f.stats.n_solves, f.stats.n_infeasible, f.stats.n_modified) for f in fo] == \
           [(f.stats.n_solves, f.stats.n_infeasible, f.stats.n_modified) for f in fr]
    assert sum(f.stats.n_rep_missing for f in fo) == len(fo) * (len(fo) - 1)  # only the first step has no report yet
    assert sum(f.stats.n_never_heard for f in fo) == 0


def test_reports_ride_the_messages_end_to_end():
    """a_ji_rep / t_rep that i receives are exactly the ages j used at j's computation instant t_rep."""
    used = {}  # (j, t) -> {i: age}

    class Spy(M5):
        def __init__(self, me):
            super().__init__(V_MAX, 0.1, 0.5)
            self.me, self.seen = me, []

        def prepare(self, s, msgs, t, d):
            used[(self.me, t)] = {m.id: m.age(t) for m in msgs}
            self.seen.append((t, list(msgs)))
            return super().prepare(s, msgs, t, d)

    spies = {}

    def mit(i):
        spies[i] = Spy(i)
        return spies[i]

    ch = compose(DelayChannel(LogNormal(0.004, 0.6), prime_initial=True))
    _full_graph_sim(mit, ch, "random", steps=60)
    checked = 0
    for i, sp in spies.items():
        for t, msgs in sp.seen:
            for m in msgs:
                if m.t_rep is None:
                    continue
                exp = used[(m.id, m.t_rep)].get(i)
                assert m.a_ji_rep == exp and m.t_rep <= m.stamp + 1e-9 + 0.05
                checked += 1
    assert checked > 200


# ================================================================================ M6
def test_m6_not_triggered_at_or_below_a_max_and_switched_above():
    """(d) A < A_max and A == A_max: M0 row (spec: 'A_ij <= A_max -> as M0'); A > A_max: ghost row."""
    mit = M6(V_MAX, a_max=0.125, a_cap=0.5)
    for age, ghost in [(0.0625, False), (0.125, False), (0.1875, True)]:
        m = mk(1, [1.0, 0.0], stamp=1.0 - age)
        prep = mit.prepare(np.zeros(2), [m], 1.0, D_SAFE)
        assert (prep.one_sided is not None and bool(prep.one_sided[0])) is ghost
        if not ghost:
            assert np.array_equal(prep.d_safe, [D_SAFE])
    f0, f6 = filt(M0()), filt(mit)
    m = mk(1, [1.0, 0.0], stamp=1.0 - 0.0625)
    assert np.array_equal(f0.compute(0, np.zeros(2), [m], 1.0), f6.compute(0, np.zeros(2), [m], 1.0))
    assert f6.stats.n_ghost == 0
    f6.compute(0, np.zeros(2), [mk(1, [1.0, 0.0], stamp=0.8125)], 1.0)  # age 0.1875
    assert f6.stats.n_ghost == 1 and f6.stats.n_rows == 2


def test_m6_row_matches_the_derivation_and_radius_is_capped():
    mit = M6(V_MAX, a_max=0.125, a_cap=0.25)
    f = filt(mit)
    p = np.array([0.0, 0.0])
    msgs = [mk(1, [1.0, 0.0], stamp=1.0 - 1.0)]  # age 1.0 -> capped at 0.25
    prep = mit.prepare(p, msgs, 1.0, D_SAFE)
    assert prep.d_safe[0] == D_SAFE + V_MAX * 0.25
    G, b = f._constraints(p, prep)
    D_hat = p - np.array([1.0, 0.0])
    h_hat = D_hat @ D_hat - (D_SAFE + V_MAX * 0.25) ** 2
    assert np.array_equal(G[0], -2.0 * D_hat)
    assert b[0] == pytest.approx(GAMMA * h_hat - 2.0 * np.linalg.norm(D_hat) * V_MAX)


def test_m6_row_is_sufficient_against_the_worst_case_neighbour():
    """Any u satisfying the ghost row keeps d/dt h_hat >= -gamma h_hat for EVERY neighbour velocity ||u_j|| <= v_max."""
    rng = np.random.default_rng(0)
    mit = M6(V_MAX, a_max=0.0, a_cap=1.0)
    f = filt(mit)
    for _ in range(200):
        pj = rng.uniform(-2, 2, 2)
        if np.linalg.norm(pj) < 0.8:
            continue
        prep = mit.prepare(np.zeros(2), [mk(1, pj, stamp=0.0)], 0.25, D_SAFE)
        G, b = f._constraints(np.zeros(2), prep)
        Dh = -pj
        h = Dh @ Dh - prep.d_safe[0] ** 2
        u = rng.uniform(-1, 1, 2)
        if (G @ u)[0] > b[0]:
            continue
        for th in np.linspace(0, 2 * np.pi, 25):
            uj = V_MAX * np.array([np.cos(th), np.sin(th)])
            assert 2 * Dh @ (u - uj) >= -GAMMA * h - 1e-9


def test_m5_plus_m6_equals_m5_when_all_ages_below_a_max_and_one_row_per_neighbour_otherwise():
    both, only = M5(V_MAX, 0.125, 0.5, m6=True), M5(V_MAX, 0.125, 0.5)
    young = [mk(1, [1.0, 0.0], stamp=0.9375, a_rep=0.0625, t_rep=0.9), mk(2, [0.0, 1.0], stamp=0.9375, a_rep=0.0625, t_rep=0.9)]
    fa, fb = filt(both), filt(only)
    assert np.array_equal(fa.compute(0, np.zeros(2), young, 1.0), fb.compute(0, np.zeros(2), young, 1.0))
    assert fa.stats.n_ghost == 0
    mixed = [young[0], mk(2, [0.0, 1.0], stamp=0.5, a_rep=0.0625, t_rep=0.4)]  # neighbour 2: age 0.5 > a_max
    pb = both.prepare(np.zeros(2), mixed, 1.0, D_SAFE)
    G, b = fa._constraints(np.zeros(2), pb)
    assert G.shape[0] == 2 and list(pb.one_sided) == [False, True]
    assert pb.d_safe[1] == D_SAFE + V_MAX * 0.5  # ghost radius uses min(A, A_cap) = A_cap here, NOT the M5 margin
    D_hat = np.array([0.0, -1.0])
    assert b[1] == pytest.approx(GAMMA * (D_hat @ D_hat - pb.d_safe[1] ** 2) - 2.0 * V_MAX)
    assert b[0] == pytest.approx(0.5 * GAMMA * ((np.array([-1.0, 0.0]) @ np.array([-1.0, 0.0])) - pb.d_safe[0] ** 2))


# ================================================================================== P
def test_p_aligned_publication_gives_constant_age_delta_and_beats_random_phase():
    t_c, delta, n = 0.05, 0.01, 4
    ch, ph = aligned_channel([DelayChannel(0.004)], t_c, delta)
    ages = [t - m.stamp for t, r, box in channel_probe(ch, n, 3.0, t_c, phase=ph) if t > 0.5 for m in box]
    assert len(ages) > 100 and np.allclose(ages, delta, atol=1e-9)
    rnd = [t - m.stamp for t, r, box in channel_probe(DelayChannel(0.004), n, 3.0, t_c,
                                                       phase=np.random.default_rng(1).uniform(0, t_c, n)) if t > 0.5 for m in box]
    assert np.mean(rnd) > 2 * np.mean(ages)  # ~ T_c/2 + tau  vs  delta


def test_p_without_the_delay_is_worse_than_random_phase():
    """Aligning the grid but computing at the grid instant: messages arrive just after -> age = T_c (the experiment plan E5)."""
    t_c, n = 0.05, 4
    ch, ph = aligned_channel([DelayChannel(0.004)], t_c, 0.0)
    ages = [t - m.stamp for t, r, box in channel_probe(ch, n, 3.0, t_c, phase=ph) if t > 0.5 for m in box]
    assert np.allclose(ages, t_c, atol=1e-9)
    with pytest.raises(ValueError):
        aligned_channel([], t_c, t_c)
