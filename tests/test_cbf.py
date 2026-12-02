import numpy as np
import pytest

from mrdc.controllers.base import Controller
from mrdc.controllers.cbf import M0, M1, M4, SafetyFilter
from mrdc.controllers.consensus import ConsensusController
from mrdc.graph import disk_graph
from mrdc.messages import NeighborMsg
from mrdc.metrics import safety_report, segment_min_distances
from mrdc.sim import Simulation, random_positions

D_SAFE, V_MAX, DT = 0.5, 1.0, 0.05


class GoTo(Controller):
    """Nominal controller that ignores neighbours: u = k (goal_i - x_i)."""

    def __init__(self, goals, k=2.0):
        self.goals, self.k = np.asarray(goals, float), k

    def compute(self, self_id, self_state, neighbor_msgs, t):
        return self.k * (self.goals[self_id] - self_state)


def msg(j, p, t=0.0):
    return NeighborMsg(id=j, state=np.asarray(p, float), u_prev=np.zeros(2), stamp=t)


def run_filtered(x0, nominal_factory, steps, radius=100.0, **kw):
    sim = Simulation(
        x0,
        lambda i: SafetyFilter(nominal_factory(i), D_SAFE, V_MAX, gamma=1.0, **kw),
        lambda p: disk_graph(p, radius),
        dt=DT,
        v_max=V_MAX,
    )
    return sim.run(steps)


def test_head_on_two_robots_do_not_collide():
    x0 = np.array([[-2.0, 0.0], [2.0, 0.0]])
    goals = x0[::-1]  # swap places, exactly head-on (symmetric: may stall, must not collide)
    traj = run_filtered(x0, lambda i: GoTo(goals), 400)
    rep = safety_report(traj.states, D_SAFE)
    assert not rep["violated"] and rep["min_distance"] >= D_SAFE - 1e-9


def separated_start(n, size, seed, min_sep):
    """Random start with every pair >= min_sep apart (the filter preserves safety, it
    cannot repair a start that is already unsafe)."""
    rng = np.random.default_rng(seed)
    pts = []
    while len(pts) < n:
        c = rng.uniform(0.0, size, 2)
        if all(np.linalg.norm(c - q) >= min_sep for q in pts):
            pts.append(c)
    return np.array(pts)


def test_rendezvous_many_robots_zero_violations():
    for seed in range(5):
        x0 = separated_start(10, 4.0, seed, 1.5 * D_SAFE)
        traj = run_filtered(x0, lambda i: ConsensusController(gain=0.5), 300)
        rep = safety_report(traj.states, D_SAFE)
        assert rep["n_violations"] == 0, seed
        # sanity: they really did gather (otherwise "no violation" would be vacuous)
        assert segment_min_distances(traj.states).min() < 1.2 * D_SAFE


def test_filter_is_identity_without_conflict():
    f = SafetyFilter(GoTo([[1.0, 0.0]], k=0.5), D_SAFE, V_MAX)
    state = np.zeros(2)
    far = [msg(1, [5.0, 5.0])]
    u = f.compute(0, state, far, 0.0)
    np.testing.assert_allclose(u, [0.5, 0.0], atol=1e-9)
    assert f.stats.n_modified == 0 and f.stats.n_infeasible == 0
    assert len(f.stats.solve_times) == 1


def test_filter_modifies_when_approaching():
    f = SafetyFilter(GoTo([[1.0, 0.0]], k=1.0), D_SAFE, V_MAX)
    u = f.compute(0, np.zeros(2), [msg(1, [0.55, 0.0])], 0.0)  # neighbour right in the way
    assert u[0] < 1.0 and f.stats.n_modified == 1


def _boxed_in():
    # neighbours on both sides, both already inside d_safe (h < 0): no u satisfies both rows
    return np.zeros(2), [msg(1, [0.1, 0.0]), msg(2, [-0.1, 0.0])]


def test_infeasible_triggers_and_records_slack_fallback():
    f = SafetyFilter(GoTo([[1.0, 0.3]], k=1.0), D_SAFE, V_MAX, fallback="slack")
    u = f.compute(0, *_boxed_in(), 0.0)
    assert f.stats.n_infeasible == 1 and f.stats.n_solves == 1
    assert np.all(np.isfinite(u)) and np.linalg.norm(u) <= V_MAX + 1e-9


def test_infeasible_stop_fallback_returns_zero():
    f = SafetyFilter(GoTo([[1.0, 0.3]], k=1.0), D_SAFE, V_MAX, fallback="stop")
    u = f.compute(0, *_boxed_in(), 0.0)
    assert f.stats.n_infeasible == 1
    np.testing.assert_array_equal(u, [0.0, 0.0])


def test_slack_fallback_moves_away_from_single_violated_neighbour():
    # one neighbour inside d_safe but the box can still satisfy the row -> feasible, flees
    f = SafetyFilter(GoTo([[0.0, 0.0]]), D_SAFE, V_MAX)
    u = f.compute(0, np.zeros(2), [msg(1, [0.3, 0.0])], 0.0)
    assert f.stats.n_infeasible == 0 and u[0] < 0


def test_segment_metric_catches_crossing_between_samples():
    # two robots swap sides in ONE step: 2 m apart at both samples, they meet in between
    pos = np.array([[[-1.0, 0.0], [1.0, 0.0]], [[1.0, 0.0], [-1.0, 0.0]]])
    assert np.linalg.norm(pos[:, 0] - pos[:, 1], axis=1).min() == pytest.approx(2.0)
    rep = safety_report(pos, D_SAFE)
    assert rep["violated"] and rep["min_distance"] == pytest.approx(0.0, abs=1e-12)
    assert rep["n_violations"] == 1 and rep["n_violating_pairs"] == 1


def test_segment_metric_clean_run_and_endpoint_clamp():
    pos = np.array([[[0.0, 0.0], [3.0, 0.0]], [[0.0, 0.0], [2.0, 0.0]]])  # approaching, ends at 2
    rep = safety_report(pos, D_SAFE)
    assert rep["min_distance"] == pytest.approx(2.0) and not rep["violated"]


def test_mitigation_hooks():
    prep = M1(v_max=1.0, tau_hat=0.2).prepare(np.zeros(2), [msg(1, [1.0, 0.0])], 0.0, 0.5)
    np.testing.assert_allclose(prep.d_safe, [0.5 + 2 * 1.0 * 0.2])
    np.testing.assert_allclose(M0().prepare(np.zeros(2), [], 0.0, 0.5).positions.shape, (0, 2))
    with pytest.raises(NotImplementedError):
        M4().prepare(np.zeros(2), [], 0.0, 0.5)  # M2 is implemented now (tests/test_e5_remedies.py)


# ------------------------------------------------------------------ alpha = "cubic" (A5f)
def test_alpha_default_is_linear_and_rows_differ():
    f_lin = SafetyFilter(GoTo(np.zeros((2, 2))), D_SAFE, V_MAX, gamma=4.0)
    f_cub = SafetyFilter(GoTo(np.zeros((2, 2))), D_SAFE, V_MAX, gamma=4.0, alpha="cubic")
    assert f_lin.alpha == "linear"
    prep = M0().prepare(np.zeros(2), [msg(1, [1.0, 0.0])], 0.0, D_SAFE)
    h = 1.0 - D_SAFE**2
    _, b_lin = f_lin._constraints(np.zeros(2), prep)
    _, b_cub = f_cub._constraints(np.zeros(2), prep)
    assert b_lin[0] == pytest.approx(0.5 * 4.0 * h)
    assert b_cub[0] == pytest.approx(0.5 * 4.0 * h**3)
    with pytest.raises(ValueError):
        SafetyFilter(GoTo(np.zeros((2, 2))), D_SAFE, V_MAX, alpha="quadratic")


@pytest.mark.parametrize("gamma", [1.0, 10.0, 100.0])
def test_cubic_ideal_conditions_zero_violations(gamma):
    # fresh information, synchronous clocks: the guarantee must survive the cubic class-K function
    for seed in range(3):
        x0 = separated_start(10, 4.0, seed, 1.5 * D_SAFE)
        sim = Simulation(
            x0, lambda i: SafetyFilter(ConsensusController(gain=0.5), D_SAFE, V_MAX, gamma=gamma, alpha="cubic"),
            lambda p: disk_graph(p, 100.0), dt=DT, v_max=V_MAX)
        rep = safety_report(sim.run(300).states, D_SAFE)
        assert rep["n_violations"] == 0, (gamma, seed)
        assert rep["min_distance"] < 1.4 * D_SAFE  # they really did gather (cubic, gamma=1 is slow near the boundary)
