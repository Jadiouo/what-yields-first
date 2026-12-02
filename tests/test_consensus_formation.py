import numpy as np

from mrdc.controllers.consensus import ConsensusController
from mrdc.controllers.formation import (
    FormationController,
    circle_offsets,
    line_offsets,
    v_offsets,
)
from mrdc.graph import disk_graph, fiedler_value, fixed_graph, is_connected
from mrdc.metrics import disagreement, fit_decay_rate, predicted_decay_rate, shape_error
from mrdc.sim import Simulation, random_positions


def connected_adj(n=10, seed=0):
    x0 = random_positions(n, 10.0, seed)
    for r in np.arange(3.0, 20.0, 0.5):
        adj = disk_graph(x0, r)
        if is_connected(adj):
            return x0, adj
    raise AssertionError


def test_consensus_converges_to_initial_average():
    x0, adj = connected_adj()
    sim = Simulation(x0, lambda i: ConsensusController(), fixed_graph(adj), dt=0.02)
    traj = sim.run(3000)
    np.testing.assert_allclose(traj.states[-1], np.tile(x0.mean(0), (10, 1)), atol=1e-6)


def test_average_conserved_every_step_undirected():
    x0, adj = connected_adj(8, 1)
    traj = Simulation(x0, lambda i: ConsensusController(), fixed_graph(adj), dt=0.02).run(200)
    means = traj.states.mean(axis=1)
    np.testing.assert_allclose(means, np.tile(x0.mean(0), (201, 1)), atol=1e-10)


def test_disconnected_components_converge_separately():
    # two clusters far apart: each must reach its own mean, not the global one
    a = np.array([[0, 0], [1, 0], [0, 1.0]])
    b = np.array([[20, 20], [21, 20], [20, 22.0]])
    x0 = np.vstack([a, b])
    adj = disk_graph(x0, 3.0)
    assert not is_connected(adj)
    traj = Simulation(x0, lambda i: ConsensusController(), fixed_graph(adj), dt=0.05).run(1500)
    np.testing.assert_allclose(traj.states[-1][:3], np.tile(a.mean(0), (3, 1)), atol=1e-6)
    np.testing.assert_allclose(traj.states[-1][3:], np.tile(b.mean(0), (3, 1)), atol=1e-6)


def test_measured_rate_matches_lambda2_prediction_on_frozen_graph():
    x0, adj = connected_adj(15, 2)
    eps = 0.02
    traj = Simulation(x0, lambda i: ConsensusController(), fixed_graph(adj), dt=eps).run(6000)
    r, _ = fit_decay_rate(disagreement(traj.states))
    assert abs(r / predicted_decay_rate(fiedler_value(adj), eps) - 1) < 0.02


def test_too_large_step_diverges_small_step_converges():
    x0, adj = connected_adj(10, 3)
    lam_max = np.linalg.eigvalsh(np.diag(adj.sum(1)) - adj)[-1]
    dis = {}
    for name, eps in {"ok": 0.9 * 2 / lam_max, "bad": 1.1 * 2 / lam_max}.items():
        tr = Simulation(x0, lambda i: ConsensusController(), fixed_graph(adj), dt=eps).run(100)
        dis[name] = disagreement(tr.states)
    assert dis["ok"][-1] < dis["ok"][0] * 1e-2
    assert dis["bad"][-1] > dis["bad"][0] * 1e2


def test_shape_error_ignores_translation():
    p = line_offsets(5)
    pos = (p + np.array([3.0, -2.0]))[None]
    assert shape_error(pos, p)[0] < 1e-12
    assert shape_error((p * 1.5)[None], p)[0] > 0.1


def test_formation_reaches_shape_up_to_translation():
    x0, adj = connected_adj(8, 4)
    for offsets in (line_offsets(8), circle_offsets(8), v_offsets(8)):
        sim = Simulation(
            x0, lambda i: FormationController(offsets), fixed_graph(adj), dt=0.02
        )
        traj = sim.run(3000)
        err = shape_error(traj.states, offsets)
        assert err[0] > 0.5 and err[-1] < 1e-6
        # translation is the conserved mean of (x - p): centroid never moves
        np.testing.assert_allclose(
            traj.states[-1].mean(0), x0.mean(0), atol=1e-9
        )  # offsets are centred, so c = mean(x0)
