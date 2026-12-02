"""A7 export: formats, locality of obs, round trip, determinism, zero safety violations."""

import json

import numpy as np
import pytest

from mrdc.export import (N_FIXED, N_PER_NEIGHBOR, Mission, build_obs, load_episode, obs_fields,
                         run_episode, save_episode)
from mrdc.messages import NeighborMsg
from mrdc.metrics import safety_report

CASES = [("formation", "line", 5), ("formation", "circle", 5), ("formation", "V", 10),
         ("navigation", "line", 10)]


@pytest.fixture(scope="module", params=CASES, ids=lambda c: f"{c[0]}-{c[1]}-{c[2]}")
def episode(request):
    task, shape, n = request.param
    return run_episode(task, n, seed=1, steps=200, shape=shape)


def test_shapes_dtypes_meta(episode, tmp_path):
    ep = episode
    n, T = ep["meta"]["N"], 200
    assert ep["states"].shape == (T, n, 2) and ep["actions"].shape == (T, n, 2)
    assert ep["obs"].shape == (T, n, ep["meta"]["obs_dim"])
    assert ep["states"].dtype == np.float64 and ep["obs"].dtype == np.float32
    assert len(ep["meta"]["obs_fields"]) == ep["meta"]["obs_dim"] == N_FIXED + N_PER_NEIGHBOR * 4
    assert np.isfinite(ep["obs"]).all() and np.isfinite(ep["actions"]).all()
    # round trip with allow_pickle=False (the npz must not need pickle)
    p = tmp_path / "e.npz"
    save_episode(p, ep)
    d = np.load(p, allow_pickle=False)
    meta = json.loads(str(d["meta"]))
    assert set(d.files) == {"states", "actions", "obs", "meta"}
    for key in ("task", "N", "comm_radius", "seed"):
        assert meta[key] == ep["meta"][key]
    back = load_episode(p)
    for k in ("states", "actions", "obs"):
        np.testing.assert_array_equal(back[k], ep[k])
    assert back["meta"]["obs_fields"] == obs_fields()


def test_dynamics_consistent_and_obs_reconstructable(episode):
    """next state = state + T_c * applied action (ZOH single integrator), and obs[:, :, :2] = state."""
    ep, tc = episode, episode["meta"]["control_period"]
    np.testing.assert_allclose(ep["states"][1:], ep["states"][:-1] + tc * ep["actions"][:-1], atol=1e-9)
    np.testing.assert_allclose(ep["obs"][:, :, :2], ep["states"], atol=1e-5)
    assert (np.linalg.norm(ep["actions"], axis=2) <= ep["meta"]["v_max"] + 1e-9).all()
    # neighbour mask is a prefix (filled nearest-first) and masked slots are exactly zero
    o = ep["obs"][:, :, N_FIXED:].reshape(*ep["obs"].shape[:2], 4, N_PER_NEIGHBOR)
    mask = o[..., 4]
    assert (np.diff(mask, axis=-1) <= 0).all()
    assert (o[mask == 0] == 0).all()


def test_zero_safety_violations(episode):
    rep = safety_report(episode["traj"].states, episode["meta"]["d_safe"], tol=1e-6)
    assert rep["n_violations"] == 0
    obs_ = episode["meta"]["obstacles"]
    if obs_:
        c, r = np.array(obs_[0][:2]), obs_[0][2]
        gap = np.linalg.norm(episode["traj"].states - c, axis=2) - r
        assert gap.min() >= episode["meta"]["obstacle_clearance"] - 1e-6


def test_obs_uses_only_received_messages():
    """Dropping a neighbour's message empties exactly that slot (mask 0); a message that was
    never received cannot influence obs, whatever the true world looks like."""
    offsets = np.array([[0.0, 0], [1, 0], [2, 0], [3, 0]])
    mission = Mission("formation", offsets=offsets)
    me = np.array([0.0, 0.0])
    msgs = [NeighborMsg(j, np.array([float(j), 0.1 * j]), np.zeros(2), 0.0) for j in (1, 2, 3)]
    full = build_obs(0, me, msgs, mission, sense_radius=8.0)
    no2 = build_obs(0, me, [m for m in msgs if m.id != 2], mission, sense_radius=8.0)
    mask = lambda o: o[N_FIXED:].reshape(4, N_PER_NEIGHBOR)[:, 4]
    assert list(mask(full)) == [1, 1, 1, 0] and list(mask(no2)) == [1, 1, 0, 0]
    blocks = no2[N_FIXED:].reshape(4, N_PER_NEIGHBOR)
    np.testing.assert_allclose(blocks[0, :2], [1.0, 0.1])  # robot 1 (nearest)
    np.testing.assert_allclose(blocks[1, :2], [3.0, 0.3])  # robot 3 moved up a slot
    assert (blocks[2:] == 0).all()
    # self + goal entries do not depend on who was heard
    np.testing.assert_array_equal(full[:N_FIXED], no2[:N_FIXED])
    # more than k neighbours: only the k nearest appear
    many = [NeighborMsg(j, np.array([float(j), 0.0]), np.zeros(2), 0.0) for j in range(1, 7)]
    o = build_obs(0, me, many, Mission("formation", offsets=np.zeros((7, 2))), 8.0)
    assert list(o[N_FIXED:].reshape(4, N_PER_NEIGHBOR)[:, 0]) == [1, 2, 3, 4]


def test_obstacle_only_when_in_range():
    mission = Mission("navigation", goals=np.array([[5.0, 0]]), obstacles=np.array([[3.0, 0, 1.0]]))
    near = build_obs(0, np.zeros(2), [], mission, sense_radius=8.0)
    far = build_obs(0, np.zeros(2), [], mission, sense_radius=1.0)
    assert near[7] == 1 and near[6] == 1.0 and near[4] == 3.0 and near[2] == 5.0
    assert (far[4:8] == 0).all()


def test_deterministic():
    a = run_episode("navigation", 5, seed=2, steps=60)
    b = run_episode("navigation", 5, seed=2, steps=60)
    for k in ("states", "actions", "obs"):
        np.testing.assert_array_equal(a[k], b[k])
    assert a["meta"] == b["meta"]
    c = run_episode("navigation", 5, seed=3, steps=60)
    assert not np.array_equal(a["states"], c["states"])


def test_obstacle_row_is_whole_budget_and_inactive_by_default():
    """No obstacles -> no extra rows (old behaviour); with one, the row is -2 D^T u <= gamma*h."""
    from mrdc.controllers.cbf import Prepared, SafetyFilter
    from mrdc.controllers.goto import GoToGoal

    none = Prepared(np.zeros((0, 2)), np.zeros(0))
    nom = GoToGoal(np.array([[5.0, 0]]))
    G, b = SafetyFilter(nom, 0.5, 1.0)._constraints(np.zeros(2), none)
    assert G.shape == (0, 2) and b.shape == (0,)
    f = SafetyFilter(nom, 0.5, 1.0, gamma=2.0, obstacles=np.array([[3.0, 0, 1.0]]))
    G, b = f._constraints(np.zeros(2), none)
    h = 3.0**2 - (1.0 + 0.25) ** 2
    np.testing.assert_allclose(G, [[6.0, 0.0]])  # -2 * (p - c) = -2 * (-3, 0)
    np.testing.assert_allclose(b, [2.0 * h])
    # a robot driving straight at the disc is held at the clearance, not let through
    u = f.compute(0, np.array([1.7, 0.0]), [], 0.0)
    assert u[0] <= 2.0 * h / 6.0 + 1e-9
