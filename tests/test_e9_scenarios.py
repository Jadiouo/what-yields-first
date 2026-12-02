"""E9: the new 'lattice' scenario (geometry, determinism) and proof that the existing scenarios did not change."""
import hashlib

import numpy as np
import pytest

from mrdc.scenarios import LATTICE_KAPPA, SCENARIOS, greedy_assign, hex_lattice_goals, make_scenario

# sha256[:16] of (x0, goals of robot 0's nominal, duration, d_safe, v_max, comm_radius, v_rel) of the five older
# scenarios, computed from the version of src/mrdc/scenarios.py in HEAD before 'lattice' was added.
PINNED = {
    ("swap", 6, 2, None, None): "683a00dce393a4e3", ("swap", 10, 5, 1.3, 1.5): "d56fdf8c19c17a77",
    ("swap", 7, 3, 0.3, 3.0): "8abb449692a6e98f", ("rendezvous", 6, 2, None, None): "c5f14bc4e05cfab7",
    ("rendezvous", 10, 5, 1.3, 1.5): "dad15f750bbb97be", ("rendezvous", 7, 3, 0.3, 3.0): "1a5777c1e19c4fe0",
    ("crossing", 6, 2, None, None): "1eec0821e54dff2e", ("crossing", 10, 5, 1.3, 1.5): "e7eab10a711f4ced",
    ("crossing", 7, 3, 0.3, 3.0): "8c2c339c59e987bb", ("single_through", 6, 2, None, None): "fc86b49495b8593d",
    ("single_through", 10, 5, 1.3, 1.5): "4746528e2363e84f", ("single_through", 7, 3, 0.3, 3.0): "9ee161bf010c90c0",
    ("corridors", 6, 2, None, None): "5acc023d26826c17", ("corridors", 10, 5, 1.3, 1.5): "7ff59c5f2aba9664",
    ("corridors", 7, 3, 0.3, 3.0): "eabe6149abaeb798",
}


def digest(sc):
    goals = getattr(sc.nominal(0), "goals", np.zeros(1))
    h = hashlib.sha256(np.ascontiguousarray(sc.x0).tobytes() + np.ascontiguousarray(goals).tobytes()
                       + repr((sc.duration, sc.d_safe, sc.v_max, sc.comm_radius, sc.v_rel)).encode())
    return h.hexdigest()[:16]


@pytest.mark.parametrize("key", list(PINNED))
def test_existing_scenarios_are_unchanged(key):
    name, n, seed, ds, vm = key
    assert digest(make_scenario(name, n, seed, d_safe=ds, v_max=vm)) == PINNED[key]


def test_scenario_registry_is_untouched():
    assert SCENARIOS == ("swap", "rendezvous", "crossing", "single_through", "corridors")  # lattice is NOT added
    with pytest.raises(ValueError):
        make_scenario("no-such-scenario", 4)


PLATS = {"amr": (1.3, 1.5), "drone": (0.3, 3.0)}


@pytest.mark.parametrize("plat", PLATS)
@pytest.mark.parametrize("n", [5, 10, 20])
def test_lattice_goals_are_distinct_and_packed_tighter_than_d_safe(plat, n):
    ds, vm = PLATS[plat]
    sc = make_scenario("lattice", n, 97000, d_safe=ds, v_max=vm)
    goals = sc.nominal(0).goals
    assert goals.shape == (n, 2) and sc.x0.shape == (n, 2)
    d = np.linalg.norm(goals[:, None] - goals[None], axis=2)
    d[np.diag_indices(n)] = np.inf
    # the closest pair of goals is EXACTLY LATTICE_KAPPA * d_safe (triangular lattice): tighter than the filter allows
    assert d.min() == pytest.approx(LATTICE_KAPPA * ds, rel=1e-9)
    assert LATTICE_KAPPA < 1.0
    # distinct points, every robot has its own
    assert len({tuple(np.round(g, 9)) for g in goals}) == n
    # persistent squeeze by geometry: at least n/2 pairs of goals are within 1.1 d_safe (the plan's selection rule R2)
    assert (d < 1.1 * ds).sum() // 2 >= n // 2


def test_lattice_has_the_same_start_as_rendezvous_and_the_same_cover_time():
    for ds, vm in PLATS.values():
        a = make_scenario("lattice", 10, 97003, d_safe=ds, v_max=vm)
        b = make_scenario("rendezvous", 10, 97003, d_safe=ds, v_max=vm)
        np.testing.assert_array_equal(a.x0, b.x0)
        assert a.duration == b.duration and a.comm_radius == b.comm_radius and a.d_safe == b.d_safe
    # N = 20 amr: the rendezvous duration rule 2 size / v_max exceeds the 20 s floor
    assert make_scenario("lattice", 20, 1, d_safe=1.3, v_max=1.5).duration > 20.0


def test_lattice_is_deterministic_and_goals_do_not_depend_on_the_seed_up_to_assignment():
    a = make_scenario("lattice", 10, 97000, d_safe=1.3, v_max=1.5)
    b = make_scenario("lattice", 10, 97000, d_safe=1.3, v_max=1.5)
    np.testing.assert_array_equal(a.nominal(0).goals, b.nominal(0).goals)
    c = make_scenario("lattice", 10, 97001, d_safe=1.3, v_max=1.5)
    sa = sorted(map(tuple, np.round(a.nominal(0).goals, 9)))
    sc_ = sorted(map(tuple, np.round(c.nominal(0).goals, 9)))
    assert sa == sc_  # same set of lattice sites for every seed (mission configuration); only who gets which differs


def test_lattice_nominal_is_a_goal_controller_without_neighbour_messages():
    sc = make_scenario("lattice", 6, 97000, d_safe=1.3, v_max=1.5)
    nom = sc.nominal(2)
    s = sc.x0[2]
    u0 = nom.compute(2, s, [], 0.0)
    assert np.linalg.norm(u0) > 0
    assert np.allclose(nom.compute(2, s, [object()], 1.0), u0)  # ignores messages entirely
    # at its goal the nominal command is zero
    assert np.allclose(nom.compute(2, nom.goals[2], [], 0.0), 0.0)


def test_greedy_assign_is_a_permutation_and_prefers_close_pairs():
    x0 = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])
    goals = np.array([[10.5, 0.5], [0.5, 10.5], [0.5, 0.5]])
    g = greedy_assign(x0, goals)
    np.testing.assert_array_equal(g, [[0.5, 0.5], [10.5, 0.5], [0.5, 10.5]])
    assert sorted(map(tuple, g)) == sorted(map(tuple, goals))


def test_hex_lattice_goals_centroid_and_spacing():
    g = hex_lattice_goals(7, 2.0, [5.0, -3.0])  # a hexagon with a centre: 6 neighbours at exactly 2.0
    np.testing.assert_allclose(g.mean(axis=0), [5.0, -3.0], atol=1e-12)
    d = np.linalg.norm(g[:, None] - g[None], axis=2)
    assert np.isclose(d[d > 0].min(), 2.0)
    assert (np.isclose(d, 2.0)).sum() // 2 == 12  # 6 spokes + 6 rim edges


@pytest.mark.parametrize("kappa", [0.8, 0.9, 1.0])
def test_lattice_kappa_sets_the_goal_spacing(kappa):
    sc = make_scenario("lattice", 10, 97000, d_safe=1.3, v_max=1.5, lattice_kappa=kappa)
    g = sc.nominal(0).goals
    d = np.linalg.norm(g[:, None] - g[None], axis=2)
    d[np.diag_indices(10)] = np.inf
    assert d.min() == pytest.approx(kappa * 1.3, rel=1e-9)


def test_default_kappa_is_unchanged_and_other_scenarios_ignore_the_argument():
    a = make_scenario("lattice", 10, 97000, d_safe=1.3, v_max=1.5)
    b = make_scenario("lattice", 10, 97000, d_safe=1.3, v_max=1.5, lattice_kappa=LATTICE_KAPPA)
    np.testing.assert_array_equal(a.nominal(0).goals, b.nominal(0).goals)
    for name in SCENARIOS:
        x = make_scenario(name, 6, 2, lattice_kappa=0.9)
        assert digest(x) == PINNED[(name, 6, 2, None, None)]
