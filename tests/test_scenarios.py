"""src/mrdc/scenarios.py must stay identical to the definitions in experiments/a5_cbf.py."""

import importlib.util
from pathlib import Path

import numpy as np

from mrdc.messages import NeighborMsg
from mrdc.scenarios import make_scenario

SPEC = importlib.util.spec_from_file_location(
    "a5_cbf", Path(__file__).resolve().parents[1] / "experiments" / "a5_cbf.py")
a5 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(a5)


def test_swap_matches_a5():
    sc = make_scenario("swap", 8, seed=3)
    x0, goals = a5.swap_circle(8, jitter=0.3, seed=3)
    np.testing.assert_array_equal(sc.x0, x0)
    ref = a5.GoTo(goals, swirl=0.6)
    s = np.array([0.7, -0.2])
    np.testing.assert_allclose(sc.nominal(2).compute(2, s, [], 0.0), ref.compute(2, s, [], 0.0))


def test_rendezvous_matches_a5():
    sc = make_scenario("rendezvous", 5, seed=1)
    ref = a5.separated_start(5, 1.5 * np.sqrt(5) + 1.0, 1, 1.5 * a5.D_SAFE)
    np.testing.assert_array_equal(sc.x0, ref)


def test_controller_is_safety_filter_and_runs():
    sc = make_scenario("swap", 3)
    c = sc.controller(0, gamma=1.0)
    msgs = [NeighborMsg(1, sc.x0[1], np.zeros(2), 0.0)]
    u = c.compute(0, sc.x0[0], msgs, 0.0)
    assert u.shape == (2,) and np.linalg.norm(u) <= sc.v_max + 1e-9


# ---- E1 additions: d_safe/v_max scaling and the three new scenarios ----
import pytest  # noqa: E402

from mrdc.scenarios import SCENARIOS, V_REL_FACTOR  # noqa: E402


def test_explicit_defaults_equal_implicit():
    """Passing d_safe=0.5, v_max=1.0 explicitly changes nothing (bit-identical)."""
    for name in ("swap", "rendezvous"):
        a, b = make_scenario(name, 6, 2), make_scenario(name, 6, 2, d_safe=0.5, v_max=1.0)
        np.testing.assert_array_equal(a.x0, b.x0)
        assert (a.comm_radius, a.d_safe, a.v_max) == (b.comm_radius, b.d_safe, b.v_max)


@pytest.mark.parametrize("name", SCENARIOS)
@pytest.mark.parametrize("d_safe", [0.3, 0.5, 1.0])
def test_starts_are_separated_and_scale(name, d_safe):
    sc = make_scenario(name, 10, seed=4, d_safe=d_safe, v_max=0.5)
    dist = np.linalg.norm(sc.x0[:, None] - sc.x0[None], axis=2) + np.eye(10) * 99
    assert dist.min() >= 1.4 * d_safe, "start must be outside d_safe (CBF cannot repair a collision)"
    assert sc.v_rel == pytest.approx(V_REL_FACTOR[name] * 0.5)
    assert sc.d_safe == d_safe and sc.duration > 0
    # lengths scale with d_safe: the start spread in units of d_safe barely changes (rendezvous
    # is random, so only check the deterministic ones)
    if name != "rendezvous":
        sc2 = make_scenario(name, 10, seed=4, d_safe=2 * d_safe, v_max=0.5)
        np.testing.assert_allclose(sc2.x0, 2 * sc.x0, atol=1e-12)


def test_head_on_geometry_matches_design_v_rel():
    """crossing: the two lead robots head for the origin at 90 degrees -> sqrt(2) v_max."""
    sc = make_scenario("crossing", 4, seed=0, d_safe=0.5, v_max=1.0)
    u = [sc.nominal(i).compute(i, sc.x0[i], [], 0.0) for i in range(4)]
    lead = [0, 2]  # first robot of the x lane and of the y lane
    d0, d1 = u[lead[0]], u[lead[1]]
    cosang = d0 @ d1 / np.linalg.norm(d0) / np.linalg.norm(d1)
    assert abs(cosang) < 0.2  # ~perpendicular (lateral jitter only)


def test_single_through_statics_do_not_move_and_runs():
    sc = make_scenario("single_through", 6, seed=1)
    assert np.allclose(sc.nominal(3).compute(3, sc.x0[3], [], 0.0), 0.0)
    assert np.linalg.norm(sc.nominal(0).compute(0, sc.x0[0], [], 0.0)) > 0
    c = sc.controller(0, gamma=2.0)
    u = c.compute(0, sc.x0[0], [], 0.0)
    assert np.linalg.norm(u) <= sc.v_max + 1e-9
