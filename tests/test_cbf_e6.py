"""E6 prototypes: defaults must reproduce SafetyFilter bit for bit; A == original for M0; B/C sanity."""
import numpy as np
import pytest

from mrdc.controllers.base import Controller
from mrdc.controllers.cbf import M0, M5, SafetyFilter
from mrdc.controllers.cbf_e6 import CapMargin, SafetyFilterE6
from mrdc.messages import NeighborMsg


class Const(Controller):
    def __init__(self, u):
        self.u = np.asarray(u, float)

    def compute(self, *a):
        return self.u


def msgs(positions, t=1.0, age=0.0):
    return [NeighborMsg(id=k + 1, state=np.asarray(p, float), u_prev=np.zeros(2), stamp=t - age) for k, p in enumerate(positions)]


def cases(rng):
    for _ in range(300):
        n = rng.integers(1, 5)
        pos = rng.uniform(-1.5, 1.5, (n, 2)) + np.array([1.5, 0.0])  # crowded: infeasible cases occur
        yield rng.uniform(-1, 1, 2), np.array([0.0, 0.0]), pos


@pytest.mark.parametrize("mit", [lambda: M0(), lambda: M5(1.5, 0.1, 0.5)])
def test_defaults_bitwise_equal_original(mit):
    rng = np.random.default_rng(0)
    n_inf = 0
    for u, p, pos in cases(rng):
        a = SafetyFilter(Const(u), 1.0, 1.5, gamma=2.0, mitigation=mit())
        b = SafetyFilterE6(Const(u), 1.0, 1.5, gamma=2.0, mitigation=mit())
        c = SafetyFilterE6(Const(u), 1.0, 1.5, gamma=2.0, mitigation=mit(), log=[])  # log hook must not change output
        ms = msgs(pos, age=0.3)
        ua, ub, uc = (f.compute(0, np.r_[p, 0], ms, 1.0) for f in (a, b, c))
        assert np.array_equal(ua, ub) and np.array_equal(ua, uc)
        n_inf += a.stats.n_infeasible
    assert n_inf > 20  # the test really exercised the fallback


def test_layered_equals_original_without_inflation():
    rng = np.random.default_rng(1)
    for u, p, pos in cases(rng):
        a = SafetyFilter(Const(u), 1.0, 1.5, gamma=2.0)
        b = SafetyFilterE6(Const(u), 1.0, 1.5, gamma=2.0, fallback="layered")
        ms = msgs(pos)
        assert np.allclose(a.compute(0, np.r_[p, 0], ms, 1.0), b.compute(0, np.r_[p, 0], ms, 1.0), atol=1e-9)


def test_cap_margin_never_exceeds_belief():
    mit = CapMargin(M5(1.5, 0.1, 0.5), eps=0.01)
    ms = msgs([[0.9, 0.0], [3.0, 0.0]], age=0.4)
    prep = mit.prepare(np.zeros(2), ms, 1.0, 1.0)
    assert prep.d_safe[0] == 1.0  # already inside d_safe: keep the original
    assert prep.d_safe[1] <= 3.0 - 0.01 + 1e-12


def test_layered_keeps_dsafe_rows_when_only_inflation_is_violated():
    # neighbour at 1.5 (> d_safe 1.0) but M5 radius is ~2.2 -> h_infl < 0 -> hard QP infeasible; d_safe row OK.
    u_nom = np.array([1.0, 0.0])  # towards the neighbour
    ms = msgs([[1.5, 0.0]], age=0.5)
    mit = M5(1.5, 0.1, 5.0)
    f = SafetyFilterE6(Const(u_nom), 1.0, 1.5, gamma=2.0, mitigation=mit, fallback="layered")
    u = f.compute(0, np.zeros(3), ms, 1.0)
    assert f.stats.n_infeasible == 1
    G_row = 2 * 1.5  # d_safe row: -2 D^T u <= (gamma/2)(1.5^2-1)  with D=(-1.5,0): 3 u_x <= 1.25
    assert 3.0 * u[0] <= 1.25 + 1e-6
