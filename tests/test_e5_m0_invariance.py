"""M0 must be bit-for-bit what it was before the E5 changes (docs/e5-additions-draft.md s6, item 2).

The reference trajectories + FilterStats counters in tests/fixtures/m0_reference.npz were recorded on the
code of commit 583611d, BEFORE any E5 change (tests/fixtures/make_m0_reference.py). Everything below demands
``np.array_equal`` -- not allclose -- on the full dt_sim trajectory and on n_solves / n_infeasible / n_modified.
"""
import importlib.util
import re
from pathlib import Path

import numpy as np
import pytest

from mrdc.controllers.cbf import D, M0, M2, M5, M6, SafetyFilter

FIX = Path(__file__).parent / "fixtures"
_spec = importlib.util.spec_from_file_location("m0_reference_cases", FIX / "m0_reference_cases.py")
cases = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cases)
REF = np.load(FIX / "m0_reference.npz")
ALL = list(cases.CASES)


def _check(name, make_filter):
    states, stats = cases.run_case(name, make_filter)
    assert np.array_equal(states, REF[f"{name}__states"]), f"{name}: trajectory differs"
    assert np.array_equal(stats, REF[f"{name}__stats"]), f"{name}: FilterStats differ"


def _with(mitigation_factory):
    def make(sc, i, gamma, v_max, **kw):
        return SafetyFilter(sc.nominal(i), sc.d_safe, v_max, gamma=gamma, mitigation=mitigation_factory(sc, v_max), **kw)
    return make


def test_reference_covers_the_slack_fallback_and_the_filter():
    # guard against a vacuous fixture: the cases must actually exercise the QP modification and the fallback
    tot = sum(REF[f"{n}__stats"].sum(axis=0) for n in ALL)
    assert tot[1] > 0 and tot[2] > 0


@pytest.mark.parametrize("name", ALL)
def test_default_filter_is_bitwise_the_old_m0(name):
    _check(name, cases.default_filter)


@pytest.mark.parametrize("name", ALL)
def test_explicit_m0_object(name):
    _check(name, _with(lambda sc, v: M0()))


@pytest.mark.parametrize("name", ALL)
def test_scenario_controller_default_unchanged(name):
    _check(name, lambda sc, i, gamma, v_max, **kw: SafetyFilter(sc.nominal(i), sc.d_safe, v_max, gamma=gamma, **kw))


@pytest.mark.parametrize("name", ALL)
def test_d_with_zero_delta_is_m0(name):
    _check(name, _with(lambda sc, v: D(0.0)))


@pytest.mark.parametrize("name", ALL)
def test_m6_never_triggering_is_m0(name):
    """M6 with every age <= A_max (A_max huge) takes the old code path: same bits, incl. FilterStats."""
    _check(name, _with(lambda sc, v: M6(v, a_max=1e9, a_cap=1e9)))


@pytest.mark.parametrize("name", cases.AGE0_CASES)
def test_m2_at_age_zero_is_m0(name):
    """Fresh data (age exactly 0): extrapolating by 0 s changes nothing."""
    _check(name, _with(lambda sc, v: M2()))


def test_m5_at_age_zero_is_m0_when_no_report_exists():
    """IdealChannel messages carry no report -> rule 3 (A_ji_eff = A_ij = 0) -> margin v_max*(0+0) = 0.
    (With reports present M5 equals M0 at age 0 only while links are static; see test_e5_remedies.py.)"""
    _check("swap_ideal", _with(lambda sc, v: M5(v, a_max=1e9, a_cap=1e9)))
    _check("swap_ideal", _with(lambda sc, v: M5(v, a_max=1e9, a_cap=1e9, m6=True)))


def test_core_does_not_import_rclpy():
    root = Path(__file__).resolve().parents[1] / "src"
    hits = [str(p) for p in root.rglob("*.py") if re.search(r"\brclpy\b", p.read_text())]
    assert hits == []
