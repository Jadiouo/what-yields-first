"""StarFixed and StarLate (src/mrdc/controllers/cbf_e9.py): the new opt-in mitigations of E9 Parts F-S and F-L.
Existing classes are untouched."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import e5_run as R5  # noqa: E402
import e9_run as E9  # noqa: E402
from mrdc.controllers.cbf import M0  # noqa: E402
from mrdc.controllers.cbf_e9 import StarFixed, StarLate  # noqa: E402
from mrdc.messages import NeighborMsg  # noqa: E402


def msgs(ids, ages=None, t=5.0):
    ages = ages or [0.0] * len(ids)
    return [NeighborMsg(j, np.array([1.5 * (j + 1), 0.0]), np.zeros(2), t - a) for j, a in zip(ids, ages)]


def test_zero_extra_is_bit_identical_to_M0_in_prepare():
    ms = msgs([1, 2, 3, 4], [0.0, 0.2, 1.0, 3.0])
    a = M0().prepare(np.zeros(2), ms, 5.0, 1.3)
    for me in (0, 2, 4):
        b = StarFixed(0.0, star=2, me=me).prepare(np.zeros(2), ms, 5.0, 1.3)
        assert a.d_safe.tobytes() == b.d_safe.tobytes() and a.positions.tobytes() == b.positions.tobytes()
        assert b.one_sided is None and (b.n_rep_missing, b.n_never_heard) == (0, 0)


def test_only_rows_that_involve_the_star_are_fat_and_by_exactly_x():
    ms = msgs([0, 1, 3, 4], [0.0, 0.3, 2.0, 0.01])
    d, x = 1.3, 0.91
    # a robot that is not the star: only its row against the star
    r = StarFixed(x, star=3, me=2).prepare(np.zeros(2), ms, 5.0, d).d_safe
    np.testing.assert_array_equal(r, [d, d, d + x, d])
    # the star itself: every row, whatever the age of the message
    r = StarFixed(x, star=3, me=3).prepare(np.zeros(2), ms, 5.0, d).d_safe
    np.testing.assert_array_equal(r, np.full(4, d + x))
    # nobody involved: nothing changes
    r = StarFixed(x, star=9, me=2).prepare(np.zeros(2), ms, 5.0, d).d_safe
    np.testing.assert_array_equal(r, np.full(4, d))
    # no neighbours at all
    assert len(StarFixed(x, star=3, me=3).prepare(np.zeros(2), [], 5.0, d).d_safe) == 0


def test_negative_extra_refused():
    with pytest.raises(ValueError):
        StarFixed(-0.1, 0, 1)
    with pytest.raises(ValueError):
        StarLate(-0.1, 0, 1)
    with pytest.raises(ValueError):
        StarLate(0.5, 0, 1, t_len=-1.0)


# ------------------------------------------------------------------------------------------- StarLate (F-L)
def test_late_registered_window_is_e8_part_d_start_and_longest_outage():
    import e8_run as E8

    m = StarLate(1.0, 0, 1)
    assert (m.t_on, m.t_len) == (8.0, 0.8) == (E8.D_START_S, max(E8.D_VALUES_S))
    assert (E9.FL_T_ON, E9.FL_LEN) == (8.0, 0.8)


def test_late_with_zero_extra_is_bit_identical_to_M0_at_every_time():
    ms = msgs([1, 2, 3, 4], [0.0, 0.2, 1.0, 3.0])
    for t in (0.0, 7.999, 8.0, 8.4, 8.799, 8.8, 15.0):
        a = M0().prepare(np.zeros(2), ms, t, 1.3)
        for me in (0, 2, 4):
            b = StarLate(0.0, star=2, me=me).prepare(np.zeros(2), ms, t, 1.3)
            assert a.d_safe.tobytes() == b.d_safe.tobytes() and a.positions.tobytes() == b.positions.tobytes()


def test_late_outside_the_window_is_bit_identical_to_M0_and_inside_only_star_rows_grow_by_x():
    ms = msgs([0, 1, 3, 4], [0.0, 0.3, 2.0, 0.01])
    d, x = 1.3, 1.95
    for t in (0.0, 5.0, 7.9999999, 8.8, 8.8000001, 19.0):  # before and after [8.0, 8.8)
        a = M0().prepare(np.zeros(2), ms, t, d)
        for me in (2, 3):
            b = StarLate(x, star=3, me=me).prepare(np.zeros(2), ms, t, d)
            assert a.d_safe.tobytes() == b.d_safe.tobytes() and a.positions.tobytes() == b.positions.tobytes(), (t, me)
    for t in (8.0, 8.3, 8.7999999):
        # robot that is not the star: only its row against the star (direction "others -> j*")
        np.testing.assert_array_equal(StarLate(x, star=3, me=2).prepare(np.zeros(2), ms, t, d).d_safe, [d, d, d + x, d])
        # the star itself: every row (direction "j* -> everybody")
        np.testing.assert_array_equal(StarLate(x, star=3, me=3).prepare(np.zeros(2), ms, t, d).d_safe, np.full(4, d + x))
        # nobody involved
        np.testing.assert_array_equal(StarLate(x, star=9, me=2).prepare(np.zeros(2), ms, t, d).d_safe, np.full(4, d))


def test_late_window_can_be_shortened_for_tests():
    m = StarLate(1.0, 0, 0, t_on=0.5, t_len=0.25)
    assert [m.active(t) for t in (0.49, 0.5, 0.7, 0.75)] == [False, True, True, False]


def test_late_short_run_window_inside_is_not_M0_window_outside_is_M0():
    """Tiny smoke (N = 5, 1.5 s, try-out seed): a window after the run's end leaves the run bit-identical to M0; a window
    inside the run changes it."""
    base = _sim(None).run(duration=1.5).states
    star = 97000 % 5
    late = _sim(None)
    for i, c in enumerate(late.controllers):
        c.inner.mitigation = StarLate(3.25, star, i, t_on=5.0, t_len=0.8)
    assert late.run(duration=1.5).states.tobytes() == base.tobytes()
    early = _sim(None)
    for i, c in enumerate(early.controllers):
        c.inner.mitigation = StarLate(3.25, star, i, t_on=0.5, t_len=0.5)
    st = early.run(duration=1.5).states
    assert st.tobytes() != base.tobytes()
    k = int(round(0.5 / early.dt_sim))  # before the window opens nothing differs
    assert st[:k].tobytes() == base[:k].tobytes()


def _sim(arm_or_none, n=5, seed=97000):
    R5.N = n
    try:
        sim, sc, meters, s2 = E9.build_arm_l0(f"amr-rendezvous-N{n}", "M0", seed, 12.0)
    finally:
        R5.N = 10
    return sim


def test_star_with_zero_extra_runs_bit_identical_to_M0():
    a = _sim(None)
    b = _sim(None)
    star = 97000 % 5
    for i, c in enumerate(b.controllers):
        c.inner.mitigation = StarFixed(0.0, star, i)
    assert a.run(duration=1.5).states.tobytes() == b.run(duration=1.5).states.tobytes()


def test_star_with_positive_extra_changes_the_run_and_builds_one_mitigation_per_robot():
    a = _sim(None).run(duration=2.0).states
    R5.N = 5
    try:
        sim, *_ = E9.build_arm_l0("amr-rendezvous-N5", "S250", 97000, 12.0)
    finally:
        R5.N = 10
    star = 97000 % 5
    mits = [c.inner.mitigation for c in sim.controllers]
    assert all(isinstance(m, StarFixed) for m in mits) and len({id(m) for m in mits}) == 5
    assert [m.me for m in mits] == list(range(5)) and {m.star for m in mits} == {star}
    assert {m.delta for m in mits} == {E9.arm_extra_m("S250", "amr")} == {3.25}
    assert sim.run(duration=2.0).states.tobytes() != a.tobytes()
