"""Multi-rate time model (the project plan section 3): dt_sim vs control period, phases, continuous delays.

Group 1 pins the L0 special case: with ``dt`` (dt_sim == T_c, phases 0) the new simulator must
reproduce the OLD single-dt simulator bit for bit. The reference (tests/data/legacy_golden.npz)
was recorded from the old code at commit e450c43 by tests/data/make_legacy_golden.py.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from mrdc.comm import (
    AsyncChannel,
    DelayChannel,
    IdealChannel,
    LogNormal,
    LossChannel,
    ReplayChannel,
    ShiftedExponential,
    compose,
)
from mrdc.controllers.base import Controller
from mrdc.controllers.cbf import M0, SafetyFilter
from mrdc.controllers.consensus import ConsensusController
from mrdc.graph import disk_graph
from mrdc.metrics import safety_report, segment_min_distances
from mrdc.sim import Simulation, channel_probe, random_positions
from mrdc.trace import Trace

DATA = Path(__file__).parent / "data"


def _load_golden_module():
    spec = importlib.util.spec_from_file_location("make_legacy_golden", DATA / "make_legacy_golden.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


G = _load_golden_module()
GOLDEN = np.load(DATA / "legacy_golden.npz")
CASES = [(name, cbf) for name in G.scenarios() for cbf in (False, "M0")]


# ------------------------------------------------------------- 1. L0 is bit-for-bit the old simulator
@pytest.mark.parametrize("name,cbf", CASES, ids=[f"{n}-{c}" for n, c in CASES])
def test_single_dt_matches_old_simulator_bit_for_bit(name, cbf):
    tr = G.run(name, G.scenarios()[name], cbf)
    np.testing.assert_array_equal(tr.states, GOLDEN[f"{name}|{cbf}|states"])
    np.testing.assert_array_equal(tr.actions, GOLDEN[f"{name}|{cbf}|actions"])


def test_fine_grid_matches_single_dt_at_control_instants():
    """dt_sim = T_c / 50 gives the same positions at the control instants as dt_sim = T_c
    (zero-order-hold motion is exactly linear, so the grid only decides what is recorded).
    Not bit-for-bit (x + 50*(dt*u) vs 50 successive-free closed form), hence the tolerance."""
    x0 = random_positions(8, 3.0, seed=11)
    mk = lambda **kw: Simulation(x0, lambda i: ConsensusController(0.5), lambda p: disk_graph(p, 2.5),
                                 channel=DelayChannel(0.07, prime_initial=True), v_max=1.0, seed=2, **kw)
    coarse = mk(dt=0.05).run(60)
    fine = mk(dt_sim=0.001, control_period=0.05).run(60)
    assert fine.states.shape[0] == 60 * 50 + 1
    np.testing.assert_allclose(fine.control_states(), coarse.states, atol=1e-12, rtol=0)


# ----------------------------------------------------------------------- 2. clocks and phases
class Recorder(Controller):
    def __init__(self, u):
        self.u, self.times = np.asarray(u, float), []

    def compute(self, self_id, self_state, neighbor_msgs, t):
        self.times.append(t)
        return self.u


def test_controls_happen_at_phase_plus_k_times_period_and_are_held():
    phase = np.array([0.0, 0.0123, 0.0377])  # off the 1 ms grid on purpose
    sim = Simulation(np.zeros((3, 2)), lambda i: Recorder([1.0, 0.0]), lambda p: disk_graph(p, 9.0),
                     dt_sim=0.001, control_period=0.05, phase=phase)
    traj = sim.run(duration=0.5)
    for i, c in enumerate(sim.controllers):
        np.testing.assert_allclose(c.times, phase[i] + 0.05 * np.arange(len(c.times)), atol=1e-12)
        assert len(c.times) == int(np.ceil((0.5 - phase[i]) / 0.05 - 1e-9))
    # robot i applies nothing before its first control instant, then 1 m/s exactly (ZOH)
    np.testing.assert_allclose(traj.states[-1, :, 0], 0.5 - phase, atol=1e-12)
    # x(t) is piecewise linear and exact at every recorded grid point
    t = traj.times
    np.testing.assert_allclose(traj.states[:, 1, 0], np.clip(t - phase[1], 0, None), atol=1e-12)


def test_off_grid_phases_do_not_depend_on_dt_sim():
    """Halving dt_sim changes only what is recorded, not what happens (exact integration up to
    every event): same positions at all common grid times."""
    x0 = random_positions(6, 3.0, seed=4)
    ph = np.array([0.0, 0.0111, 0.0222, 0.0333, 0.0444, 0.0123])

    def run(dts):
        s = Simulation(x0, lambda i: ConsensusController(0.5), lambda p: disk_graph(p, 3.0),
                       channel=DelayChannel(0.0173, prime_initial=True), dt_sim=dts,
                       control_period=0.05, phase=ph, v_max=1.0, seed=1)
        return s.run(duration=3.0)

    a, b = run(0.001), run(0.0005)
    np.testing.assert_allclose(a.states, b.states[::2], atol=1e-11, rtol=0)


def test_random_phase_is_reproducible_and_in_range():
    x0 = random_positions(5, 3.0, seed=4)
    mk = lambda seed: Simulation(x0, lambda i: ConsensusController(0.5), lambda p: disk_graph(p, 3.0),
                                 phase="random", dt_sim=0.001, control_period=0.05, seed=seed)
    a, b, c = mk(1), mk(1), mk(2)
    np.testing.assert_array_equal(a.phase, b.phase)
    assert not np.array_equal(a.phase, c.phase)
    assert (a.phase >= 0).all() and (a.phase < 0.05).all()


def test_phases_do_not_change_the_channel_random_stream():
    """Adding random control phases must not change what a channel draws (phases are drawn
    from the simulation rng AFTER the channel's streams)."""
    x0 = random_positions(5, 3.0, seed=4)
    draws = []
    for phase in (None, "random"):
        ch = DelayChannel(LogNormal(0.02, 0.5))
        Simulation(x0, lambda i: ConsensusController(0.5), lambda p: disk_graph(p, 3.0), channel=ch,
                   phase=phase, seed=9)
        draws.append(ch.dist.sample(ch.rng, (5, 5)))
    np.testing.assert_array_equal(draws[0], draws[1])


def test_control_period_must_be_whole_number_of_dt_sim_and_dt_excludes_others():
    mk = lambda **kw: Simulation(np.zeros((2, 2)), lambda i: Recorder([0, 0]), lambda p: disk_graph(p, 1.0), **kw)
    with pytest.raises(ValueError):
        mk(dt_sim=0.003, control_period=0.05)
    with pytest.raises(ValueError):
        mk(dt=0.05, control_period=0.05)
    with pytest.raises(ValueError):
        mk(dt_sim=0.1, control_period=0.05)


# ----------------------------------------------------------------- 3. continuous message times
def last_ages(probe, receiver, skip=3):
    """Information age of the sole sender as seen at the receiver's control instants."""
    return [t - box[0].stamp for t, r, box in probe if r == receiver and len(box) and t > skip * 0.05]


def test_sub_period_delay_matters_when_clocks_are_not_synchronised():
    """Sender phase 0, receiver phase 30 ms, T_c = 50 ms. The receiver sees the message of the
    sender's last tick whose arrival (tick + tau) is <= its own instant. tau = 19.5 ms: arrives
    before the next receiver instant -> age 30 ms... and 20.5 ms flips it by one period."""
    adj = np.array([[0, 1], [1, 0]], bool)

    def age(tau, ph_recv):
        probe = channel_probe(DelayChannel(tau), 2, 2.0, 0.05, phase=[0.0, ph_recv], adjacency=adj)
        a = last_ages(probe, 1)
        assert np.allclose(a, a[0])
        return a[0]

    assert age(0.0023, 0.030) == pytest.approx(0.030)  # tau < wait: age is the wait
    assert age(0.0300, 0.030) == pytest.approx(0.030)  # arrival exactly at the instant: visible
    assert age(0.0301, 0.030) == pytest.approx(0.080)  # 0.1 ms later: one period older
    assert age(0.0023, 0.001) == pytest.approx(0.051)  # tau > wait (1 ms): previous tick, age 51 ms


def test_synchronised_clocks_hide_sub_period_delay():
    """All phases 0: every tau in (0, T_c] yields age T_c exactly (the receiver can only look at
    its tick). This is a property of synchronous sampling, not of the channel."""
    adj = np.array([[0, 1], [1, 0]], bool)
    ages = {}
    for tau in (0.001, 0.005, 0.02, 0.0499, 0.05):
        a = last_ages(channel_probe(DelayChannel(tau), 2, 2.0, 0.05, adjacency=adj), 1)
        ages[tau] = a[0]
        assert np.allclose(a, 0.05)
    assert len(set(round(v, 9) for v in ages.values())) == 1
    # ... while just above T_c the age jumps to 2 T_c
    assert np.allclose(last_ages(channel_probe(DelayChannel(0.0501), 2, 2.0, 0.05, adjacency=adj), 1), 0.10)


def test_replay_uses_the_raw_continuous_delay_of_the_trace():
    """A trace delay of 2.3 ms stays 2.3 ms: with receiver phase 3 ms the message sent at the
    sender's tick is visible (age 3 ms); with 1 ms it is not yet (age 51 ms)."""
    d = np.full((200, 2, 2), 0.0023)
    d[:, 0, 0] = d[:, 1, 1] = np.nan
    tr = Trace(d, 0.05)
    adj = np.array([[0, 1], [1, 0]], bool)
    for ph, expect in ((0.003, 0.003), (0.001, 0.051)):
        probe = channel_probe(ReplayChannel(tr), 2, 3.0, 0.05, phase=[0.0, ph], adjacency=adj)
        assert np.allclose(last_ages(probe, 1), expect)


def test_trace_scaled_scales_delays_not_losses():
    d = np.array([[[np.nan, 0.01], [0.02, np.nan]]] * 3)
    d[1, 0, 1] = np.nan
    tr = Trace(d, 0.05).scaled(3.0)
    np.testing.assert_allclose(tr.delay_s[0, 0, 1], 0.03)
    assert np.isnan(tr.delay_s[1, 0, 1]) and tr.meta["delay_scale"] == 3.0


def test_prime_initial_with_phases_gives_everybody_the_initial_state_at_once():
    adj = ~np.eye(3, dtype=bool)
    probe = channel_probe(DelayChannel(0.3, prime_initial=True), 3, 0.2, 0.05, phase=[0.0, 0.02, 0.04],
                          adjacency=adj, state_fn=lambda t: np.tile([[t, 0.0]], (3, 1)))
    first = {r: box for t, r, box in probe if t < 0.05}  # first look of each robot
    for r in range(3):
        assert sorted(m.id for m in first[r]) == [j for j in range(3) if j != r]
        assert all(m.stamp == 0.0 for m in first[r])


# --------------------------- 4. the pending-message machinery against a brute-force reference
class RecordingDelay(DelayChannel):
    """DelayChannel that remembers every (send time, sender, receiver, delay) it creates."""

    def hook_delay(self, k, t, senders=None):
        d = super().hook_delay(k, t, senders)
        cols = np.arange(self._n) if senders is None else np.asarray(senders)
        self.log = getattr(self, "log", [])
        for c, j in enumerate(cols):
            for i in range(self._n):
                if i != j:
                    self.log.append((t, int(j), i, float(d[i, c])))
        return d


@pytest.mark.parametrize("reorder", ["newest", "arrival"])
@pytest.mark.parametrize("n,mean_excess,duration", [(5, 0.25, 12.0), (14, 1.0, 6.0)])
def test_mailbox_equals_brute_force_with_random_phases_and_long_delays(reorder, n, mean_excess, duration):
    """Many messages in flight (delays up to seconds = tens of periods; the second case
    overflows the initial pending-message buffer and forces compaction/growth), unsynchronised
    clocks and reordering: what each receiver sees must equal the definition (newest stamp /
    latest arrival among messages with arrival <= now)."""
    ch = RecordingDelay(ShiftedExponential(0.0, mean_excess), reorder=reorder)
    ph = np.random.default_rng(0).uniform(0, 0.05, n)
    probe = channel_probe(ch, n, duration, 0.05, phase=ph, seed=3)
    log = np.array(ch.log)  # t_send, j, i, delay
    assert len(log) > 2000
    if n > 10:
        assert ch._cap > 1024  # the buffer really grew
    n_checked = 0
    for t, i, box in probe:
        got = {m.id: m.stamp for m in box}
        sel = log[(log[:, 2] == i) & (log[:, 0] + log[:, 3] <= t + 1e-9)]
        want = {}
        for j in range(n):
            if j == i:
                continue
            s = sel[sel[:, 1] == j]
            if len(s):
                if reorder == "newest":
                    want[j] = s[:, 0].max()
                else:
                    arr = s[:, 0] + s[:, 3]
                    best = np.lexsort((s[:, 0], arr))[-1]
                    want[j] = s[best, 0]
        assert got.keys() == want.keys()
        for j in got:
            assert got[j] == pytest.approx(want[j], abs=1e-12)
        n_checked += 1
    assert n_checked > 200


def test_loss_and_delay_streams_stay_independent_with_phases():
    n = 4
    mk = lambda *extra: compose(DelayChannel(ShiftedExponential(0.0, 0.1)), *extra)
    ph = [0.0, 0.01, 0.02, 0.03]
    stamps_of = lambda ch: [(t, r, tuple(m.stamp for m in box))
                            for t, r, box in channel_probe(ch, n, 3.0, 0.05, phase=ph, seed=5)]
    assert stamps_of(mk()) == stamps_of(mk(LossChannel(0.0)))


# --------------------------------------------------------------------- 5. CBF on the new clock
def cbf_sim(x0, channel=None, **kw):
    return Simulation(
        x0, lambda i: SafetyFilter(ConsensusController(0.5), 0.5, 1.0, gamma=1.0, mitigation=M0()),
        lambda p: disk_graph(p, 4.0), channel=channel or IdealChannel(), v_max=1.0, **kw)


def test_cbf_keeps_h_nonnegative_between_control_instants_on_the_fine_grid():
    """Synchronous clocks, fresh information: gamma * T_c <= 1 gives h >= 0 for ALL fine-grid
    samples, not only at the control instants (PLAN: violation is judged on dt_sim)."""
    x0 = np.array([[0.0, 0], [0.9, 0.1], [0.4, 0.8], [1.6, 0.9], [0.2, 1.7]])
    traj = cbf_sim(x0, dt_sim=0.001, control_period=0.05).run(duration=10.0)
    rep = safety_report(traj.states, 0.5)
    assert rep["min_distance"] >= 0.5 - 1e-9 and not rep["violated"] and rep["penetration_max"] == 0.0


# ------------------------------------------------------------------------------- 6. metrics
def straight(p0, p1, n):
    return np.linspace(p0, p1, n)


def test_penetration_depth_and_substantive_flag():
    # two robots pass each other at closest distance 0.4 (d_safe 0.5): penetration 0.1
    a = straight([-1.0, 0.0], [1.0, 0.0], 201)
    b = straight([1.0, 0.4], [-1.0, 0.4], 201)
    rep = safety_report(np.stack([a, b], 1), 0.5)
    assert rep["penetration_max"] == pytest.approx(0.1)
    assert rep["substantive_violation"] and rep["n_substantive_pairs"] == 1
    np.testing.assert_allclose(rep["penetration_pairs"], [0.1])
    # 5 mm inside: a strict violation but not a substantive one
    b2 = straight([1.0, 0.495], [-1.0, 0.495], 201)
    rep2 = safety_report(np.stack([a, b2], 1), 0.5)
    assert rep2["violated"] and not rep2["substantive_violation"]
    assert rep2["penetration_max"] == pytest.approx(0.005)
    # exactly at d_safe: nothing (round-off is not penetration)
    b3 = straight([1.0, 0.5], [-1.0, 0.5], 201)
    rep3 = safety_report(np.stack([a, b3], 1), 0.5)
    assert rep3["penetration_max"] == 0.0 and not rep3["violated"] and rep3["min_distance"] == pytest.approx(0.5)


def test_penetration_is_judged_between_samples():
    # robots swap sides between two samples only 2 apart: far at both samples, collide in between
    a = np.array([[-1.0, 0.0], [1.0, 0.0]])
    b = np.array([[1.0, 0.1], [-1.0, 0.1]])
    rep = safety_report(np.stack([a, b], 1), 0.5)
    assert rep["penetration_max"] == pytest.approx(0.4) and rep["substantive_violation"]


def test_screened_report_equals_brute_force_on_random_walks():
    rng = np.random.default_rng(0)
    for n, steps in ((6, 700), (12, 300)):
        pos = np.cumsum(rng.normal(0, 0.02, size=(steps, n, 2)), axis=0) + rng.uniform(0, 3, size=(n, 2))
        rep = safety_report(pos, 0.5, tol=1e-9)
        seg = segment_min_distances(pos)
        pen = np.maximum(0, 0.5 - seg)
        assert rep["min_distance"] == pytest.approx(seg.min(), abs=1e-12)
        assert rep["penetration_max"] == pytest.approx(pen.max(), abs=1e-12)
        assert rep["n_violations"] == int((seg < 0.5 - 1e-9).sum())
        assert rep["n_violating_pairs"] == int((seg < 0.5 - 1e-9).any(axis=0).sum())
        assert rep["n_substantive_pairs"] == int((pen.max(axis=0) > 0.01).sum())
        assert len(rep["penetration_pairs"]) == int((pen.max(axis=0) > 1e-9).sum())
