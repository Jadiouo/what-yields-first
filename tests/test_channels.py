"""Phase A6: L1 channel semantics. Each test pins one rule written in comm.py's docstring."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from mrdc.comm import (
    AsyncChannel,
    DelayChannel,
    GilbertElliott,
    IdealChannel,
    LogNormal,
    LossChannel,
    ReplayChannel,
    ShiftedExponential,
    compose,
    marginal_channel,
)
from mrdc.controllers.consensus import ConsensusController
from mrdc.graph import disk_graph, fixed_graph, fiedler_value
from mrdc.metrics import disagreement
from mrdc.sim import Simulation, channel_probe, random_positions
from mrdc.trace import Trace

DT = 0.1
FULL = np.ones((4, 4), bool) & ~np.eye(4, dtype=bool)


def marker(n):
    """states(t)[j] = (j, t / DT): every received message says who sent it and when."""
    return lambda t: np.stack([np.arange(n, dtype=float), np.full(n, t / DT)], 1)


def drive(ch, steps, n=4, adj=FULL, seed=0, phase=None):
    """Drive a channel through ``steps`` control periods (period DT, optional phases) and
    return ``out[k][i]`` = what robot i sees at its k-th control instant."""
    a = (lambda t: adj(int(round(t / DT)))) if callable(adj) else adj
    probe = channel_probe(ch, n, steps * DT, DT, phase=phase, adjacency=a, seed=seed,
                          state_fn=marker(n))
    out = [[[] for _ in range(n)] for _ in range(steps)]
    for t, i, box in probe:
        out[int(round((t - (0 if phase is None else np.asarray(phase)[i])) / DT))][i] = box
    return out


def stamps(inbox, i):
    return {m.id: m.stamp for m in inbox[i]}


# ------------------------------------------------------------------- equivalences
def run_consensus(channel, seed=0, steps=60, n=8):
    x0 = random_positions(n, 4.0, 3)
    sim = Simulation(x0, lambda i: ConsensusController(0.5), lambda p: disk_graph(p, 3.0),
                     channel=channel, dt=DT, seed=seed)
    return sim.run(steps)


def test_zero_delay_channel_is_exactly_ideal():
    a, b = run_consensus(IdealChannel()), run_consensus(DelayChannel(0.0))
    np.testing.assert_array_equal(a.states, b.states)  # bit for bit, not "close"


def test_composed_noops_are_ideal():
    ch = compose(DelayChannel(0.0), LossChannel(0.0), AsyncChannel(DT, phase=0.0))
    np.testing.assert_array_equal(run_consensus(IdealChannel()).states, run_consensus(ch).states)


# -------------------------------------------------------------------- reproducibility
def noisy():
    return compose(DelayChannel(LogNormal(0.05, 0.8)), LossChannel(0.2), AsyncChannel(0.2))


def test_same_seed_same_run_different_seed_different_run():
    a, b = run_consensus(noisy(), seed=5), run_consensus(noisy(), seed=5)
    c = run_consensus(noisy(), seed=6)
    np.testing.assert_array_equal(a.states, b.states)
    assert not np.array_equal(a.states, c.states)


def test_one_factor_stream_is_independent_of_other_factors():
    """Adding a never-dropping LossChannel must not change what DelayChannel draws."""
    sd = lambda ch: [stamps(x, 0) for x in drive(ch, 30, seed=2)]
    assert sd(DelayChannel(ShiftedExponential(0.0, 0.15))) == sd(
        compose(DelayChannel(ShiftedExponential(0.0, 0.15)), LossChannel(0.0)))


def test_delay_draws_do_not_depend_on_the_graph():
    """Cutting a link must not shuffle the delays of the other links (radius sweeps)."""
    cut = FULL.copy(); cut[2, 3] = cut[3, 2] = False
    mk = lambda: DelayChannel(ShiftedExponential(0.0, 0.15))
    full, part = drive(mk(), 30, seed=1), drive(mk(), 30, adj=cut, seed=1)
    for k in range(5, 30):  # link 0<-1 untouched by the cut: identical trajectory of stamps
        assert stamps(full[k], 0)[1] == stamps(part[k], 0)[1]


# ------------------------------------------------------------------ delay semantics
@pytest.mark.parametrize("k", [1, 2, 5])
def test_constant_delay_k_steps_gives_state_k_steps_old(k):
    out = drive(DelayChannel(k * DT), 20)
    for s in range(20):
        if s < k:
            assert out[s][0] == []  # nothing has arrived yet => nobody is a neighbour
        else:
            for m in out[s][0]:
                assert m.stamp == pytest.approx((s - k) * DT)
                np.testing.assert_allclose(m.state, [m.id, s - k])  # the state of k steps ago


def test_sub_step_delay_rounds_up_to_one_step():
    out = drive(DelayChannel(0.3 * DT), 5)
    assert out[0][0] == []
    assert all(m.age(1 * DT) == pytest.approx(DT) for m in out[1][0])


def test_prime_initial_handshake_gives_initial_state_during_warmup():
    out = drive(DelayChannel(3 * DT, prime_initial=True), 6)
    assert [m.stamp for m in out[2][0]] == [0.0] * 3  # initial state held until k=3 arrives
    assert [m.stamp for m in out[3][0]] == [0.0] * 3
    assert [m.stamp for m in out[4][0]] == [pytest.approx(1 * DT)] * 3


class Scripted:
    """A DelayDist that returns a prepared (N, N) delay matrix per step (for ordering tests)."""

    def __init__(self, per_step):
        self.per_step, self.i = per_step, 0

    def sample(self, rng, shape, cols=None):
        v = self.per_step[min(self.i, len(self.per_step) - 1)]
        self.i += 1
        return np.full(shape, float(v))


def test_overtaken_message_is_discarded_and_counted_under_newest():
    # message sent at step 0 takes 3 steps, the one sent at step 1 is instant: they overtake
    ch = DelayChannel(Scripted([3 * DT, 0.0, 0.0, 0.0, 0.0, 0.0]), reorder="newest")
    out = drive(ch, 6)
    assert stamps(out[1], 0)[1] == pytest.approx(1 * DT)
    assert stamps(out[2], 0)[1] == pytest.approx(2 * DT)
    assert ch.stats["discarded_old"] > 0  # the step-0 message landed at step 3 and was ignored


def test_arrival_policy_can_go_back_in_time():
    # step-0 message: 5.8 steps in flight, lands at t=0.58. Steps 1..5: instant. Step 6: 0.9
    # step (lands at 0.69). So at step 6 (t=0.6) the only thing that arrives is the very old
    # message. "arrival" lets it overwrite the step-5 state; "newest" ignores it.
    script = [5.8 * DT] + [0.0] * 5 + [0.9 * DT] * 4
    newest = drive(DelayChannel(Scripted(script), reorder="newest"), 8)
    arrival = drive(DelayChannel(Scripted(script), reorder="arrival"), 8)
    assert stamps(newest[5], 0)[1] == stamps(arrival[5], 0)[1] == pytest.approx(5 * DT)
    assert stamps(newest[6], 0)[1] == pytest.approx(5 * DT)
    assert stamps(arrival[6], 0)[1] == pytest.approx(0.0)  # information went backwards
    assert stamps(arrival[7], 0)[1] == pytest.approx(6 * DT)  # and recovers


# --------------------------------------------------------------------- loss semantics
def test_total_loss_means_nobody_is_a_neighbour():
    assert all(m == [] for step in drive(LossChannel(1.0), 5) for m in step)


def test_loss_keeps_the_last_message_so_age_grows():
    class Bursts(LossChannel):  # deterministic: lose everything from step 3 on
        def hook_lost(self, k, t, senders=None):
            return np.full((self._n, self._n), k >= 3)

    out = drive(Bursts(), 8)
    assert [stamps(out[k], 0)[1] for k in (2, 3, 7)] == [pytest.approx(2 * DT)] * 1 + [pytest.approx(2 * DT)] * 2


def test_bernoulli_loss_rate():
    ch = LossChannel(0.3)
    drive(ch, 400, n=10, adj=np.ones((10, 10), bool))
    rate = ch.stats["lost"] / ch.stats["sent"]
    assert abs(rate - 0.3) < 0.01


def test_gilbert_elliott_matches_mean_and_burst_length():
    ge = GilbertElliott.from_mean(0.2, 8.0)
    assert ge.mean_loss == pytest.approx(0.2)
    ch = LossChannel(burst=ge)
    n = 10
    ch.reset(n, np.random.default_rng(0))
    seq = np.array([ch.hook_lost(k, 0.0) for k in range(3000)])  # (3000, n, n)
    seq = seq[:, ~np.eye(n, dtype=bool)]
    assert abs(seq.mean() - 0.2) < 0.02
    runs = []
    for col in seq.T:  # mean length of runs of consecutive losses
        d = np.diff(np.concatenate([[0], col.astype(int), [0]]))
        runs += list(np.flatnonzero(d == -1) - np.flatnonzero(d == 1))
    assert abs(np.mean(runs) - 8.0) < 1.0  # Bernoulli(0.2) would give a mean run of only 1.25


def test_link_leaving_range_forgets_its_message():
    on = lambda k: FULL if k not in (3, 4) else np.zeros_like(FULL)
    out = drive(DelayChannel(0.0), 7, adj=on)
    assert out[3][0] == [] and out[4][0] == []
    assert [m.stamp for m in out[5][0]] == [pytest.approx(5 * DT)] * 3  # not the pre-gap message


def test_in_flight_message_is_dropped_if_link_breaks_before_arrival():
    on = lambda k: FULL if k != 2 else np.zeros_like(FULL)
    out = drive(DelayChannel(2 * DT), 6, adj=on)
    # message sent at step 0 would land at step 2 but the link is down then
    assert out[2][0] == []
    assert out[3][0][0].stamp == pytest.approx(1 * DT)


# -------------------------------------------------------------------- async semantics
def test_async_publication_intervals_and_phases():
    periods = np.array([2, 3, 4, 5]) * DT
    phases = np.array([0, 1, 2, 3]) * DT
    out = drive(AsyncChannel(periods, phase=phases), 60)
    for j in range(1, 4):  # observe robot j from robot 0
        seen = [stamps(out[k], 0).get(j) for k in range(60)]
        changes = [s for prev, s in zip([None] + seen, seen) if s is not None and s != prev]
        np.testing.assert_allclose(np.diff(changes), periods[j])
        assert changes[0] == pytest.approx(phases[j])
    # robot 1 (phase 1 step) is unknown at step 0: never received => not a neighbour
    assert 1 not in stamps(out[0], 0) and 1 in stamps(out[1], 0)


def test_async_non_multiple_period_publishes_at_exact_continuous_times():
    """Period 2.5 dt: the stamps are the true publication times m * 2.5 dt (the single-dt
    model had to round them onto the grid and alternated between 2 and 3 steps)."""
    out = drive(AsyncChannel(2.5 * DT, phase=0.0), 101, n=4)
    seen = sorted({stamps(out[k], 0)[1] for k in range(101)})
    np.testing.assert_allclose(seen, np.arange(len(seen)) * 2.5 * DT, atol=1e-12)
    # the receiver acts every dt, so the age it holds is (time since last publication) in [0, 2.5 dt)
    ages = [k * DT - stamps(out[k], 0)[1] for k in range(100)]
    assert 0 <= min(ages) and max(ages) < 2.5 * DT + 1e-9
    assert set(np.round(np.array(ages) / DT, 6)) == {0.0, 0.5, 1.0, 1.5, 2.0}  # sawtooth, half-step resolution


def test_async_state_is_last_published_not_current():
    out = drive(AsyncChannel(4 * DT, phase=0.0), 9)
    m = {m.id: m for m in out[7][0]}[1]
    assert m.stamp == pytest.approx(4 * DT)
    np.testing.assert_allclose(m.state, [1, 4])  # the step-4 snapshot, at step 7


def test_async_period_below_control_period_is_allowed_and_nonpositive_rejected():
    out = drive(AsyncChannel(0.25 * DT, phase=0.0), 5)
    assert stamps(out[3], 0)[1] == pytest.approx(3 * DT)  # newer than the previous tick: it is the latest
    with pytest.raises(ValueError):
        AsyncChannel(0.0)


# --------------------------------------------------------------------------- replay
def make_trace(T=30, n=4, seed=0):
    rng = np.random.default_rng(seed)
    m = rng.integers(0, 3, size=(T, n, n)).astype(float) * DT  # 0, 1 or 2 steps, per link
    m[rng.random((T, n, n)) < 0.15] = np.nan  # 15% losses
    return Trace(m, period_s=DT)


def reference_inbox(tr, k, i, n):
    """Brute-force: latest stamp among messages that have arrived by step k on link j->i."""
    best = {}
    for j in range(n):
        if j == i:
            continue
        for s in range(k + 1):
            d = tr.delay_s[s % tr.length, j, i]
            if np.isnan(d) or s + round(d / DT) > k:
                continue
            best[j] = s
    return best


def test_replay_reproduces_trace_pointwise():
    tr = make_trace()
    out = drive(ReplayChannel(tr, end="error"), 30)
    for k in range(30):
        for i in range(4):
            got = {m.id: round(m.stamp / DT) for m in out[k][i]}
            assert got == reference_inbox(tr, k, i, 4), (k, i)


def test_replay_direction_is_sender_to_receiver():
    d = np.zeros((10, 2, 2)); d[:, 0, 1] = 2 * DT  # link 0 -> 1 slow, 1 -> 0 instant
    d[:, 0, 0] = d[:, 1, 1] = np.nan
    out = drive(ReplayChannel(Trace(d, DT)), 6, n=2, adj=np.array([[0, 1], [1, 0]], bool))
    assert out[4][1][0].age(4 * DT) == pytest.approx(2 * DT)  # robot 1 hears 0 late
    assert out[4][0][0].age(4 * DT) == pytest.approx(0.0)  # robot 0 hears 1 live


def test_replay_is_deterministic_and_seed_independent():
    tr = make_trace()
    a = drive(ReplayChannel(tr), 40, seed=1)
    b = drive(ReplayChannel(tr), 40, seed=99)
    assert [stamps(x, 2) for x in a] == [stamps(x, 2) for x in b]


def test_replay_end_modes_and_size_check():
    tr = make_trace(T=5)
    with pytest.raises(IndexError):
        drive(ReplayChannel(tr, end="error"), 8)
    drive(ReplayChannel(tr, end="hold"), 8)
    drive(ReplayChannel(tr, end="loop"), 8)
    with pytest.raises(ValueError):
        drive(ReplayChannel(tr), 2, n=5, adj=np.ones((5, 5), bool))  # trace has only 4 robots
    with pytest.raises(NotImplementedError):
        ReplayChannel(tr, mode="R3")


def test_trace_roundtrip(tmp_path):
    tr = make_trace()
    tr.meta = {"src": "x"}
    tr.send_t_s = np.arange(4 * 30, dtype=float).reshape(4, 30)
    tr.save(tmp_path / "t.npz")
    b = Trace.load(tmp_path / "t.npz")
    np.testing.assert_array_equal(tr.delay_s, b.delay_s)
    np.testing.assert_array_equal(tr.send_t_s, b.send_t_s)
    assert b.period_s == DT and b.meta == {"src": "x"}


def test_marginal_channel_keeps_link_marginals_but_not_order():
    n, T = 3, 4000
    rng = np.random.default_rng(0)
    # AR(1) delay with strong memory on every link; link (0->1) is systematically slower
    d = np.zeros((T, n, n)); e = rng.normal(size=(T, n, n))
    for t in range(1, T):
        d[t] = 0.9 * d[t - 1] + e[t]
    d = np.exp(0.5 * d) * 0.01; d[:, 0, 1] *= 5
    tr = Trace(d, period_s=DT)
    ch = marginal_channel(tr, n)
    ch.reset(n, np.random.default_rng(0))
    got = np.array([ch._parts[0].hook_delay(k, 0.0) for k in range(T)])  # [t, recv, send]
    got = got[:, :, :]
    assert np.median(got[:, 1, 0]) == pytest.approx(np.median(d[:, 0, 1]), rel=0.15)  # marginal kept
    x = np.log(got[:, 1, 0]); x -= x.mean()
    ac_iid = (x[:-1] * x[1:]).mean() / x.var()
    y = np.log(d[:, 0, 1]); y -= y.mean()
    ac_trace = (y[:-1] * y[1:]).mean() / y.var()
    assert ac_trace > 0.8 and abs(ac_iid) < 0.1  # R1 destroys exactly the temporal correlation


# ------------------------------------------------------------ consensus under delay
def consensus_under_delay(k, steps=400, eps=0.2, n=6):
    """Frozen ring+chords graph, eps = gain*dt = 0.2 (delay-free stable: eps*lmax < 2)."""
    a = np.zeros((n, n), bool)
    for i in range(n):
        a[i, (i + 1) % n] = a[(i + 1) % n, i] = True
    a[0, 3] = a[3, 0] = True
    x0 = random_positions(n, 4.0, 11)
    sim = Simulation(x0, lambda i: ConsensusController(eps / DT), fixed_graph(a),
                     channel=DelayChannel(k * DT), dt=DT)
    tr = sim.run(steps)
    return tr, x0, fiedler_value(a)


def test_consensus_delay_known_behaviour_recorded_not_assumed():
    """Observed (not derived): small constant delay still reaches consensus, but the
    agreement value drifts away from the initial average, because with delayed neighbours
    but a current own state the update no longer sums to zero over the graph. A long
    delay (20 steps) rings and has not settled after 400 steps. Numbers are measured on the run below."""
    res = {}
    for k in (0, 1, 3, 8, 20):
        tr, x0, _ = consensus_under_delay(k)
        res[k] = (disagreement(tr.states)[-1], np.linalg.norm(tr.states[-1].mean(0) - x0.mean(0)))
    print("delay k -> (final disagreement, mean drift):", {k: tuple(np.round(v, 6)) for k, v in res.items()})
    assert res[0][0] < 1e-6 and res[0][1] < 1e-9  # ideal: converges to the exact average
    assert res[1][0] < 1e-3 and res[3][0] < 1e-3  # small delay: still converges ...
    assert res[1][1] > 1e-3 and res[3][1] > res[1][1]  # ... but not to the average, drift grows with k
    assert res[20][0] > 0.1  # long delay: still ringing after 400 steps (observed, see print)
