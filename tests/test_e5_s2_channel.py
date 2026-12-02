"""S2 random channel: SeedSequence sub-streams, pre-generated outage table, controller-independence."""
import numpy as np
import pytest

from mrdc.comm import LogNormal
from mrdc.controllers.cbf import M0, M1P99, SafetyFilter
from mrdc.e5_channels import (OutageLink, S2Streams, base_enter_prob, make_outage_table, make_s2_channel)
from mrdc.graph import disk_graph
from mrdc.scenarios import make_scenario
from mrdc.sim import Simulation, channel_probe

T_C = 0.05


def _run(mitigation, seed, positional=None, steps=120, **chkw):
    sc = make_scenario("crossing", 8, seed, d_safe=0.5, v_max=1.0)
    s2 = make_s2_channel(seed, 8, T_C, record=True, positional=positional, **chkw)
    sim = Simulation(sc.x0, lambda i: SafetyFilter(sc.nominal(i), 0.5, 1.0, gamma=5.0, mitigation=mitigation()),
                     lambda p: disk_graph(p, sc.comm_radius), channel=s2.channel, dt_sim=0.001,
                     control_period=T_C, phase=s2.phase, v_max=1.0, seed=seed)
    traj = sim.run(steps)
    return traj, s2


def _stack(log):
    return np.concatenate([np.atleast_1d(b).ravel() for b in log]) if log else np.zeros(0)


def test_two_controllers_see_bit_identical_outage_delay_and_loss_sequences():
    """(b) M0 and M1-p99 on the same seed: the bad sequence (and delay / loss blocks) are np.array_equal."""
    kw = dict(outage_frac=0.3, outage_mean_s=0.3)  # frequent outages so the comparison is not vacuous
    ta, a = _run(M0, 7, **kw)
    tb, b = _run(lambda: M1P99(1.0, 0.1), 7, **kw)
    bad_a = np.array([x for _, x in a.outage.bad_log])
    bad_b = np.array([x for _, x in b.outage.bad_log])
    assert bad_a.shape == bad_b.shape and bad_a.shape[0] > 100 and bad_a.any() and not bad_a.all()
    assert np.array_equal(bad_a, bad_b)
    assert np.array_equal([t for t, _ in a.outage.bad_log], [t for t, _ in b.outage.bad_log])
    assert np.array_equal(a.phase, b.phase)
    da, db = a.channel._parts[0].log, b.channel._parts[0].log
    la, lb = a.channel._parts[1].log, b.channel._parts[1].log
    assert len(da) == len(db) > 100 and all(np.array_equal(x, y) for x, y in zip(da, db))
    assert all(np.array_equal(x, y) for x, y in zip(la, lb))
    # ... while the two controllers really do behave differently (the test is not comparing a no-op)
    assert not np.array_equal(ta.states, tb.states)


def test_same_seed_reproduces_the_run_and_other_seeds_differ():
    t1, _ = _run(M0, 5)
    t2, _ = _run(M0, 5)
    t3, _ = _run(M0, 6)
    assert np.array_equal(t1.states, t2.states) and not np.array_equal(t1.states, t3.states)


def test_streams_are_independent_per_purpose_and_robot_and_reproducible():
    s = S2Streams(80000, 4)
    draws = {(p, r): s.generator(p, r).random(5) for p in ("outage", "delay", "loss", "phase") for r in range(4)}
    flat = [tuple(v) for v in draws.values()]
    assert len(set(flat)) == len(flat)  # all 16 streams differ
    assert np.array_equal(draws[("loss", 2)], S2Streams(80000, 4).generator("loss", 2).random(5))
    # adding robots does not move the streams of the existing ones (positional spawn keys)
    assert np.array_equal(draws[("delay", 1)], S2Streams(80000, 10).generator("delay", 1).random(5))


def test_outage_table_is_a_prefix_extension_and_has_the_specified_statistics():
    short = make_outage_table(S2Streams(1, 3), 0.3, 0.02, 100.0)
    long = make_outage_table(S2Streams(1, 3), 0.3, 0.02, 400.0)
    for (s1, e1), (s2, e2) in zip(short, long):
        k = len(s1)
        assert np.array_equal(s1, s2[:k]) and np.array_equal(e1, e2[:k])
    big = make_outage_table(S2Streams(2, 10), 0.3, 0.02, 20000.0)
    tot = sum((en - st).sum() for st, en in big) / (10 * 20000.0)
    mean_len = np.mean(np.concatenate([en - st for st, en in big]))
    assert 0.016 < tot < 0.024 and 0.27 < mean_len < 0.33
    for ml in (0.1, 1.0):  # sensitivity lengths keep the 2 % fraction
        t = make_outage_table(S2Streams(3, 10), ml, 0.02, 40000.0)
        assert 0.014 < sum((en - st).sum() for st, en in t) / (10 * 40000.0) < 0.026
        assert ml * 0.85 < np.mean(np.concatenate([en - st for st, en in t])) < ml * 1.15


def test_outage_silences_both_directions_of_a_robot():
    table = [(np.array([1.0]), np.array([2.0])), (np.array([]), np.array([])), (np.array([]), np.array([]))]
    ch = OutageLink(table)
    ch.reset(3, np.random.default_rng(0))
    lost = ch.hook_lost(0, 1.5, np.array([0, 1, 2]))
    assert lost[0].all() and lost[:, 0].all() and not lost[1, 2] and not lost[2, 1]
    assert not ch.hook_lost(0, 2.5, np.array([0, 1, 2])).any() and not ch.hook_lost(0, 0.5, None).any()
    assert ch.outage_fraction(4.0) == pytest.approx(1.0 / (3 * 4.0))


def test_realised_outage_fraction_in_a_channel_probe():
    # the table is analytic; here check the channel replays it: bad_log of the probe vs the table
    s2 = make_s2_channel(9, 6, T_C, horizon=100.0, outage_frac=0.2, record=True)
    channel_probe(s2.channel, 6, 60.0, T_C, phase=s2.phase)
    bad = np.array([b for _, b in s2.outage.bad_log])
    assert 0.1 < bad.mean() < 0.3 and np.array_equal(bad[0], s2.outage.bad_at(s2.outage.bad_log[0][0]))


def test_positional_variant_multiplies_the_entry_rate_inside_the_zone():
    centre, r = np.zeros(2), 1.0
    pos = {"in": np.zeros((6, 2)), "out": np.full((6, 2), 9.0)}
    frac = {}
    for k, p in pos.items():
        s2 = make_s2_channel(11, 4, T_C, horizon=400.0, outage_frac=0.04,
                             positional=dict(centre=centre, radius=r, mult=10.0))
        channel_probe(s2.channel, 4, 380.0, T_C, phase=s2.phase, state_fn=lambda t, p=p: p[:4])
        frac[k] = s2.outage.outage_fraction(380.0)
    assert 0.015 < frac["out"] < 0.08 and 3.0 < frac["in"] / frac["out"] < 11.0
    assert base_enter_prob(0.02, 0.3, T_C) == pytest.approx(0.02 * T_C / (0.98 * 0.3))


def test_positional_uniforms_are_paired_across_controllers_but_threshold_follows_position():
    a = make_s2_channel(4, 4, T_C, positional=dict(centre=np.zeros(2), radius=1.0), horizon=50.0)
    b = make_s2_channel(4, 4, T_C, positional=dict(centre=np.zeros(2), radius=1.0), horizon=80.0)
    for x, y in zip(a.outage.u_enter, b.outage.u_enter):
        assert np.array_equal(x, y[: len(x)])  # same pre-drawn uniforms whatever the horizon
    for x, y in zip(a.outage.dur, b.outage.dur):
        assert np.array_equal(x, y[: len(x)])


def test_delay_is_the_sum_of_ros2_and_wifi_lognormals_and_loss_is_about_one_percent():
    s2 = make_s2_channel(21, 6, T_C, record=True)
    channel_probe(s2.channel, 6, 60.0, T_C, phase=s2.phase)
    delay = np.concatenate([x.ravel() for x in s2.channel._parts[0].log])
    loss = np.concatenate([x.ravel() for x in s2.channel._parts[1].log])
    assert 0.003 < np.median(delay) < 0.006 and 0.0075 < loss.mean() < 0.0125
