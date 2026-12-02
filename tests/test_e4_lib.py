"""experiments/e4_lib.py: L2 run -> trace extraction and the R0-R2 channels (no rclpy)."""
import importlib.util
import sys
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1] / "experiments"
sys.path.insert(0, str(EXP))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, EXP / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


e0 = _load("e0_analyze")
e4 = _load("e4_lib")

NS = 10**9
TC = 0.05
T0 = 10 * NS


def fake_run(drop=(2, 1, 3), skip=(1, 4)):
    """3 robots, phases 0/20/40 ms, 20 messages each, transport 2 ms (+ 1 ms * sender id).
    ``drop`` = (sender, receiver, seq) never received; ``skip`` = (sender, seq) never sent
    (a skipped period: the later messages keep their seq but the sender's timer slipped, so the next
    message lands one period later)."""
    n, K = 3, 20
    phases = [0.0, 0.020, 0.040]
    pub, recv, use = {}, {i: [] for i in range(n)}, {}
    for j in range(n):
        rows = [[-2, 0, T0 - 6e8, T0 - 6e8, T0 - 6e8], [-1, 0, T0 - 3e8, T0 - 3e8, T0 - 3e8]]
        shift = 0
        for s in range(K):
            if (j, s) == skip:
                shift = 1  # this message is sent one period late instead of at slot s
            t = T0 + phases[j] * NS + (s + shift) * TC * NS
            rows.append([s, t, t, t, t])
            for i in range(n):
                if i != j and (j, i, s) != drop:
                    recv[i].append([j, s, t, t, t + (2 + j) * 1e6])
        pub[j] = np.array(rows, float)
    robots = {}
    for i in range(n):
        robots[i] = dict(pub=pub[i], recv=np.array(recv[i], float), use=np.zeros((0, 8)), tick=np.zeros((0, 9)))
    cfg = dict(n=n, t_c=TC, t0_ns=T0, duration=K * TC, phases=phases)
    return dict(cfg=cfg, robots=robots)


def test_extract_delays_loss_and_skipped_period():
    tr = e4.extract(fake_run(), e0)
    d = tr["delay_s"].astype(float)
    assert d.shape[1:] == (3, 3)
    # phases 0, 20, 40 ms -> index = round(phase/TC) + seq: sender 2 (40 ms) is shifted by one
    assert np.isclose(d[3, 0, 1], 0.002, atol=1e-6) and np.isclose(d[3, 1, 0], 0.003, atol=1e-6)
    assert np.isclose(d[3 + 1, 2, 0], 0.004, atol=1e-6)  # sender 2, seq 3 -> idx 4
    assert np.isnan(d[3 + 1, 2, 1])  # the dropped message stays a loss
    assert np.isnan(d[:, 1, 1]).all()  # diagonal unused
    # sender 1 skipped a period at seq 4: its seq-4 message sits at idx 5, idx 4 repeats idx 3's delay
    assert np.isclose(d[4, 1, 0], d[3, 1, 0])
    assert np.isnan(d[:, 0, 1]).sum() == 0  # no loss on a healthy link (fill does not create NaN)


def test_save_load_roundtrip(tmp_path):
    tr = e4.extract(fake_run(), e0)
    e4.save_trace(tmp_path / "t.npz", tr)
    back = e4.load_trace(tmp_path / "t.npz")
    assert back["cfg"]["n"] == 3 and np.allclose(back["phases"], [0, 0.02, 0.04])
    assert np.allclose(back["delay_s"], tr["delay_s"], equal_nan=True)


def test_empirical_age_channel_draws_from_pool_only():
    pool = np.array([0.013, 0.037])
    ch = e4.EmpiricalAgeChannel(pool, TC)
    ch.reset(3, np.random.default_rng(0))
    st = np.zeros((3, 2))
    adj = np.ones((3, 3), bool)
    for k in range(10):
        t = 1.0 + k * TC
        st = st + 0.01
        ch.start(t, st, np.zeros((3, 2)), adj) if k == 0 else ch.send(t, np.arange(3), st, np.zeros((3, 2)), adj)
        out = ch.receive(t, np.arange(3), adj, st, np.zeros((3, 2)))
        ages = np.array([t - m.stamp for box in out for m in box])
        assert len(ages) == 6 and np.all(np.isclose(ages[:, None], pool[None]).any(axis=1))


def test_level_channels_build_and_r2_replays_the_trace():
    tr = e4.extract(fake_run(), e0)
    tr["cfg"] = tr_cfg = dict(n=3, t_c=TC, scenario="swap", seed=0, gamma=1.0, d_safe=0.5, v_max=1.0)
    tr["ages_s"] = np.array([0.01, 0.02], np.float32)
    for lv in e4.LEVELS:
        ch, phase = e4.level_channel(lv, tr)
        assert (phase is None) == (lv == "R0")
    ch, _ = e4.level_channel("R2", tr)
    ch.reset(3, np.random.default_rng(0))
    # sender 1 -> receiver 0 at t = 3 slots: trace delay 3 ms; hook matrix is [receiver, sender]
    dl = ch.hook_delay(0, 3 * TC, np.arange(3))
    assert np.isclose(dl[0, 1], 0.003, atol=1e-6) and np.isnan(dl[1, 1])
