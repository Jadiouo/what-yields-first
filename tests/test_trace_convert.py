"""Pilot .npz -> Trace converter (experiments/pilot_to_trace.py), on synthetic pilot data."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

SPEC = importlib.util.spec_from_file_location(
    "pilot_to_trace", Path(__file__).resolve().parents[1] / "experiments" / "pilot_to_trace.py")
p2t = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(p2t)

ROOT = Path(__file__).resolve().parents[1]


def fake_pilot(tmp_path, n=3, msgs=100):
    """Sender s publishes seq q at t0 + 3 s + (q*50 + s) ms; link s->r has delay (1+s+2r) ms,
    except that seq 7 of sender 1 is never received by receiver 2 (a loss)."""
    t0 = 10**12
    pub = {s: t0 + int(3e9) + (np.arange(msgs) * 50 + s) * 10**6 for s in range(n)}
    rows = []
    for s in range(n):
        for q in range(msgs):
            for r in range(n):
                if r == s or (s, q, r) == (1, 7, 2):
                    continue
                rows.append([q, s, pub[s][q], pub[s][q] + (1 + s + 2 * r) * 10**6, r])
    path = tmp_path / "fake.npz"
    np.savez(path, rec=np.array(rows, np.int64), n=n, t0=t0, duration=3 + msgs * 0.05 + 1.0,
             warmup=3, name="fake", **{f"pub_{s}": pub[s] for s in range(n)})
    return path


def test_converter_maps_delay_loss_and_direction(tmp_path):
    tr = p2t.convert(fake_pilot(tmp_path))
    assert tr.n == 3 and tr.length > 90 and tr.period_s == pytest.approx(0.05)
    for s in range(3):
        for r in range(3):
            if s != r:
                assert tr.delay_s[20, s, r] == pytest.approx((1 + s + 2 * r) * 1e-3)  # [t, src, dst]
    assert np.isnan(tr.delay_s[7, 1, 2]) and np.isfinite(tr.delay_s[7, 1, 0])
    assert np.isnan(tr.delay_s[:, 0, 0]).all()
    assert tr.loss_fraction()[1, 2] == pytest.approx(1 / tr.length)
    assert tr.send_t_s[1, 0] == pytest.approx(3.001)  # start-relative, seconds


@pytest.mark.skipif(not (ROOT / "results/pilot_latency/N5_M5_RELIABLE_s0.npz").exists(),
                    reason="pilot data not present")
def test_converter_matches_published_pilot_percentiles():
    tr = p2t.convert(ROOT / "results/pilot_latency/N5_M5_RELIABLE_s0.npz")
    fin = tr.delay_s[np.isfinite(tr.delay_s)] * 1e3
    # pilot summary.md run 1, N=5/M=5/RELIABLE/no stress: p50 0.177, p99 1.105 ms
    assert np.percentile(fin, 50) == pytest.approx(0.177, rel=0.05)
    assert np.percentile(fin, 99) == pytest.approx(1.105, rel=0.05)
