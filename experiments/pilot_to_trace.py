"""Convert Phase-0 pilot recordings (results/pilot_latency/*.npz) into mrdc Trace files.

READ-ONLY on the pilot: it only opens the pilot's .npz files; nothing under
experiments/pilot_latency/ or the pilot results is modified. Output defaults to
results/traces/<condition>.npz (format: docs/trace-format.md).

Pilot record layout (see experiments/pilot_latency/pilot.py):
    rec        (M, 5) int64 columns seq, sender, send_ns, recv_ns, receiver
    pub_<i>    (n_i,) int64 send_ns of robot i's messages, indexed by seq
    n, t0 (ns, common start), duration, warmup  scalars

Conversion choices (each one changes what a replay means):
  * One-way delay = (recv_ns - send_ns) / 1e9. Valid because all pilot processes share
    CLOCK_MONOTONIC on one machine (no clock offset); on a multi-machine trace the
    offset must be removed before this step.
  * Window: messages whose send time lies in [t0 + warmup, t0 + duration - 1 s], the
    same window analyze.py uses for its statistics, so trace statistics match the
    reported pilot table.
  * Time axis: trace index t of sender s is the t-th message it published INSIDE the
    window (seq = first_seq_s + t). rclpy timers sometimes skip a period; those skips
    are not visible on the index axis (they are in ``send_t_s``). All senders are cut to
    the shortest count so the array is rectangular.
  * Lost message: an in-window seq that no receiver logged for that link -> NaN.
    Duplicates (never seen in the pilot) keep the earliest arrival.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mrdc.trace import Trace  # noqa: E402

PERIOD_S = 0.05  # the pilot publishes at 20 Hz (T_c = 50 ms)
TAIL_S = 1.0  # same tail exclusion as pilot_latency/analyze.py


def convert(path: str | Path) -> Trace:
    z = np.load(path)
    rec, n = z["rec"], int(z["n"])
    t0, dur, wu = int(z["t0"]), float(z["duration"]), float(z["warmup"])
    lo, hi = t0 + int(wu * 1e9), t0 + int((dur - TAIL_S) * 1e9)
    pub = [z[f"pub_{i}"] for i in range(n)]
    first, count = np.zeros(n, int), np.zeros(n, int)
    for s in range(n):
        inw = np.flatnonzero((pub[s] >= lo) & (pub[s] <= hi))
        first[s], count[s] = inw[0], len(inw)
    T = int(count.min())
    delay = np.full((T, n, n), np.inf)
    seq, snd, rcv = rec[:, 0], rec[:, 1], rec[:, 4]
    idx = seq - first[snd]
    keep = (idx >= 0) & (idx < T) & (snd != rcv)
    d = (rec[:, 3] - rec[:, 2]) / 1e9
    np.minimum.at(delay, (idx[keep], snd[keep], rcv[keep]), d[keep])  # earliest arrival wins
    delay[np.isinf(delay)] = np.nan
    delay[:, np.arange(n), np.arange(n)] = np.nan
    send_t = np.stack([(pub[s][first[s]:first[s] + T] - t0) / 1e9 for s in range(n)])
    meta = {k: (z[k].item() if z[k].ndim == 0 else None) for k in
            ("name", "n", "m", "qos", "depth", "stress", "duration", "warmup", "cpu_busy",
             "load1_start", "load1_end") if k in z.files}
    meta["source"] = str(Path(path).name)
    return Trace(delay, PERIOD_S, send_t, meta)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="+", help="pilot .npz files (read only)")
    ap.add_argument("--out", default=str(ROOT / "results" / "traces"))
    a = ap.parse_args()
    for f in a.files:
        tr = convert(f)
        run = Path(f).parent.name if Path(f).parent.name.startswith("run") else "run1"
        out = Path(a.out) / f"{run}_{Path(f).stem}.npz"
        tr.save(out)
        fin = tr.delay_s[np.isfinite(tr.delay_s)]
        print(f"{out.name}: T={tr.length} N={tr.n} loss={np.isnan(tr.delay_s).sum() - tr.length * tr.n:d} "
              f"p50={np.median(fin) * 1e3:.2f} p99={np.percentile(fin, 99) * 1e3:.2f} "
              f"max={fin.max() * 1e3:.1f} ms")


if __name__ == "__main__":
    main()
