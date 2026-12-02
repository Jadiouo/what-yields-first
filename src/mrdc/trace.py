"""Measured link traces (the bridge from ROS 2 measurements to the L1 simulator).

A Trace is "what the network did": for every directed link and every message index,
the one-way delay, or NaN if the message never arrived. ``ReplayChannel`` (comm.py)
plays it back inside the simulator, so the SAME controller that ran on ROS 2 can be
re-run against the SAME network behaviour (RQ2 in the project plan). The on-disk format is
documented in docs/trace-format.md; this module is the only code that reads/writes it.

Index convention (differs from the simulator on purpose, see below):
    delay_s[t, src, dst]    t = message index, src = sender, dst = receiver
The simulator and CommChannel use [receiver, sender] (adjacency[i, j] = "j is heard by
i"). A trace is naturally "sender -> receiver" (that is how a network is described and
how the pilot logged it), so we keep that order on disk and transpose once, inside
ReplayChannel. The two orders are the single easiest place to introduce a silent bug,
which is why there is a test that replays an asymmetric trace link by link.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

FORMAT = "mrdc-trace-1"


@dataclass
class Trace:
    """Per-link delay (and loss) sequences.

    Attributes:
        delay_s:  (T, N, N) float, one-way delay in seconds, ``[t, src, dst]``.
                  NaN = the message was sent but never received (loss). The diagonal
                  (src == dst) is unused and stored as NaN.
        period_s: nominal time between message indices (the publisher's period, 0.05 s
                  for the 20 Hz pilot). ReplayChannel maps simulation time to the index
                  by ``round(t / period_s)``.
        send_t_s: optional (N, T): the time at which sender ``src`` actually published
                  message ``t``, seconds since the trace start. Not needed by R2; it is
                  the data an R3 (callback-time) replay is built from, so it is stored
                  now rather than re-extracted from the raw pilot files later.
        meta:     free-form dict (source file, QoS, machine load, ...), kept as JSON.
    """

    delay_s: np.ndarray
    period_s: float
    send_t_s: np.ndarray | None = None
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        d = np.asarray(self.delay_s, dtype=float)
        if d.ndim != 3 or d.shape[1] != d.shape[2]:
            raise ValueError(f"delay_s must be (T, N, N), got {d.shape}")
        if np.nanmin(d, initial=0.0) < 0:
            raise ValueError("negative delay in trace (clock offset not removed?)")
        if self.period_s <= 0:
            raise ValueError("period_s must be positive")
        if self.send_t_s is not None:
            s = np.asarray(self.send_t_s, dtype=float)
            if s.shape != (d.shape[1], d.shape[0]):
                raise ValueError(f"send_t_s must be (N, T)={(d.shape[1], d.shape[0])}, got {s.shape}")
            self.send_t_s = s
        self.delay_s = d

    @property
    def length(self) -> int:
        return self.delay_s.shape[0]

    @property
    def n(self) -> int:
        return self.delay_s.shape[1]

    def loss_fraction(self) -> np.ndarray:
        """(N, N) fraction of NaN per link, ``[src, dst]``; diagonal is 0."""
        lost = np.isnan(self.delay_s).mean(axis=0)
        np.fill_diagonal(lost, 0.0)
        return lost

    def scaled(self, factor: float) -> "Trace":
        """The same trace with every delay multiplied by ``factor`` (losses unchanged).

        A crude "heavier load" what-if (RQ2 sensitivity): the shape of each link's
        delay series, its autocorrelation and the cross-link correlation are kept, only
        the scale moves. Not a measurement of a loaded system; say so wherever it is used.
        """
        if factor < 0:
            raise ValueError("factor must be >= 0")
        meta = dict(self.meta)
        meta["delay_scale"] = float(meta.get("delay_scale", 1.0)) * float(factor)
        return Trace(self.delay_s * factor, self.period_s, self.send_t_s, meta)

    def save(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = dict(format=np.array(FORMAT), delay_s=self.delay_s,
                      period_s=np.array(self.period_s), meta_json=np.array(json.dumps(self.meta)))
        if self.send_t_s is not None:
            arrays["send_t_s"] = self.send_t_s
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path) -> "Trace":
        z = np.load(path, allow_pickle=False)
        if str(z["format"]) != FORMAT:
            raise ValueError(f"{path}: unknown trace format {z['format']!r}, expected {FORMAT}")
        return cls(
            delay_s=z["delay_s"],
            period_s=float(z["period_s"]),
            send_t_s=z["send_t_s"] if "send_t_s" in z.files else None,
            meta=json.loads(str(z["meta_json"])),
        )
