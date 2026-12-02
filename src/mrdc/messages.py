"""The only thing one robot ever learns about another: a NeighborMsg."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class NeighborMsg:
    """What robot ``id`` last told us about itself.

    Why a message instead of just reading the neighbour's true state?
    A real robot never sees the world's ground truth; it sees what arrived over the
    network, which may be old (delay), missing (loss) or irregular (async). By forcing
    every controller to consume ``NeighborMsg`` only, the same controller code runs
    unchanged in the ideal simulator, the lossy simulator, and ROS 2 (where the
    message arrives over DDS).

    Attributes:
        id:      sender's robot index.
        state:   sender's state *as of ``stamp``* (not necessarily "now").
        u_prev:  sender's most recent applied control, so a receiver can extrapolate
                 ``state + (t - stamp) * u_prev`` (mitigation M2 in the project plan).
        stamp:   simulation / wall time at which ``state`` was measured. Receiver can
                 compute the information age as ``t - stamp``.
        a_ji_rep, t_rep: OPTIONAL age report for mitigation M5 (docs/e5-additions-draft.md s2).
                 ``t_rep`` = the sender's last computation instant, ``a_ji_rep`` = the age of the
                 RECEIVER's data that the sender used then (A_ji(t_rep)). Both default to None
                 ("no report"): messages of channels/controllers that do not report are exactly the
                 old messages. ``t_rep`` set but ``a_ji_rep`` None means the sender has computed but
                 never heard the receiver (it cannot list robots it never heard).
    """

    id: int
    state: np.ndarray
    u_prev: np.ndarray
    stamp: float
    a_ji_rep: float | None = None
    t_rep: float | None = None

    def age(self, t: float) -> float:
        """Age of information (AoI) of this message at time ``t``."""
        return t - self.stamp
