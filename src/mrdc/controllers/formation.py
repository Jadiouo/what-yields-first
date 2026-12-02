"""Displacement-based formation control (Phase A3).

    u_i = k * sum_{j in N_i} [ (x_j - x_i) - (p_j - p_i) ]

p_i is robot i's slot in the target shape (an *offset*, not a world position). Define
the shifted variable e_i = x_i - p_i. Then u_i = k * sum_j (e_j - e_i): plain consensus
on e. So e converges to a common vector c, i.e. x_i = p_i + c: the shape is reached
exactly, translated by c = mean(x0 - p) (the mean of e is conserved). Orientation is
fixed by the offsets (displacement-based control needs a shared heading); absolute
position is free. All the stability/rate results of consensus.py carry over unchanged
with e in place of x.

Offsets are static mission configuration given to the constructor: the controller
never reads any global state. Robot i needs only its own slot and its neighbours'
slots (``offsets[msg.id]``), which a real mission file would also contain.
"""

from __future__ import annotations

import numpy as np

from mrdc.controllers.base import Controller


class FormationController(Controller):
    """Args:
    offsets: (N, 2) target slots p_j for ALL robots (indexed by robot id).
    gain:    k; discrete step eps = gain * dt (same stability rule as consensus).
    """

    def __init__(self, offsets: np.ndarray, gain: float = 1.0):
        self.offsets = np.asarray(offsets, dtype=float)
        self.gain = gain

    def compute(self, self_id, self_state, neighbor_msgs, t):
        p_i = self.offsets[self_id]
        u = np.zeros_like(self_state, dtype=float)
        for m in neighbor_msgs:
            u += (m.state - self_state) - (self.offsets[m.id] - p_i)
        return self.gain * u


# ---- target shapes: all centred on the origin, returned as (N, 2) offsets ----------
def line_offsets(n: int, spacing: float = 1.0) -> np.ndarray:
    """Robots evenly spaced on the x axis."""
    x = (np.arange(n) - (n - 1) / 2.0) * spacing
    return np.stack([x, np.zeros(n)], axis=1)


def circle_offsets(n: int, radius: float = 2.0) -> np.ndarray:
    """Robots evenly spaced on a circle."""
    a = 2 * np.pi * np.arange(n) / n
    return radius * np.stack([np.cos(a), np.sin(a)], axis=1)


def v_offsets(n: int, spacing: float = 1.0, half_angle: float = np.pi / 6) -> np.ndarray:
    """V (flock) shape: leader at the tip, followers alternate left/right behind it."""
    pts = [[0.0, 0.0]]
    for k in range(1, n):
        rank = (k + 1) // 2
        side = 1.0 if k % 2 else -1.0
        pts.append([-rank * spacing * np.cos(half_angle), side * rank * spacing * np.sin(half_angle)])
    p = np.array(pts)
    return p - p.mean(axis=0)
