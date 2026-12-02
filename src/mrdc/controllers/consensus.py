"""Consensus / rendezvous (Phase A2): u_i = k * sum_{j in N_i} (x_j - x_i).

Reference: Olfati-Saber, Fax, Murray, Proc. IEEE 2007.

Stacked over all robots this is x' = -k L x (L = graph Laplacian). The mean of x is
conserved on an undirected graph (1^T L = 0), and disagreement decays like
exp(-k lambda_2 t) when the graph is connected. A disconnected graph converges
component by component, each to its own mean.

Discrete-time stability (the classic pitfall: "too large a step oscillates").
The simulator applies u for one dt (zero-order hold, explicit Euler), so
    x[t+1] = (I - eps L) x[t],   eps = k * dt.
On the disagreement subspace the eigenvalues of (I - eps L) are 1 - eps*lambda_i.
All of them must lie strictly inside (-1, 1):
    eps * lambda_max < 2           (exact condition)
Since lambda_max <= 2 * Delta_max (Delta_max = largest degree, Gershgorin), the
simple, graph-size-free sufficient rule is
    eps < 1 / Delta_max            (then 1 - eps*lambda_i stays in (0, 1]: monotone decay)
Between 1/Delta_max and 2/lambda_max the iteration still converges but the fast modes
have negative multipliers, so the error flips sign every step (ringing). Beyond
2/lambda_max the fastest mode has |multiplier| > 1: it alternates sign and *grows*
-- the robots overshoot their neighbours by more than they were apart. Note the
bound depends on the degree of the densest robot, so a graph that gets denser while
robots cluster (disk graph) can push a previously fine step size over the limit.

Only ``neighbor_msgs`` is used (positions as last received), so delayed or missing
messages degrade this controller exactly as they would on a real network.
"""

from __future__ import annotations

import numpy as np

from mrdc.controllers.base import Controller


class ConsensusController(Controller):
    """Args:
    gain: k in u = k * sum (x_j - x_i). The effective discrete step is eps = gain * dt.
    """

    def __init__(self, gain: float = 1.0):
        self.gain = gain

    def compute(self, self_id, self_state, neighbor_msgs, t):
        u = np.zeros_like(self_state, dtype=float)
        for m in neighbor_msgs:
            u += m.state - self_state  # a_ij = 1 for every neighbour
        return self.gain * u
