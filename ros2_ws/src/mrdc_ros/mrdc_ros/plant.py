"""ZohPlant: the single-integrator plant ``x' = u`` that one robot integrates for itself.

Why it lives inside the robot (not in a separate world process): a robot's own state must be
FRESH (age 0) when it computes, exactly as in the simulator (L1). A separate world process made
the own-state age depend on that process's load and put a single-threaded bottleneck into the
control loop. Here the robot advances its true state lazily, only when it looks at it:
``x(now) = x(last) + u_held * (now - last)`` (zero-order hold, exact for a piecewise-constant u).

No ROS and no clocks in here: callers pass monotonic ns. Pure numpy, unit-tested.
"""

from __future__ import annotations

import numpy as np

NS = 1_000_000_000


class ZohPlant:
    def __init__(self, x0, t0_ns: int, v_max: float):
        self.x = np.asarray(x0, float).copy()
        self.u = np.zeros(2)
        self.t_last = int(t0_ns)
        self.v_max = float(v_max)

    def advance(self, now_ns: int) -> np.ndarray:
        """Integrate the held command up to ``now_ns`` and return the (copied) state.
        Times before the last update (e.g. the start-up hello messages before t0) are a no-op."""
        dt = (int(now_ns) - self.t_last) / NS
        if dt > 0:
            self.x = self.x + self.u * dt
            self.t_last = int(now_ns)
        return self.x.copy()

    def command(self, u) -> np.ndarray:
        """Hold ``u`` from now on (call ``advance`` first). Actuator limit |u| <= v_max
        (the CBF box already guarantees it; this only guards the nominal-only case).
        Returns the command actually applied."""
        u = np.asarray(u, float).copy()
        nrm = float(np.linalg.norm(u))
        if nrm > self.v_max:
            u *= self.v_max / nrm
        self.u = u
        return u.copy()
