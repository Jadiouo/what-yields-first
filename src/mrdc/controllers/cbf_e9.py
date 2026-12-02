"""E9 opt-in prototypes (docs/e9-plan.md, Parts F-S and F-L). Nothing here changes ``cbf.py``; nothing imports this module unless
an E9 arm asks for it.

``StarFixed`` is an M0-style mitigation (it never looks at a message's age) that makes ONE robot, the "star" j*, fat:
every constraint row that involves j* gets the same fixed extra distance X, for the whole run; every other row stays
at d_safe.

  * robot i != j*:  the row against neighbour j* has radius d_safe + X, all other rows d_safe
  * robot  j*    :  every row has radius d_safe + X   (j*'s rows against everybody)

So the pair (i, j*) is constrained at d_safe + X from BOTH sides, as M5 does for a pair with a stale message, but the
extra distance is asymmetric (only around one robot) and constant (never changes in time, nothing is sudden). The
fallback when the hard QP is infeasible is the filter's default all-rows equal-weight slack, same as M0 and M5.

Why this arm exists: a control for the M5 failure. With a FIXED radius that both sides agree on, the CBF keeps every
row's h near or above 0, so the hard QP is (almost) always feasible and the equal-weight slack that sacrifices fresh
neighbours is (almost) never used; E9 expects no detectable difference from M0 (docs/e9-plan.md 3.1). With X = 0 the
output is bit-identical to M0 (tests/test_cbf_e9.py).

``StarLate`` (E9 Part F-L) is the same fat star, but only inside one time window [t_on, t_on + t_len): before and after
it every row is d_safe (bit-identical to M0). The window is the same for every robot and is read from the control time
``t`` that every controller already gets, so the arm uses only what a controller may know (its own id, the agreed j*,
the time, the neighbour messages) and never the global state. It inflates the circle AFTER the group has crowded,
with fresh data and no age rule: the E9 question "is it the late inflation itself?". The registered window is
t_on = 8.0 s, t_len = 0.8 s (E8 Part D: the single outage starts at 8 s, its longest length is 0.8 s); tests may pass a
shorter one.
"""

from __future__ import annotations

import numpy as np

from mrdc.controllers.cbf import M0, Mitigation, Prepared


class StarFixed(Mitigation):
    """Fixed extra radius ``delta`` on every row that involves robot ``star`` (see the module docstring).

    ``me`` is the id of the robot that owns this mitigation instance (the filter does not pass it to ``prepare``, so it
    is given at construction, one instance per robot, as for every Mitigation)."""

    name = "StarFixed"

    def __init__(self, delta: float, star: int, me: int):
        if delta < 0:
            raise ValueError("delta must be >= 0")
        self.delta, self.star, self.me = float(delta), int(star), int(me)

    def prepare(self, self_state, msgs, t, d_safe):
        base = M0().prepare(self_state, msgs, t, d_safe)
        rad = np.full(len(msgs), d_safe)
        if self.delta:
            if self.me == self.star:
                rad = rad + self.delta
            else:
                rad = np.where(np.array([m.id == self.star for m in msgs], dtype=bool), rad + self.delta, rad)
        return Prepared(base.positions, rad)


class StarLate(StarFixed):
    """``StarFixed`` switched on only for t_on <= t < t_on + t_len (half-open, like E8's single outage table);
    outside the window it returns exactly what M0 returns."""

    name = "StarLate"

    def __init__(self, delta: float, star: int, me: int, t_on: float = 8.0, t_len: float = 0.8):
        super().__init__(delta, star, me)
        if t_len < 0:
            raise ValueError("t_len must be >= 0")
        self.t_on, self.t_len = float(t_on), float(t_len)

    def active(self, t: float) -> bool:
        return self.t_on <= t < self.t_on + self.t_len

    def prepare(self, self_state, msgs, t, d_safe):
        if not self.active(t):
            return M0().prepare(self_state, msgs, t, d_safe)
        return super().prepare(self_state, msgs, t, d_safe)
