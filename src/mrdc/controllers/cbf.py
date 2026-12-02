"""Distributed control-barrier-function safety filter (Phase A5, single integrator).

Reference: Wang, Ames, Egerstedt, "Safety Barrier Certificates for Collisions-Free
Multirobot Systems", IEEE T-RO 2017.

What it does
------------
``SafetyFilter`` wraps ANY nominal ``Controller``. Every robot solves its own tiny QP

    min_u  || u - u_nom ||^2
    s.t.   -2 (p_i - p_j)^T u  <=  (gamma/2) * h_ij        for every neighbour j
           |u_x|, |u_y| <= v_max / sqrt(2)                 (box inside the speed ball)

with h_ij = ||p_i - p_j||^2 - d_safe^2  ("safe" means h_ij >= 0).

Why the constraint looks like that
----------------------------------
For x' = u:  d/dt h_ij = 2 (p_i - p_j)^T (u_i - u_j).  A (zeroing) barrier condition asks
d/dt h_ij >= -gamma * h_ij, which keeps h_ij >= 0 forever if it starts >= 0 (h can only
decay towards 0 at rate gamma, never cross it). That condition couples u_i AND u_j,
which a decentralised robot cannot choose jointly.

Wang 2017's trick -- equal responsibility: each robot enforces HALF of the budget on its
own control only,
      robot i :   2 (p_i - p_j)^T u_i  >= -(gamma/2) h_ij      <=>  -2 D^T u_i <= (gamma/2) h
      robot j :  -2 (p_i - p_j)^T u_j  >= -(gamma/2) h_ij      (same with D -> -D)
Adding the two gives 2 D^T (u_i - u_j) >= -gamma h_ij, the joint condition, with no
communication of u at all. Nobody has to negotiate.

THE PREMISE: the sum only reproduces the joint condition if both robots use the SAME
D = p_i - p_j (and the same h_ij). In the ideal simulator (L0) both read exact current
positions, so they do. With stale neighbour information (delay, loss, async) robot i
uses D_i = p_i(t) - p_j(t - tau_j) and robot j uses D_j = p_j(t) - p_i(t - tau_i), and
D_i != -D_j: the two halves no longer add up to a valid certificate and the guarantee is
void. Quantifying how often and how badly that breaks safety is the research question;
the mitigation hook below is where M1-M6 repair (or work around) the premise.

Between control instants (multi-rate time model, sim.py). A robot computes u at its control
instants t_k = phase + k*T_c and HOLDS it (zero-order hold) for T_c; the physics runs on the
finer dt_sim grid. With every robot synchronous (same phase) and FRESH information, the
two held controls give delta = u_i - u_j constant on [t_k, t_k + T_c], so with s in [0, T_c]
      h(t+s) = h + s * hdot + s^2 ||delta||^2,   hdot = 2 D^T delta >= -gamma h
      => h(t+s) >= h (1 - gamma s) >= 0     as long as   gamma * T_c <= 1.
The condition is on the HOLD length T_c (the time a control stays frozen), not on dt_sim:
the integration step is irrelevant for single-integrator ZOH motion, which is exactly
linear. It covers the stretch BETWEEN control instants as well, which is why the violation
metric (metrics.py) looks at the dt_sim trajectory and the straight segments, not only at
control instants. Choose gamma <= 1/T_c (here gamma = 1, T_c = 0.05: 0.05 <= 1).

THE GUARANTEE CAN FAIL EVEN WITH FRESH INFORMATION when clocks are not synchronous. Robot i
solves its QP at t_i with D(t_i) and holds u_i until t_i + T_c; robot j solves at t_j != t_i
with D(t_j) and holds u_j. Then the sum of the two half-constraints is not the joint barrier
condition for any single D: the premise (same D, same h, same hold window; see "THE PREMISE"
above) is violated by the phase offset alone, with zero delay and zero loss, because each
robot's certificate refers to a different instant and to the other robot's control of a
different window. Nothing in this file repairs that, deliberately: how much it matters is a
measured quantity (experiments/a5_cbf.py part (d), "random phase" rows), not a bug and not a
proven bound.

Speed limit: the world clips ||u|| to v_max AFTER the controller (sim.py step 4). A clip
would silently change u and break the certificate, so the filter enforces the limit
inside the QP. A true ball constraint is quadratic; the inscribed square
|u_x|,|u_y| <= v_max/sqrt(2) is linear, guarantees ||u|| <= v_max (the sim's clip then does
nothing) and costs some conservatism in the diagonal directions.

When the QP is infeasible
-------------------------
With exact information and h >= 0, u = 0 satisfies every constraint (rhs >= 0), so the QP
is ALWAYS feasible: infeasibility cannot occur in L0 unless the start is already unsafe.
It appears when information is stale (h computed from old data can be < 0), or the start
is unsafe, or a robot is boxed in by neighbours on several sides. Options (``fallback``):

  "slack" (default)  min ||u-u_nom||^2 + rho ||s||^2, s >= 0 relaxing the barrier rows.
                     Why default: it degrades smoothly. It picks the control that
                     violates the barrier conditions LEAST (in the squared sense) while
                     still staying close to u_nom, and it moves AWAY from the neighbour
                     when h < 0, which "stop" does not. The box (speed limit) stays hard.
                     Costs a second solve, only when the hard QP failed.
  "stop"             u = 0. Simple and obviously bounded, but it cannot recover from
                     h < 0 (the neighbour may keep coming), and in a crowd it freezes
                     robots that could still escape. Kept as an ablation.

Every fallback is counted in ``stats`` -- the infeasible rate is a study metric.

Mitigation hook (M0-M6)
-----------------------
The filter itself never changes between mitigations. A ``Mitigation`` object answers one
question: given what robot i has received, which neighbour positions should the QP
believe, and how far apart must they stay? (``prepare``). M0 = believe messages as they
are, keep d_safe. M1 = same positions, d_safe + 2 v_max tau_hat (M1-p99: tau_hat = the p99
of the information age). M2 = extrapolate the neighbour to "now". D = only a bigger d_safe
(the fair control for M1/M5: same conservatism, no age information). M5 = per-neighbour margin
from BOTH directions' ages. M6 = a one-sided "ghost" row for neighbours whose data is too old
(alone or together with M5). M4 is still a skeleton (extension, not in the E5 core).
Definitions, derivations and the frozen rules: docs/e5-additions-draft.md.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from qpsolvers import solve_qp

from mrdc.controllers.base import Controller
from mrdc.messages import NeighborMsg


# ------------------------------------------------------------------------ mitigations
@dataclass
class Prepared:
    """What the QP is told about the neighbourhood.

    positions: (m, 2) where the QP believes each neighbour is.
    d_safe:    (m,)   required separation per neighbour. Per-neighbour (not one scalar)
               because M1/M5/M6 scale the margin with each message's age.
    one_sided: (m,) bool or None. True = this neighbour gets the M6 "ghost" row instead of the
               half-budget pair row (see ``SafetyFilter._constraints``). None = no ghost rows,
               and then the QP is exactly the pre-E5 one. For a ghost row ``d_safe[k]`` is the
               ghost radius d_safe + v_max * min(age, A_cap).
    n_rep_missing / n_never_heard: M5 counters (rules 3 and 4), added to the filter's stats.
    """

    positions: np.ndarray
    d_safe: np.ndarray
    one_sided: np.ndarray | None = None
    n_rep_missing: int = 0
    n_never_heard: int = 0


class Mitigation(ABC):
    """Insertion point for M0-M6: neighbour preprocessing + effective safety distance."""

    name = "base"
    needs_report = False  # True for M5: the filter then reports the ages it used (a_ji_rep)

    @abstractmethod
    def prepare(
        self,
        self_state: np.ndarray,
        msgs: Sequence[NeighborMsg],
        t: float,
        d_safe: float,
    ) -> Prepared:
        """Turn raw messages into (believed positions, required distances)."""


class M0(Mitigation):
    """No mitigation: Wang 2017 as published. Trust every message as if it were current."""

    name = "M0"

    def prepare(self, self_state, msgs, t, d_safe):
        pos = np.array([m.state[:2] for m in msgs], dtype=float).reshape(-1, 2)
        return Prepared(pos, np.full(len(msgs), d_safe))


class M1(Mitigation):
    """Inflate the safety distance by the worst-case relative drift during the delay.

    If every message is at most tau_hat old and each robot moves at most v_max, then the
    neighbour has moved <= v_max*tau_hat since it was reported -- and so have WE since
    the neighbour last saw us -- so the true separation can be smaller than the believed
    one by at most 2*v_max*tau_hat. Requiring d_safe + 2 v_max tau_hat on believed
    positions therefore leaves the true separation >= d_safe. (Analogy to Capelli 2021
    eq. 11, used for collision rather than connectivity -- an analogy, not a replication.)

    Positions are NOT extrapolated: M1 pays for ignorance with conservatism, which is
    exactly what M2 tries to avoid.
    """

    name = "M1"

    def __init__(self, v_max: float, tau_hat: float):
        self.margin = 2.0 * v_max * tau_hat

    def prepare(self, self_state, msgs, t, d_safe):
        base = M0().prepare(self_state, msgs, t, d_safe)
        return Prepared(base.positions, base.d_safe + self.margin)


class M1P99(M1):
    """M1 with tau_hat = the p99 of the information age of the SAME channel (platform x T_c x level),
    estimated once on the calibration batch and then frozen (e5-additions-draft s2 "M1-p99")."""

    name = "M1-p99"

    def __init__(self, v_max: float, p99: float):
        super().__init__(v_max, p99)
        self.p99 = float(p99)


class M2(Mitigation):
    """Timestamp extrapolation: p_j(t) ~ state + (t - stamp) * u_prev.

    ``u_prev`` is the control the sender was applying up to ``stamp`` (held, so it is also the
    velocity it keeps until its next control instant). Rolling the neighbour forward to "now"
    restores the shared-D premise up to the prediction error: exact for a neighbour that keeps
    its velocity, wrong by v_max * (time since the sender changed its mind) otherwise. No margin.
    """

    name = "M2"

    def prepare(self, self_state, msgs, t, d_safe):
        pos = np.array([m.state[:2] + (t - m.stamp) * m.u_prev[:2] for m in msgs], dtype=float).reshape(-1, 2)
        return Prepared(pos, np.full(len(msgs), d_safe))


class D(Mitigation):
    """Control arm for M1-p99 / M5: ONLY a bigger d_safe, d_safe + delta, no use of any age.

    Depth and collisions are still scored against the original d_safe (that is the experiment's
    job, not this class's). delta is calibrated per cell so D is as conservative as its target
    (experiments/e5_calibrate.py). ``D_M5`` is this class with the delta matched to M5.
    """

    name = "D"

    def __init__(self, delta: float):
        if delta < 0:
            raise ValueError("delta must be >= 0")
        self.delta = float(delta)

    def prepare(self, self_state, msgs, t, d_safe):
        base = M0().prepare(self_state, msgs, t, d_safe)
        return Prepared(base.positions, np.full(len(msgs), d_safe + self.delta))


class M5(Mitigation):
    """Bidirectional age margin: d_ij = d_safe + v_max * (A_ij + A_ji_eff).  (docs/e5-additions-draft.md s2)

    Why: the two half-budgets only add up to the joint barrier condition when i and j use the same
    D. Robot i's D_i uses j's data of age A_ij; j's D_j uses i's data of age a_ji_rep (reported in
    j's message). The inconsistency |D_i + D_j| is at most v_max * (A_ij + a_ji_rep); adding that to
    d_safe is a HEURISTIC (not a safety proof: the report describes j's past behaviour).

    A_ji_eff rules (frozen):
      1. normal (A_ij <= A_max, fields present):   a_ji_rep
      2. report stale (A_ij > A_max):               a_ji_rep + A_ij
      3. fields missing (no t_rep / a_ji_rep with t_rep absent):  A_ij  (symmetric 2x value), n_rep_missing += 1
      4. j never heard i (t_rep present, a_ji_rep None):  a_ji_rep := A_cap (then rules 1/2 as usual), n_never_heard += 1
    Positions are the message positions (no extrapolation).

    With ``m6=True`` (the combined arm M5+M6) a neighbour with A_ij > A_max gets ONLY the M6 one-sided
    ghost row (radius d_safe + v_max * min(A_ij, A_cap)); its M5 pair row is replaced, never added.
    A neighbour therefore has at most one row at any instant.

    ``margin_cap`` (E8; metres, default None = off, bit-identical to the uncapped rule) bounds the age-made
    EXTRA radius of one pair row: d_ij = d_safe + min(v_max * (A_ij + A_ji_eff), margin_cap). Why: the margin is
    unbounded in the age, so one stale neighbour (an outage) can inflate its row until the soft fallback
    sacrifices the FRESH neighbours' rows; a cap limits how much one old message may take from the others.
    Only the M5 pair row is capped; the M6 ghost row (own A_cap) is left alone.
    """

    needs_report = True

    def __init__(self, v_max: float, a_max: float, a_cap: float, m6: bool = False,
                 margin_cap: float | None = None):
        if margin_cap is not None and margin_cap < 0:
            raise ValueError("margin_cap must be >= 0 (or None for no cap)")
        self.v_max, self.a_max, self.a_cap, self.m6 = float(v_max), float(a_max), float(a_cap), bool(m6)
        self.margin_cap = None if margin_cap is None else float(margin_cap)
        self.name = "M5+M6" if m6 else "M5"

    def prepare(self, self_state, msgs, t, d_safe):
        base = M0().prepare(self_state, msgs, t, d_safe)
        m = len(msgs)
        rad = np.full(m, d_safe)
        ghost = np.zeros(m, dtype=bool)
        n_miss = n_never = 0
        for k, msg in enumerate(msgs):
            a_ij = msg.age(t)
            if self.m6 and a_ij > self.a_max:  # M6 replaces the M5 row
                ghost[k] = True
                rad[k] = d_safe + self.v_max * min(a_ij, self.a_cap)
                continue
            if msg.t_rep is None:
                a_eff = a_ij  # rule 3
                n_miss += 1
            else:
                a_rep = msg.a_ji_rep
                if a_rep is None:  # rule 4
                    a_rep = self.a_cap
                    n_never += 1
                a_eff = a_rep + a_ij if a_ij > self.a_max else a_rep  # rules 2 / 1
            extra = self.v_max * (a_ij + a_eff)
            if self.margin_cap is not None:
                extra = min(extra, self.margin_cap)
            rad[k] = d_safe + extra
        return Prepared(base.positions, rad, ghost if ghost.any() else None, n_miss, n_never)


class M6(Mitigation):
    """Stale-data alarm (per neighbour): A_ij <= A_max -> as M0; otherwise a one-sided ghost row.

    The neighbour is treated as a ghost disc of radius d_safe + v_max * A' (A' = min(A_ij, A_cap):
    where it may have walked to since it spoke) that may come straight at us at v_max and does not
    react; i takes the whole budget alone. Derivation: docs/e5-additions-draft.md s2 and
    ``SafetyFilter._constraints``. The row itself lives in the filter; this class only decides WHO
    gets one and what its radius is.
    """

    name = "M6"

    def __init__(self, v_max: float, a_max: float, a_cap: float):
        self.v_max, self.a_max, self.a_cap = float(v_max), float(a_max), float(a_cap)

    def prepare(self, self_state, msgs, t, d_safe):
        base = M0().prepare(self_state, msgs, t, d_safe)
        ages = np.array([msg.age(t) for msg in msgs], dtype=float)
        ghost = ages > self.a_max
        if not ghost.any():
            return base
        rad = np.where(ghost, d_safe + self.v_max * np.minimum(ages, self.a_cap), d_safe)
        return Prepared(base.positions, rad, ghost)


class M4(Mitigation):
    """M2 plus a small margin sized by the remaining prediction uncertainty. (Skeleton; extension.)"""

    name = "M4"

    def prepare(self, self_state, msgs, t, d_safe):
        raise NotImplementedError("M4 (extrapolation + margin) is an E5 extension, not implemented")


# --------------------------------------------------------------------------- the filter
@dataclass
class FilterStats:
    """Per-robot counters (one SafetyFilter instance = one robot).

    n_solves:      QPs attempted (hard QP once per compute call).
    n_infeasible:  hard QP had no solution -> fallback used.
    n_modified:    output differs from the nominal by > 1e-9 (the filter "did something").
    solve_times:   seconds per compute(): hard QP plus fallback solve if any.
    n_rows:        neighbour rows handed to the QP (all compute calls).
    n_ghost:       of those, M6 one-sided ghost rows (the M6 trigger rate is n_ghost / n_rows).
    n_rep_missing: M5 rule 3 (age report absent -> symmetric fallback).
    n_never_heard: M5 rule 4 (the neighbour never heard us; kept apart from n_infeasible).
    """

    n_solves: int = 0
    n_infeasible: int = 0
    n_modified: int = 0
    solve_times: list[float] = field(default_factory=list)
    n_rows: int = 0
    n_ghost: int = 0
    n_rep_missing: int = 0
    n_never_heard: int = 0


class SafetyFilter(Controller):
    """Wrap ``nominal`` so that its output respects the pairwise barrier constraints.

    Args:
        nominal:     any Controller; asked first, then projected onto the safe set.
        d_safe:      required separation [m] (centre to centre).
        v_max:       speed limit [m/s]; enforced inside the QP (see module docstring).
        gamma:       barrier gain. Larger = robots may approach d_safe faster. Needs
                     gamma * T_c <= 1 (T_c = control period = hold length) for the
                     between-control-instants guarantee.
        mitigation:  M0() by default; see the "Mitigation hook" section.
        fallback:    "slack" (default) or "stop"; see "When the QP is infeasible".
        slack_penalty: rho of the slack QP. Large so that slack is a last resort: it
                     only beats moving off u_nom when the hard constraints truly cannot
                     hold. Too large would make the slack QP badly scaled.
        solver:      qpsolvers solver name. quadprog (exact dense active-set) is the
                     default: with 2 variables it is both fast and accurate to machine
                     precision, which matters because a safety proof is only as good as
                     the constraint satisfaction. Falls back to osqp (ADMM, ~1e-6
                     accuracy) if quadprog is not installed.
        alpha:       class-K function of the barrier condition  dh/dt >= -alpha(h).
                     "linear" (default, unchanged behaviour): alpha(h) = gamma*h.
                     "cubic": alpha(h) = gamma*h^3, as in the Robotarium
                     (barrier_gain * h^3, h in m^2). Each robot takes half of the joint
                     budget, so its row is b = (gamma/2) h^3 (same equal-responsibility
                     split as the linear row; the sum of the two halves is the Robotarium's
                     joint condition). Near the boundary h^3 << h, so the cubic form lets
                     robots approach more slowly and its units differ from the linear one
                     (gamma is not comparable between the two forms).
        obstacles:   optional (K, 3) static circles (cx, cy, radius), mission configuration
                     like the goal. Default None = no obstacle rows: the QP is exactly the
                     old one. See ``_constraints`` for why an obstacle row takes the FULL
                     budget gamma*h instead of half.
        obstacle_clearance: required gap between the robot centre and an obstacle's
                     SURFACE (default d_safe / 2 = the robot's own radius, since d_safe is
                     centre-to-centre of two robots).
    """

    def __init__(
        self,
        nominal: Controller,
        d_safe: float,
        v_max: float,
        gamma: float = 1.0,
        mitigation: Mitigation | None = None,
        fallback: str = "slack",
        slack_penalty: float = 1e4,
        solver: str | None = None,
        alpha: str = "linear",
        obstacles: np.ndarray | None = None,
        obstacle_clearance: float | None = None,
    ):
        if fallback not in ("slack", "stop"):
            raise ValueError("fallback must be 'slack' or 'stop'")
        if alpha not in ("linear", "cubic"):
            raise ValueError("alpha must be 'linear' or 'cubic'")
        self.alpha = alpha
        self.nominal = nominal
        self.d_safe = float(d_safe)
        self.v_max = float(v_max)
        self.gamma = float(gamma)
        self.mitigation = mitigation or M0()
        self.fallback = fallback
        self.rho = float(slack_penalty)
        if solver is None:
            from qpsolvers import available_solvers

            solver = "quadprog" if "quadprog" in available_solvers else "osqp"
        self.solver = solver
        self.stats = FilterStats()
        self._report: tuple[float, dict[int, float]] | None = None
        self.obstacles = None if obstacles is None else np.asarray(obstacles, float).reshape(-1, 3)
        self.obstacle_clearance = self.d_safe / 2.0 if obstacle_clearance is None else float(obstacle_clearance)

    def reset(self) -> None:
        self.nominal.reset()
        self.stats = FilterStats()
        self._report = None

    # ------------------------------------------------------------ age report (M5)
    @property
    def reports_ages(self) -> bool:
        return self.mitigation.needs_report

    def report(self):
        """(t_rep, {neighbour: age of its data used}) of the last compute call (M5 only)."""
        return self._report

    # ------------------------------------------------------------------ constraints
    def _constraints(self, p_i: np.ndarray, prep: Prepared) -> tuple[np.ndarray, np.ndarray]:
        """Rows G u <= b, one per neighbour: G_k = -2 (p_i - p_j), b_k = (gamma/2) h_k.

        M6 ghost rows (``prep.one_sided``) keep the same G and h (h = ||D||^2 - radius^2, the radius
        being the ghost's) but the right-hand side changes. The neighbour is not trusted to share the
        work and may come straight at us at v_max (u_j = v_max D/||D||, the worst case for
        d/dt h = 2 D^T (u_i - u_j)), so robot i alone must keep d/dt h >= -alpha(h):
            2 D^T u_i - 2 ||D|| v_max >= -alpha(h)   <=>   -2 D^T u_i <= alpha(h) - 2 ||D|| v_max,
        alpha(h) = gamma*h (gamma*h^3 for the cubic form): the full budget and the speed penalty.
        """
        diff = p_i[None, :] - prep.positions  # (m, 2), D = p_i - p_j
        h = np.einsum("ij,ij->i", diff, diff) - prep.d_safe**2
        if self.alpha == "cubic":
            G, b = -2.0 * diff, 0.5 * self.gamma * h**3
        else:
            G, b = -2.0 * diff, 0.5 * self.gamma * h
        if prep.one_sided is not None and prep.one_sided.any():
            g = prep.one_sided
            alpha_h = self.gamma * (h[g] ** 3 if self.alpha == "cubic" else h[g])
            b = b.copy()
            b[g] = alpha_h - 2.0 * np.linalg.norm(diff[g], axis=1) * self.v_max
        if self.obstacles is not None and len(self.obstacles):
            # A static obstacle cannot share the work: it never moves, so the "other half"
            # of the joint budget does not exist. The robot therefore takes the WHOLE
            # budget alone: d/dt h = 2 D^T u >= -alpha(h), i.e. -2 D^T u <= alpha(h)
            # (gamma*h, not gamma/2*h). Nothing is stale here either: the obstacle is
            # mission config, so the premise problem of robot-robot rows does not arise.
            d_o = p_i[None, :] - self.obstacles[:, :2]
            h_o = np.einsum("ij,ij->i", d_o, d_o) - (self.obstacles[:, 2] + self.obstacle_clearance) ** 2
            b_o = self.gamma * (h_o**3 if self.alpha == "cubic" else h_o)
            G, b = np.vstack([G, -2.0 * d_o]), np.concatenate([b, b_o])
        return G, b

    # ----------------------------------------------------------------------- solving
    def _hard(self, u_nom, G, b, box):
        P = 2.0 * np.eye(2)
        q = -2.0 * u_nom
        lb, ub = np.full(2, -box), np.full(2, box)
        if len(b) == 0:
            return np.clip(u_nom, lb, ub)  # nothing to avoid: only the speed box acts
        return solve_qp(P, q, G, b, lb=lb, ub=ub, solver=self.solver)  # None if infeasible

    def _slack(self, u_nom, G, b, box):
        """min ||u-u_nom||^2 + rho ||s||^2  s.t.  G u - s <= b,  s >= 0,  box on u."""
        m = len(b)
        P = np.diag(np.concatenate([[2.0, 2.0], np.full(m, 2.0 * self.rho)]))
        q = np.concatenate([-2.0 * u_nom, np.zeros(m)])
        A = np.hstack([G, -np.eye(m)])
        lb = np.concatenate([np.full(2, -box), np.zeros(m)])
        ub = np.concatenate([np.full(2, box), np.full(m, np.inf)])
        sol = solve_qp(P, q, A, b, lb=lb, ub=ub, solver=self.solver)
        return None if sol is None else sol[:2]

    def compute(self, self_id, self_state, neighbor_msgs, t):
        u_nom = np.asarray(self.nominal.compute(self_id, self_state, neighbor_msgs, t), dtype=float)
        p_i = np.asarray(self_state[:2], dtype=float)
        prep = self.mitigation.prepare(self_state, neighbor_msgs, t, self.d_safe)
        if self.mitigation.needs_report:  # what we tell the neighbours next time we publish
            self._report = (float(t), {m.id: m.age(t) for m in neighbor_msgs})
        if prep.one_sided is not None or prep.n_rep_missing or prep.n_never_heard:
            self.stats.n_ghost += 0 if prep.one_sided is None else int(prep.one_sided.sum())
            self.stats.n_rep_missing += prep.n_rep_missing
            self.stats.n_never_heard += prep.n_never_heard
        self.stats.n_rows += len(neighbor_msgs)
        G, b = self._constraints(p_i, prep)
        box = self.v_max / np.sqrt(2.0)

        t0 = time.perf_counter()
        u = self._hard(u_nom, G, b, box)
        if u is None:  # infeasible (or solver failure): documented fallback, always counted
            self.stats.n_infeasible += 1
            u = np.zeros(2) if self.fallback == "stop" else self._slack(u_nom, G, b, box)
            if u is None:  # slack QP is feasible by construction; this is a solver failure
                u = np.zeros(2)
        self.stats.solve_times.append(time.perf_counter() - t0)
        self.stats.n_solves += 1
        if np.linalg.norm(u - u_nom) > 1e-9:
            self.stats.n_modified += 1
        return np.asarray(u, dtype=float)
