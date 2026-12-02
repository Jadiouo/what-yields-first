"""Scenario definitions shared by the simulator (L0/L1) and the ROS 2 layer (L2).

Why this module exists: the ROS 2 robot nodes may not import from ``experiments/`` and the
L0-vs-L2 overlay needs the SAME initial conditions and the SAME controller on both sides.
The definitions below are copies of the ones in ``experiments/a5_cbf.py`` (swap_circle,
separated_start, GoTo) with the constants of ``a5_cbf.d_scenario``; a test
(``tests/test_scenarios.py``) checks they stay identical, so the old experiments are untouched.

Pure numpy, no ROS.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from mrdc.controllers.base import Controller
from mrdc.controllers.cbf import M0, SafetyFilter
from mrdc.controllers.consensus import ConsensusController

D_SAFE, V_MAX, COMM_RADIUS = 0.5, 1.0, 4.0
RV_GAIN = 0.5  # consensus gain (same as a5_cbf.RV_GAIN)


def separated_start(n: int, size: float, seed: int, min_sep: float) -> np.ndarray:
    """N random points in [0, size]^2, pairwise >= min_sep apart (rejection sampling)."""
    rng = np.random.default_rng(seed)
    pts: list[np.ndarray] = []
    while len(pts) < n:
        c = rng.uniform(0.0, size, 2)
        if all(np.linalg.norm(c - q) >= min_sep for q in pts):
            pts.append(c)
    return np.array(pts)


def swap_circle(n: int, radius: float = 3.0, jitter: float = 0.0, seed: int = 0):
    """Start on a circle (optionally jittered by +-jitter m, seeded), goal = antipodal slot."""
    a = 2 * np.pi * np.arange(n) / n
    x0 = radius * np.stack([np.cos(a), np.sin(a)], 1)
    x0 = x0 + np.random.default_rng(seed).uniform(-jitter, jitter, x0.shape)
    b = a + np.pi
    return x0, radius * np.stack([np.cos(b), np.sin(b)], 1)


class SwirlGoTo(Controller):
    """u = k R(swirl) (goal_i - x_i). The swirl breaks the symmetric-swap CBF deadlock
    (see experiments/a5_cbf.py). Goals are static mission configuration."""

    def __init__(self, goals, k: float = 1.5, swirl: float = 0.0):
        self.goals, self.k = np.asarray(goals, float), k
        c, s = np.cos(swirl), np.sin(swirl)
        self.rot = np.array([[c, -s], [s, c]])

    def compute(self, self_id, self_state, neighbor_msgs, t):
        return self.k * self.rot @ (self.goals[self_id] - np.asarray(self_state, float)[:2])


@dataclass
class Scenario:
    name: str
    x0: np.ndarray  # (N, 2) initial positions
    nominal: Callable[[int], Controller]  # factory i -> nominal controller
    d_safe: float = D_SAFE
    v_max: float = V_MAX
    comm_radius: float = COMM_RADIUS
    duration: float = 20.0  # simulated seconds that cover the encounter (E1 uses this, a5e used 20 s)
    v_rel: float = 2 * V_MAX  # DESIGN approach speed, from geometry and v_max only (docs/e1-frozen.md)

    def controller(self, i: int, gamma: float, mitigation=None) -> SafetyFilter:
        """The controller one robot runs: nominal + CBF safety filter (M0 unless ``mitigation`` is given;
        one Mitigation object per robot, since M5 reports are per robot)."""
        return SafetyFilter(self.nominal(i), self.d_safe, self.v_max, gamma=gamma,
                            mitigation=M0() if mitigation is None else mitigation)


# Design approach speed as a multiple of v_max. Derived BEFORE any run from the geometry:
# two robots meeting with speeds v_max each and an angle theta between their headings close at
# 2 v_max sin(theta/2) (head-on theta=180 -> 2; perpendicular 90 -> sqrt 2; 120 -> sqrt 3;
# a mover against a static robot -> 1). Rendezvous is the head-on bound (nominal saturates).
V_REL_FACTOR = {
    "swap": 2.0,
    "rendezvous": 2.0,
    "crossing": float(np.sqrt(2.0)),
    "single_through": 1.0,
    "corridors": float(np.sqrt(3.0)),
}
SCENARIOS = tuple(V_REL_FACTOR)


def _lane(n: int, spacing: float, jitter: float, rng) -> np.ndarray:
    """Offsets 0, spacing, 2*spacing, ... behind the lead robot, plus lateral jitter (n,2)."""
    return np.stack([np.arange(n) * spacing, rng.uniform(-jitter, jitter, n)], 1)


def _streams(n: int, headings_deg, counts, R: float, spacing: float, jitter: float, seed: int):
    """Robots in straight lanes through the origin; lane k heads along ``headings_deg[k]``.
    Robot j of a lane starts at -(R + j*spacing) along its heading (so the leads meet at the
    origin at the same moment) and its goal is the antipodal point. Returns x0, goals."""
    rng = np.random.default_rng(seed)
    x0, goals = [], []
    for h, c in zip(headings_deg, counts):
        e = np.array([np.cos(np.radians(h)), np.sin(np.radians(h))])
        e_perp = np.array([-e[1], e[0]])
        off = _lane(c, spacing, jitter, rng)
        for a, b in off:
            start = -(R + a) * e + b * e_perp
            x0.append(start)
            goals.append(-start + 2 * b * e_perp)  # same lateral offset on the far side
    assert len(x0) == n
    return np.array(x0), np.array(goals)


# E9 "lattice" scenario (see make_scenario). Not in SCENARIOS / V_REL_FACTOR on purpose: those two feed older
# experiments and tests that loop over them, and this scenario is new.
LATTICE_KAPPA = 0.8  # default goal spacing in units of d_safe (< 1: tighter than the safety distance)


def hex_lattice_goals(n: int, spacing: float, center) -> np.ndarray:
    """The n sites of a triangular lattice (nearest-neighbour distance ``spacing``) closest to one lattice site,
    translated so that their centroid is ``center``. Ties in distance are broken by polar angle, so the result is
    deterministic. Pure geometry: no seed."""
    r = int(np.ceil(np.sqrt(n))) + 2
    pts = np.array([(a + b / 2.0, b * np.sqrt(3.0) / 2.0) for a in range(-r, r + 1) for b in range(-r, r + 1)])
    d2 = np.round((pts**2).sum(axis=1), 9)
    order = np.lexsort((np.arctan2(pts[:, 1], pts[:, 0]), d2))  # primary key d2, then angle
    sel = pts[order[:n]]
    return (sel - sel.mean(axis=0)) * spacing + np.asarray(center, float)


def greedy_assign(x0: np.ndarray, goals: np.ndarray) -> np.ndarray:
    """goals reordered so that robot i gets goals[i]: repeatedly give the globally closest unassigned (robot, goal)
    pair to each other. Fewer path crossings than index order; deterministic (ties: lowest flat index)."""
    d = np.linalg.norm(x0[:, None, :] - goals[None, :, :], axis=2)
    out = np.empty(len(x0), dtype=int)
    for _ in range(len(x0)):
        i, j = np.unravel_index(np.argmin(d), d.shape)
        out[i] = j
        d[i, :] = np.inf
        d[:, j] = np.inf
    return goals[out]


def make_scenario(name: str, n: int, seed: int = 0, d_safe: float | None = None,
                  v_max: float | None = None, lattice_kappa: float | None = None) -> Scenario:
    """Shared scenarios. Lengths scale with ``d_safe`` (R = 12 d_safe/2, comm radius 8 d_safe),
    durations with 1/v_max. With the defaults (0.5, 1.0) ``swap`` and ``rendezvous`` are
    bit-identical to ``experiments/a5_cbf.py``.

    ``swap``: circle swap, radius 6 d_safe (=3 m), jitter 0.6 d_safe, swirl 0.6 (a5_cbf.d_scenario).
    ``rendezvous``: consensus from a separated random start (a5_cbf.rendezvous); the gain is
        scaled by 0.5/d_safe so the dimensionless dynamics do not change with d_safe.
    ``crossing``: two perpendicular lanes (n//2 along x, the rest along y) meeting at the origin.
    ``single_through``: n-1 static robots in a grid (spacing 2 d_safe) at the origin; robot 0
        walks through the middle of them.
    ``corridors``: two lanes merging at 120 deg between headings, 2:1 robots (asymmetric).
    ``lattice`` (E9): the rendezvous start, but each robot has its own goal on a triangular lattice with spacing
        LATTICE_KAPPA * d_safe (tighter than d_safe), assigned greedily by distance; nominal = SwirlGoTo (swirl 0.6).
        ``lattice_kappa`` overrides LATTICE_KAPPA (E9 step 0 picks it from 0.8 / 0.9 / 1.0); ignored by other scenarios.
    """
    ds = D_SAFE if d_safe is None else float(d_safe)
    vm = V_MAX if v_max is None else float(v_max)
    scaled = (ds != D_SAFE)
    R = 3.0 if not scaled else 6.0 * ds
    comm = COMM_RADIUS if not scaled else 8.0 * ds
    # Time to travel from the start to the origin, then through: 2R/v_max, plus a margin.
    dur_move = 2.0 * R / vm + 2.0
    kw = dict(d_safe=ds, v_max=vm, comm_radius=comm, v_rel=V_REL_FACTOR.get(name, 2.0) * vm)
    if name == "swap":
        x0, goals = swap_circle(n, radius=R, jitter=0.3 if not scaled else 0.6 * ds, seed=seed)
        return Scenario(name, x0, lambda i: SwirlGoTo(goals, swirl=0.6), duration=dur_move, **kw)
    if name == "rendezvous":
        size = 1.5 * np.sqrt(n) + 1.0
        gain = RV_GAIN
        if scaled:
            size *= ds / D_SAFE
            gain = RV_GAIN * D_SAFE / ds
        x0 = separated_start(n, size, seed, 1.5 * ds)
        # consensus slows down near the centre; 2 x the straight-line time is a generous cover
        dur = max(20.0 if vm >= 1.0 else 0.0, 2.0 * size / vm)
        return Scenario(name, x0, lambda i: ConsensusController(gain), duration=dur, **kw)
    if name == "crossing":
        na = n // 2
        x0, goals = _streams(n, (0.0, 90.0), (na, n - na), R, 3.0 * ds, 0.2 * ds, seed)
        return Scenario(name, x0, lambda i: SwirlGoTo(goals, swirl=0.0), duration=dur_move, **kw)
    if name == "single_through":
        m = n - 1
        side = int(np.ceil(np.sqrt(m)))
        g = np.array([(a, b) for a in range(side) for b in range(side)][:m], float)
        g = (g - g.mean(0)) * 2.0 * ds
        rng = np.random.default_rng(seed)
        mover = np.array([-R, rng.uniform(-0.3 * ds, 0.3 * ds)])
        x0 = np.vstack([mover, g])
        goals = x0.copy()
        goals[0] = [R, mover[1]]  # static robots: goal = own start (nominal u = 0)
        return Scenario(name, x0,
                        lambda i: SwirlGoTo(goals, swirl=0.6 if i == 0 else 0.0), duration=dur_move, **kw)
    if name == "corridors":
        nb = max(1, n // 3)
        x0, goals = _streams(n, (0.0, 120.0), (n - nb, nb), R, 3.0 * ds, 0.2 * ds, seed)
        return Scenario(name, x0, lambda i: SwirlGoTo(goals, swirl=0.0), duration=dur_move, **kw)
    if name == "lattice":
        # E9 (docs/e9-plan.md). Same random start as ``rendezvous`` (same seed -> same x0), but every robot has its OWN
        # goal, on a triangular (hexagonal-packing) lattice whose spacing is LATTICE_KAPPA * d_safe < d_safe. The goals
        # are packed tighter than the safety distance, so the nominal controller keeps asking for a configuration the
        # filter forbids: a group is pressed together at d_safe for the rest of the run, like the rendezvous pile, but
        # nobody heads for one point and the nominal controller needs no neighbour message (goals are mission config).
        size = 1.5 * np.sqrt(n) + 1.0
        if scaled:
            size *= ds / D_SAFE
        x0 = separated_start(n, size, seed, 1.5 * ds)
        goals = greedy_assign(x0, hex_lattice_goals(n, (LATTICE_KAPPA if lattice_kappa is None else float(lattice_kappa)) * ds, np.full(2, size / 2.0)))
        dur = max(20.0 if vm >= 1.0 else 0.0, 2.0 * size / vm)  # same cover as rendezvous
        return Scenario(name, x0, lambda i: SwirlGoTo(goals, swirl=0.6), duration=dur, **kw)
    raise ValueError(f"unknown scenario {name!r} ({' | '.join(SCENARIOS)})")
