"""Lloyd coverage control with Voronoi cells clipped to the region (Phase A4).

Reference: Cortes, Martinez, Karatas, Bullo, "Coverage Control for Mobile Sensing
Networks", IEEE T-RA 2004.

Problem. Place N robots p_i in a convex region Q to minimise the locational cost
    H(P) = sum_i  int_{V_i} |q - p_i|^2 phi(q) dq,
    V_i = {q in Q : |q - p_i| <= |q - p_j| for all j}   (Voronoi cell),
where phi >= 0 says how much a point q matters (sensor "importance").

Why Lloyd's law works. For a FIXED partition, with M_i = int_{V_i} phi and C_i the
phi-weighted centroid of V_i,
    int_{V_i} |q - p_i|^2 phi = int_{V_i} |q - C_i|^2 phi + M_i |p_i - C_i|^2
(parallel-axis theorem), so moving p_i towards C_i lowers H. Moving a robot can only
let the Voronoi partition re-optimise (each q is assigned to its nearest robot, which
is the cost-minimising assignment), which lowers H again. The control law
    u_i = k (C_i - p_i)
is therefore a (discretised) gradient descent: dH/dp_i = 2 M_i (p_i - C_i). Fixed
points are centroidal Voronoi configurations (p_i = C_i for all i): local minima of H,
not necessarily the global one.

Discrete time. The simulator holds u for dt, so p+ = p + (k dt)(C - p). With a fixed
partition H is a quadratic in p_i with minimum at C_i, so the step lowers H whenever
0 < k dt < 2; we recommend k dt <= 1 (no overshoot past the centroid). Speed
saturation by the simulator only shortens steps, which is also safe. The centroid
stays inside the convex region, so robots starting inside never leave it.

DISTRIBUTED HONESTY -- the assumption behind "the cell is correct".
A robot builds its cell from its own position plus the positions in ``neighbor_msgs``
only. The true cell is reproduced exactly iff every robot that could shave the cell is
a neighbour. A robot j whose distance to p_i exceeds 2 * R_i (R_i = distance from p_i
to the farthest vertex of its true cell) cannot matter: its bisector lies farther than
R_i from p_i, i.e. outside the cell. Hence the guarantee:

    communication radius  >=  2 * (max over robots of the cell radius R_i)

and the safe, region-only version is  radius >= 2 * diameter(Q)  (everyone hears
everyone). With a smaller radius a robot misses a Voronoi neighbour, computes a cell
that is a SUPERSET of the true one, and aims at the wrong centroid; the cells then
overlap, the descent argument above no longer holds, and robots can end clustered
(see experiments/a4_coverage.py for the measured degradation). ``comm_radius`` below
is optional: if given, the controller reports via ``last_cell_certified`` whether its
current cell satisfies the 2 R_i test with that radius (a local, checkable condition).
It does not change the control action.

Only ``neighbor_msgs`` is used, so delayed / missing messages degrade the cell the
same way they would on a real network.
"""

from __future__ import annotations

import numpy as np

from mrdc.controllers.base import Controller
from mrdc.voronoi import (
    Density,
    Polygon,
    cell_mass_centroid,
    square_region,
    uniform_density,
    voronoi_cell,
)


class CoverageController(Controller):
    """Args:
    region:      convex polygon Q (K, 2), counter-clockwise. Default 10 x 10 square.
    density:     phi, callable (M, 2) -> (M,). Default uniform. Static mission config,
                 like formation offsets: every robot is given the same function.
    gain:        k in u = k (C_i - p_i). The discrete step fraction is k * dt.
    n_sub:       quadrature subdivisions per triangle (see voronoi.cell_quadrature).
    comm_radius: only for the ``last_cell_certified`` diagnostic, see module docstring.
    """

    def __init__(
        self,
        region: Polygon | None = None,
        density: Density | None = None,
        gain: float = 1.0,
        n_sub: int = 4,
        comm_radius: float | None = None,
    ):
        self.region = square_region() if region is None else np.asarray(region, float)
        self.density = density or uniform_density()
        self.gain = gain
        self.n_sub = n_sub
        self.comm_radius = comm_radius
        self.last_cell: Polygon = np.zeros((0, 2))
        self.last_centroid: np.ndarray = np.zeros(2)
        self.last_cell_certified: bool | None = None

    def compute(self, self_id, self_state, neighbor_msgs, t):
        p = np.asarray(self_state[:2], dtype=float)
        cell = voronoi_cell(p, [m.state[:2] for m in neighbor_msgs], self.region)
        self.last_cell = cell
        if len(cell) < 3:  # p far outside Q or degenerate: no cell, hold still
            self.last_centroid = p
            return np.zeros_like(self_state, dtype=float)
        _, c = cell_mass_centroid(cell, self.density, self.n_sub)
        self.last_centroid = c
        if self.comm_radius is not None:
            r_cell = float(np.linalg.norm(cell - p, axis=1).max())
            self.last_cell_certified = bool(self.comm_radius >= 2.0 * r_cell)
        u = np.zeros_like(self_state, dtype=float)
        u[:2] = self.gain * (c - p)
        return u

    def reset(self) -> None:
        self.last_cell = np.zeros((0, 2))
        self.last_cell_certified = None
