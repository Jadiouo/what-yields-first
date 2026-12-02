"""Bounded Voronoi cells, quadrature over polygons, and sensing densities (Phase A4).

Shared by the coverage controller (which sees only its neighbours) and the locational
cost metric (which sees everybody), so both integrate with exactly the same numerics.

Why half-plane clipping instead of ``scipy.spatial.Voronoi`` + mirrored points:
  * The cell of robot i is, by definition, {q in Q : |q-p_i| <= |q-p_j| for all j}.
    Each condition is a half-plane (the bisector of p_i, p_j), so the cell is just the
    region Q intersected with N-1 half-planes. Clipping a convex polygon by half-planes
    is ~15 lines, exact up to round-off, works for ANY convex Q (not only a square),
    and has no unbounded-ridge or degenerate (cocircular points) special cases.
  * It is naturally *local*: robot i only needs the half-planes of the neighbours it
    has heard from. scipy computes one global diagram from all points, which a single
    robot cannot do, so it would hide the distributed assumption.
  * Cost is O(N * K) per cell (K = polygon vertices), fine for N <= 50.
"""

from __future__ import annotations

from typing import Callable, Iterable

import numpy as np

Polygon = np.ndarray  # (K, 2) vertices, counter-clockwise, convex
Density = Callable[[np.ndarray], np.ndarray]  # (M, 2) points -> (M,) phi >= 0


# ---------------------------------------------------------------------------- regions
def square_region(side: float = 10.0) -> Polygon:
    """Axis-aligned square [0, side]^2, counter-clockwise."""
    return np.array([[0, 0], [side, 0], [side, side], [0, side]], dtype=float)


def polygon_area(poly: Polygon) -> float:
    """Shoelace formula (positive for counter-clockwise vertices)."""
    if len(poly) < 3:
        return 0.0
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


# -------------------------------------------------------------------- cell computation
def clip_halfplane(poly: Polygon, a: np.ndarray, b: float) -> Polygon:
    """Keep the part of convex ``poly`` with a . q <= b (Sutherland-Hodgman, one edge).

    Walk the edges; keep inside vertices, and where an edge crosses the line add the
    crossing point. The result of clipping a convex polygon by a half-plane is convex,
    so we can repeat this for every bisector. Returns an empty (0, 2) array if nothing
    is left.
    """
    if len(poly) == 0:
        return poly
    s = poly @ a - b  # signed "violation": <= 0 means inside
    out = []
    for k in range(len(poly)):
        k2 = (k + 1) % len(poly)
        if s[k] <= 0:
            out.append(poly[k])
        if (s[k] < 0 < s[k2]) or (s[k2] < 0 < s[k]):
            tt = s[k] / (s[k] - s[k2])
            out.append(poly[k] + tt * (poly[k2] - poly[k]))
    return np.array(out) if out else np.zeros((0, 2))


def voronoi_cell(p: np.ndarray, others: Iterable[np.ndarray], region: Polygon) -> Polygon:
    """Voronoi cell of ``p`` among ``others``, clipped to the convex ``region``.

    |q-p|^2 <= |q-p_j|^2  <=>  (p_j - p) . q <= (|p_j|^2 - |p|^2) / 2.

    Sites coinciding with ``p`` are skipped: their bisector is undefined (0 <= 0), and
    two robots on the same spot have no meaningful separating line.
    """
    poly = region
    for pj in others:
        d = pj - p
        if float(d @ d) < 1e-24:
            continue
        poly = clip_halfplane(poly, d, 0.5 * (float(pj @ pj) - float(p @ p)))
        if len(poly) == 0:
            break
    return poly


def voronoi_cells(positions: np.ndarray, region: Polygon) -> list[Polygon]:
    """All N cells from global knowledge. Ground truth for metrics and plots only."""
    return [
        voronoi_cell(positions[i], np.delete(positions, i, axis=0), region)
        for i in range(len(positions))
    ]


# ------------------------------------------------------------------------- quadrature
def _reference_rule(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Barycentric points (M, 3) and weights (M,) summing to 1 for ONE triangle.

    The triangle is cut into n^2 congruent sub-triangles, each integrated with the
    7-point Radon rule (exact for polynomials of degree <= 5). Subdividing matters
    because the density varies inside a cell: for a smooth density the error scales
    like (h / length scale)^6 with h the triangle size, and n subdivisions divide h by n.
    For uniform density the integrands are polynomials of degree <= 3, so the rule is
    exact up to round-off and the uniform experiments carry no quadrature error.
    """
    s15 = np.sqrt(15.0)
    a1, a2 = (6 - s15) / 21, (6 + s15) / 21
    w0, w1, w2 = 9 / 40, (155 - s15) / 1200, (155 + s15) / 1200
    radon = np.array(
        [[1 / 3, 1 / 3, 1 / 3]]
        + [np.roll([1 - 2 * a, a, a], r) for a in (a1, a2) for r in range(3)]
    )
    rw = np.array([w0] + [w1] * 3 + [w2] * 3)
    subs = []  # sub-triangles as 3 (x, y) vertices in the reference triangle
    for i in range(n):
        for j in range(n - i):
            subs.append([(i, j), (i + 1, j), (i, j + 1)])  # "up" triangle
            if i + j < n - 1:
                subs.append([(i + 1, j), (i + 1, j + 1), (i, j + 1)])  # "down"
    pts, wts = [], []
    for sv in subs:
        v = np.array(sv, dtype=float) / n  # (3, 2) reference coords
        xy = radon @ v  # (7, 2)
        pts.append(np.stack([1 - xy.sum(1), xy[:, 0], xy[:, 1]], axis=1))
        wts.append(rw / len(subs))
    return np.concatenate(pts), np.concatenate(wts)


_RULES: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def cell_quadrature(poly: Polygon, n_sub: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Quadrature points (M, 2) and area-weights (M,) for a convex polygon.

    Fan-triangulate from vertex 0 (valid because the polygon is convex), then map the
    reference rule onto each triangle; weights are scaled by the triangle area, so
    ``w.sum()`` equals the polygon area.
    """
    if len(poly) < 3:
        return np.zeros((0, 2)), np.zeros(0)
    if n_sub not in _RULES:
        _RULES[n_sub] = _reference_rule(n_sub)
    bary, w = _RULES[n_sub]
    tri = np.stack([np.stack([poly[0], poly[k], poly[k + 1]]) for k in range(1, len(poly) - 1)])
    e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    area = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])  # (T,)
    pts = np.einsum("mk,tkd->tmd", bary, tri).reshape(-1, 2)
    return pts, (area[:, None] * w[None, :]).reshape(-1)


def cell_mass_centroid(poly: Polygon, density: Density, n_sub: int = 4) -> tuple[float, np.ndarray]:
    """(mass M_V = int phi, centroid C_V = int q phi / M_V) of a cell.

    Falls back to the plain geometric centroid if the density underflows to zero over
    the whole cell (a far-away cell with a pure-Gaussian density): the cell has no
    information, so aiming at its middle is the sensible, finite choice.
    """
    pts, w = cell_quadrature(poly, n_sub)
    if len(w) == 0:
        return 0.0, np.zeros(2)
    wp = w * density(pts)
    mass = float(wp.sum())
    if mass < 1e-300:
        return 0.0, (w[:, None] * pts).sum(0) / w.sum()
    return mass, (wp[:, None] * pts).sum(0) / mass


# --------------------------------------------------------------------------- densities
def uniform_density(value: float = 1.0) -> Density:
    """phi(q) = const. Every point of the region matters equally."""
    return lambda q: np.full(len(q), value)


def gaussian_mixture_density(
    centers: np.ndarray, sigmas, weights=None, floor: float = 0.02
) -> Density:
    """phi(q) = floor + sum_k w_k exp(-|q - c_k|^2 / (2 sigma_k^2)).

    ``floor`` keeps phi > 0 everywhere (the theory needs a positive density, and a
    robot whose cell has ~zero mass would have an ill-defined centroid).
    """
    c = np.atleast_2d(np.asarray(centers, float))
    sg = np.broadcast_to(np.asarray(sigmas, float), (len(c),))
    wt = np.ones(len(c)) if weights is None else np.asarray(weights, float)

    def phi(q: np.ndarray) -> np.ndarray:
        d2 = ((q[:, None, :] - c[None, :, :]) ** 2).sum(-1)  # (M, K)
        return floor + (wt * np.exp(-d2 / (2 * sg**2))).sum(1)

    return phi
