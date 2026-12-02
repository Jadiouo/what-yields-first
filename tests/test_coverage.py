import numpy as np
import pytest

from mrdc.controllers.coverage import CoverageController
from mrdc.graph import disk_graph
from mrdc.messages import NeighborMsg
from mrdc.metrics import locational_cost, locational_cost_series
from mrdc.sim import Simulation, random_positions
from mrdc.voronoi import (
    cell_mass_centroid,
    cell_quadrature,
    gaussian_mixture_density,
    polygon_area,
    square_region,
    uniform_density,
    voronoi_cells,
)

SIDE = 10.0
SQ = square_region(SIDE)
# A non-square convex region, to show clipping is not specific to squares.
HEX = np.array([[np.cos(a), np.sin(a)] for a in np.arange(6) * np.pi / 3]) * 5 + 5
FULL = 10 * SIDE  # radius so large everyone hears everyone (>= 2 * diameter of Q)
TWO_PEAKS = gaussian_mixture_density([[3, 3], [7.5, 6]], [1.2, 1.8], [1.0, 0.7])

# Monotonicity tolerance. Lloyd's descent is exact for exact integrals. With uniform phi
# the quadrature is exact (degree <= 3 integrand), so only float round-off remains:
# 1e-9 * H0 is generous. With the Gaussian mixture the quadrature error moves with the
# cells; measured max single-step increase is far below 1e-6 * H0, which we allow.
TOL_UNIFORM = 1e-9
TOL_GAUSS = 1e-6


def run_coverage(x0, density, steps=300, radius=FULL, gain=5.0, dt=0.1, region=SQ):
    sim = Simulation(
        x0,
        lambda i: CoverageController(region, density, gain=gain),  # k*dt = 0.5
        lambda p: disk_graph(p, radius),
        dt=dt,
    )
    return sim.run(steps)


@pytest.mark.parametrize("region", [SQ, HEX], ids=["square", "hexagon"])
def test_clipped_cells_tile_the_region(region):
    rng = np.random.default_rng(0)
    lo, hi = region.min(0), region.max(0)
    for n in (1, 2, 7, 20):
        # points inside the (convex) region: sample the bounding box, keep inside ones
        pts = []
        while len(pts) < n:
            q = rng.uniform(lo, hi)
            e = np.roll(region, -1, axis=0) - region
            if np.all(e[:, 0] * (q[1] - region[:, 1]) - e[:, 1] * (q[0] - region[:, 0]) >= 0):
                pts.append(q)
        cells = voronoi_cells(np.array(pts), region)
        total = sum(polygon_area(c) for c in cells)
        assert total == pytest.approx(polygon_area(region), rel=1e-10)


def test_cells_inside_region_and_contain_their_site():
    p = random_positions(15, SIDE, 1)
    for site, cell in zip(p, voronoi_cells(p, SQ)):
        assert cell.min() >= -1e-9 and cell.max() <= SIDE + 1e-9
        assert polygon_area(cell) > 0
        # the site is inside its own cell: it is on the left of every counter-clockwise edge
        e = np.roll(cell, -1, axis=0) - cell
        assert np.all(e[:, 0] * (site[1] - cell[:, 1]) - e[:, 1] * (site[0] - cell[:, 0]) >= -1e-9)
        # the quadrature weights integrate the constant 1 to the polygon area
        assert cell_quadrature(cell)[1].sum() == pytest.approx(polygon_area(cell), rel=1e-12)


def test_cells_match_brute_force_nearest_site():
    # Independent check of the geometry: a random point belongs to the cell of its
    # nearest site (found by brute force), and to no other cell.
    p = random_positions(12, SIDE, 2)
    cells = voronoi_cells(p, SQ)
    q = np.random.default_rng(3).uniform(0, SIDE, size=(400, 2))
    nearest = np.argmin(((q[:, None] - p[None]) ** 2).sum(-1), axis=1)
    for qi, k in zip(q, nearest):
        for i, c in enumerate(cells):
            e = np.roll(c, -1, axis=0) - c
            inside = np.all(e[:, 0] * (qi[1] - c[:, 1]) - e[:, 1] * (qi[0] - c[:, 0]) >= -1e-9)
            # (a point within round-off of a shared edge may count for both cells)
            if i == k:
                assert inside
            elif inside:
                assert np.linalg.norm(qi - p[i]) - np.linalg.norm(qi - p[k]) < 1e-9


def test_quadrature_matches_dense_grid_for_gaussian():
    cell = voronoi_cells(random_positions(6, SIDE, 4), SQ)[0]
    m, c = cell_mass_centroid(cell, TWO_PEAKS, n_sub=4)
    g = (np.arange(1500) + 0.5) / 1500 * SIDE
    qx, qy = np.meshgrid(g, g)
    q = np.stack([qx.ravel(), qy.ravel()], 1)
    e = np.roll(cell, -1, axis=0) - cell
    ins = np.all(e[None, :, 0] * (q[:, None, 1] - cell[None, :, 1])
                 - e[None, :, 1] * (q[:, None, 0] - cell[None, :, 0]) >= 0, axis=1)
    w = TWO_PEAKS(q[ins])
    assert m == pytest.approx(w.sum() * (SIDE / 1500) ** 2, rel=2e-3)
    np.testing.assert_allclose(c, (w[:, None] * q[ins]).sum(0) / w.sum(), atol=5e-3)


def test_single_robot_uniform_converges_to_region_centre():
    traj = run_coverage(np.array([[1.0, 8.0]]), uniform_density(), steps=200)
    np.testing.assert_allclose(traj.states[-1, 0], [SIDE / 2, SIDE / 2], atol=1e-6)


@pytest.mark.parametrize("name,density,tol", [
    ("uniform", uniform_density(), TOL_UNIFORM),
    ("gauss", TWO_PEAKS, TOL_GAUSS),
])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_cost_non_increasing(name, density, tol, seed):
    traj = run_coverage(random_positions(10, SIDE, seed), density)
    h = locational_cost_series(traj.states, SQ, density)
    inc = np.diff(h)
    assert inc.max() <= tol * h[0], f"max step increase {inc.max():.3e} vs H0 {h[0]:.3e}"
    assert h[-1] < 0.6 * h[0]  # and it actually went somewhere


def test_robots_and_cells_stay_in_bounds_during_run():
    traj = run_coverage(random_positions(10, SIDE, 5), TWO_PEAKS, steps=100)
    assert traj.states.min() >= -1e-9 and traj.states.max() <= SIDE + 1e-9
    for k in (0, 50, 100):
        for c in voronoi_cells(traj.states[k], SQ):
            assert c.min() >= -1e-9 and c.max() <= SIDE + 1e-9


def test_converges_to_centroidal_voronoi_configuration():
    density = TWO_PEAKS
    traj = run_coverage(random_positions(8, SIDE, 6), density, steps=600)
    p = traj.states[-1]
    for i, c in enumerate(voronoi_cells(p, SQ)):
        _, cen = cell_mass_centroid(c, density)
        assert np.linalg.norm(cen - p[i]) < 1e-3


def test_small_radius_gives_wrong_superset_cells():
    # Honesty check: with a tiny radius the controller only knows few neighbours, so its
    # cell is larger than the true one (cells overlap) -- the documented degradation.
    p = random_positions(10, SIDE, 7)
    adj = disk_graph(p, 2.0)
    ctrl = CoverageController(SQ, comm_radius=2.0)
    areas, certified = [], []
    for i in range(10):
        msgs = [NeighborMsg(int(j), p[j], np.zeros(2), 0.0) for j in np.flatnonzero(adj[i])]
        ctrl.compute(i, p[i], msgs, 0.0)
        areas.append(polygon_area(ctrl.last_cell))
        certified.append(ctrl.last_cell_certified)
    assert sum(areas) > polygon_area(SQ) + 1.0
    assert not all(certified)


def test_full_radius_certifies_cells():
    p = random_positions(10, SIDE, 8)
    ctrl = CoverageController(SQ, comm_radius=FULL)
    msgs = [NeighborMsg(j, p[j], np.zeros(2), 0.0) for j in range(1, 10)]
    ctrl.compute(0, p[0], msgs, 0.0)
    assert ctrl.last_cell_certified is True
