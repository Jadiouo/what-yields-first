"""Metrics for consensus and formation: disagreement, shape error, decay-rate fit.

(Coverage cost H is at the bottom; min pairwise distance arrives with Phase A5.)

All errors are computed from the *true* positions in a Trajectory (ground truth seen
by the experimenter), never from what the robots believe.
"""

from __future__ import annotations

import numpy as np


def disagreement(positions: np.ndarray) -> np.ndarray:
    """||x(t) - mean(x(t))||_F over time. positions: (T+1, N, d) -> (T+1,).

    This is the norm of the component of x orthogonal to the consensus subspace
    span{1}. For x[k+1] = (I - eps L) x[k] on an undirected graph the mean is
    invariant and this norm decays like rho^k with rho = max_{i>=2} |1 - eps*lambda_i|.
    Using the current mean (not the initial one) is the same thing for a lossless
    undirected graph and stays meaningful if the mean drifts (delay, loss).
    """
    centred = positions - positions.mean(axis=1, keepdims=True)
    return np.linalg.norm(centred.reshape(len(positions), -1), axis=1)


def shape_error(positions: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Translation-free formation error over time. positions (T+1,N,d), offsets (N,d).

    e(t) = sqrt( (1/N) * sum_i || (x_i - xbar) - (p_i - pbar) ||^2 )

    i.e. the RMS distance (in metres) from each robot to its slot after the best pure
    translation is removed (subtracting the centroids is exactly that best translation
    in the least-squares sense). Displacement-based formation fixes the shape AND the
    orientation but leaves the absolute position free, so translation must not count
    as error; rotation is *not* removed, because the controller does enforce it.
    """
    n = positions.shape[1]
    dx = (positions - positions.mean(axis=1, keepdims=True)) - (offsets - offsets.mean(axis=0))
    return np.linalg.norm(dx.reshape(len(positions), -1), axis=1) / np.sqrt(n)


def fit_decay_rate(
    err: np.ndarray, hi: float = 1e-2, lo: float = 1e-8
) -> tuple[float, tuple[int, int]]:
    """Measured per-step decay rate r of an error curve: err[k] ~ C * exp(-r k).

    Fit window (the part that needs a justification, since the result is compared
    across graphs and later across delays):
      * start at the first step where err/err[0] <= ``hi`` (default 1e-2). Before
        that, faster eigenmodes still contribute and the curve is not a single
        exponential; waiting for 2 decades makes the slowest mode (lambda_2)
        dominate.
      * stop at the last step before err/err[0] < ``lo`` (default 1e-8), well above
        the floating-point floor (~1e-15), so round-off never enters the fit.
    Inside the window we least-squares fit log(err) = a - r*k. Returns (r, (k0, k1)).
    Returns (nan, (0, 0)) if the curve never gets into the window.
    """
    rel = np.asarray(err, float) / max(float(err[0]), 1e-300)
    below = np.flatnonzero(rel <= hi)
    if len(below) == 0:
        return float("nan"), (0, 0)
    k0 = int(below[0])
    under = np.flatnonzero(rel[k0:] < lo)
    k1 = k0 + int(under[0]) if len(under) else len(rel)
    if k1 - k0 < 5:
        return float("nan"), (k0, k1)
    k = np.arange(k0, k1)
    slope = np.polyfit(k, np.log(rel[k0:k1]), 1)[0]
    return float(-slope), (k0, k1)


def predicted_decay_rate(lambda2, eps: float):
    """Per-step decay rate predicted by the Fiedler value: -ln(1 - eps*lambda_2).

    One step multiplies the slowest disagreement mode by (1 - eps*lambda_2), so after
    k steps it is (1 - eps*lambda_2)^k = exp(-r k) with r = -ln(1 - eps*lambda_2)
    (~ eps*lambda_2 for small eps). Valid when the slowest mode is lambda_2 (small
    eps); if eps is so large that |1 - eps*lambda_max| > 1 - eps*lambda_2 the fast
    end of the spectrum dominates (or diverges), and this prediction no longer applies.
    """
    return -np.log(1.0 - eps * np.asarray(lambda2, dtype=float))[()]


# ------------------------------------------------------------------ coverage (Phase A4)
def locational_cost(positions: np.ndarray, region, density, n_sub: int = 4) -> float:
    """H(P) = sum_i int_{V_i} |q - p_i|^2 phi(q) dq for one configuration (N, 2).

    Ground truth for the experimenter: cells come from the GLOBAL Voronoi diagram of the
    true positions, not from what any robot heard. It uses the same polygon quadrature
    as the controller, so the cost Lloyd's law descends is the cost reported here
    (a different integrator would add its own, unrelated, noise to the monotonicity
    check). Exact for uniform phi; for smooth phi the error is set by ``n_sub``.
    """
    from mrdc.voronoi import cell_quadrature, voronoi_cells

    total = 0.0
    for p, cell in zip(positions, voronoi_cells(positions, region)):
        pts, w = cell_quadrature(cell, n_sub)
        if len(w):
            total += float(np.sum(w * density(pts) * ((pts - p) ** 2).sum(1)))
    return total


def locational_cost_series(positions: np.ndarray, region, density, n_sub: int = 4) -> np.ndarray:
    """H over time. positions: (T+1, N, 2) -> (T+1,)."""
    return np.array([locational_cost(p, region, density, n_sub) for p in positions])


# ------------------------------------------------------------------ safety (Phase A5)
def segment_min_distances(positions: np.ndarray) -> np.ndarray:
    """Minimum distance of every robot pair over every inter-sample segment.

    positions: (T+1, N, 2)  ->  (T, N*(N-1)/2) in np.triu_indices(N, 1) pair order.

    Why not just min over the samples: robots move continuously. Two robots that swap
    sides between two samples can be far apart at BOTH samples and still pass through
    each other. Within one step the motion is a straight line at constant velocity
    (zero-order hold, single integrator), so the relative position is r(s) = r0 + s*(r1-r0),
    s in [0,1], and the closest approach is the point-to-segment distance from the origin:
    s* = clip(-r0.d / ||d||^2, 0, 1), min distance = ||r0 + s* d||. Exact for straight
    segments; for a true unicycle it is a (good) approximation.
    """
    n = positions.shape[1]
    ii, jj = np.triu_indices(n, 1)
    rel = positions[:, ii, :] - positions[:, jj, :]  # (T+1, P, 2)
    r0, d = rel[:-1], rel[1:] - rel[:-1]
    dd = np.einsum("tpk,tpk->tp", d, d)
    s = np.clip(-np.einsum("tpk,tpk->tp", r0, d) / np.maximum(dd, 1e-300), 0.0, 1.0)
    return np.linalg.norm(r0 + s[..., None] * d, axis=-1)


SUBSTANTIVE_PENETRATION = 0.01  # m = 2% of d_safe = 0.5 m: the project plan ("substantive violation")


def _pairs_over_segments(positions: np.ndarray, d_safe: float, tol: float, chunk: int = 256) -> dict:
    """Streaming core of ``safety_report``: never holds more than ``chunk`` samples of pairs.

    At dt_sim = 1 ms, N = 50 and 30 s there are 30 000 x 1 225 pair-segments; allocating them
    all would need gigabytes. A pair can only come within ``thr`` of each other during a
    chunk if its distance at the chunk start minus how far both robots wander during the
    chunk is below ``thr`` (triangle inequality; a segment between two samples stays within
    the ball spanned by its end points). Pairs failing that test are skipped without
    changing any result: the exact straight-segment minimum is computed for all others.
    """
    t1, n, _ = positions.shape
    ii, jj = np.triu_indices(n, 1)
    npair = len(ii)
    best = np.inf
    n_viol = n_subst = 0
    viol_pair = np.zeros(npair, bool)
    pen_pair = np.zeros(npair)  # per pair: deepest penetration over the whole run
    for a in range(0, t1 - 1, chunk):
        b = min(a + chunk, t1 - 1)  # segments a..b-1 use samples a..b
        pos = positions[a : b + 1]
        p0 = pos[0]
        wander = np.linalg.norm(pos - p0, axis=2).max(axis=0)  # (N,)
        dist0 = np.linalg.norm(p0[ii] - p0[jj], axis=1)
        cand = np.flatnonzero(dist0 - wander[ii] - wander[jj] < max(best, d_safe) + 1e-12)
        if len(cand) == 0:
            continue
        rel = pos[:, ii[cand], :] - pos[:, jj[cand], :]  # (c+1, k, 2)
        r0, d = rel[:-1], rel[1:] - rel[:-1]
        dd = np.einsum("tpk,tpk->tp", d, d)
        s = np.clip(-np.einsum("tpk,tpk->tp", r0, d) / np.maximum(dd, 1e-300), 0.0, 1.0)
        seg = np.linalg.norm(r0 + s[..., None] * d, axis=-1)  # (c, k)
        best = min(best, float(seg.min()))
        pen = np.maximum(0.0, d_safe - seg)
        bad = seg < d_safe - tol
        n_viol += int(bad.sum())
        n_subst += int((pen > SUBSTANTIVE_PENETRATION).sum())
        viol_pair[cand] |= bad.any(axis=0)
        pen_pair[cand] = np.maximum(pen_pair[cand], pen.max(axis=0))
    return dict(best=best, n_viol=n_viol, n_subst=n_subst, viol_pair=viol_pair, pen_pair=pen_pair)


def safety_report(positions: np.ndarray, d_safe: float, tol: float = 1e-9,
                  substantive: float = SUBSTANTIVE_PENETRATION) -> dict:
    """Ground-truth safety summary of one run (true positions, segment-based).

    ``positions`` is the dt_sim trajectory (T+1, N, 2): the violation test runs on the
    fine physical samples, and between samples on the straight segment (see
    ``segment_min_distances``), never on control-period snapshots.

    Penetration of a pair on a segment = max(0, d_safe - segment minimum distance) [m]: how
    far inside the safety distance the pair got. This, not a yes/no, is the primary safety
    metric (the project plan): the strict flag below saturates at once under any staleness, whereas
    penetration separates a 0.1 mm graze from a 20 cm collision.

    Returns a dict:
      min_distance:       smallest pairwise distance over all segments (inf if N < 2)
      penetration_max:    deepest penetration over the run [m] (0.0 = never inside d_safe)
      penetration_pairs:  array, one entry per pair that EVER penetrated by more than
                          ``tol``: that pair's deepest penetration. Its length is the
                          number of penetrating pairs; quantiles of it are the
                          "distribution" (one value per pair, so a pair that lingers
                          inside d_safe for a long time is not counted a thousand times)
      substantive_violation:  penetration_max > ``substantive`` (default 1 cm, 2% of
                          d_safe) -- the run-level boolean the study aggregates
      n_substantive_pairs:    pairs whose deepest penetration exceeds ``substantive``
      n_violations:       number of (dt_sim segment, pair) with minimum < d_safe - tol
      n_violating_pairs:  number of distinct pairs that ever violated (strictly)
      violated:           n_violations > 0 (strict; saturates; kept for reference)

    ``tol`` only absorbs floating-point noise: a CBF run keeps h >= 0, so robots can
    sit exactly at d_safe and round-off could read 1e-16 below it. 1e-9 m is far below
    anything physical.
    """
    if positions.shape[1] < 2 or positions.shape[0] < 2:
        return dict(min_distance=float("inf"), penetration_max=0.0,
                    penetration_pairs=np.zeros(0), substantive_violation=False,
                    n_substantive_pairs=0, n_violations=0, n_violating_pairs=0, violated=False)
    r = _pairs_over_segments(positions, d_safe, tol)
    pp = r["pen_pair"]
    pmax = float(pp.max())
    pmax = pmax if pmax > tol else 0.0  # round-off is not penetration
    return dict(
        min_distance=float(r["best"]),
        penetration_max=pmax,
        penetration_pairs=np.sort(pp[pp > tol]),
        substantive_violation=bool(pmax > substantive),
        n_substantive_pairs=int((pp > substantive).sum()),
        n_violations=int(r["n_viol"]),
        n_violating_pairs=int(r["viol_pair"].sum()),
        violated=bool(r["n_viol"] > 0),
    )


# ------------------------------------------------------------------------ statistics
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """Wilson score interval for a proportion k/n: (point estimate, lower, upper).

    Used for every "fraction of runs with ..." number (the project plan statistics plan): unlike
    the normal approximation it stays inside [0, 1] and is sensible at k = 0 or k = n,
    which is where the safety results live.
    """
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)
