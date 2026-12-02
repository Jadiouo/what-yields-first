"""Communication graphs and the spectral quantities that govern consensus.

All graphs are returned as dense (N, N) boolean adjacency matrices, symmetric, with an
empty diagonal. Dense is fine: the largest experiment is N = 50.
"""

from __future__ import annotations

import numpy as np


def pairwise_distances(positions: np.ndarray) -> np.ndarray:
    """(N, N) Euclidean distance matrix."""
    diff = positions[:, None, :] - positions[None, :, :]
    return np.linalg.norm(diff, axis=-1)


def disk_graph(positions: np.ndarray, radius: float) -> np.ndarray:
    """Edge i~j iff ||p_i - p_j|| <= radius (range-limited radio).

    Naturally symmetric because distance is symmetric.
    """
    adj = pairwise_distances(positions) <= radius
    np.fill_diagonal(adj, False)
    return adj


def knn_graph(positions: np.ndarray, k: int, mode: str = "union") -> np.ndarray:
    """k-nearest-neighbour graph, made symmetric.

    The raw k-NN relation is *directed* and generally asymmetric: j can be among i's
    k closest robots while i is NOT among j's (e.g. one robot on the edge of a dense
    cluster). The Laplacian / Fiedler theory used for consensus assumes an undirected
    graph, and a bidirectional radio link is symmetric anyway, so we symmetrise:

      mode="union"  (default): edge if i->j OR j->i. Every robot keeps at least k
                    neighbours; the graph is more connected. Interpretation: "i
                    listens to j if either one picked the other".
      mode="mutual": edge only if i->j AND j->i. Stricter, can leave some robots with
                    fewer than k (even zero) neighbours, and disconnects more easily.

    Ties in distance are broken by robot index (stable argsort) for determinism.
    """
    n = len(positions)
    if not 0 <= k < n:
        raise ValueError(f"need 0 <= k < N, got k={k}, N={n}")
    dist = pairwise_distances(positions)
    np.fill_diagonal(dist, np.inf)  # a robot is not its own neighbour
    directed = np.zeros((n, n), dtype=bool)
    nearest = np.argsort(dist, axis=1, kind="stable")[:, :k]
    directed[np.arange(n)[:, None], nearest] = True
    if mode == "union":
        adj = directed | directed.T
    elif mode == "mutual":
        adj = directed & directed.T
    else:
        raise ValueError(f"unknown mode {mode!r}; use 'union' or 'mutual'")
    np.fill_diagonal(adj, False)
    return adj


def laplacian(adjacency: np.ndarray) -> np.ndarray:
    """Graph Laplacian L = D - A (unweighted)."""
    a = adjacency.astype(float)
    return np.diag(a.sum(axis=1)) - a


def fiedler_value(adjacency: np.ndarray) -> float:
    """Algebraic connectivity lambda_2: second-smallest eigenvalue of the Laplacian.

    Why we care: for continuous consensus x' = -L x, the disagreement decays like
    exp(-lambda_2 * t), so lambda_2 sets the convergence speed, and lambda_2 > 0 iff
    the graph is connected. L is symmetric PSD, so ``eigvalsh`` returns real, sorted
    eigenvalues; tiny negatives from round-off are clipped to zero.
    """
    n = len(adjacency)
    if n < 2:
        return 0.0
    eig = np.linalg.eigvalsh(laplacian(adjacency))
    return float(max(eig[1], 0.0))


def is_connected(adjacency: np.ndarray, tol: float = 1e-9) -> bool:
    """Connected iff lambda_2 > tol (robust for N=1: trivially connected)."""
    if len(adjacency) <= 1:
        return True
    return fiedler_value(adjacency) > tol


def fixed_graph(adjacency: np.ndarray):
    """A ``graph_fn`` that ignores positions and always returns the same adjacency.

    Why: a disk graph is rebuilt from positions every step, so when robots move the
    graph (and its lambda_2) changes mid-run. To compare a measured convergence rate
    against the lambda_2 of *one* graph, we freeze the graph built from the initial
    positions. The frozen graph models a fixed communication topology (e.g. a wired
    or pre-configured link set); the dynamic disk graph is the more realistic case.
    """
    frozen = np.array(adjacency, dtype=bool, copy=True)
    return lambda positions: frozen.copy()
