import numpy as np

from mrdc.graph import disk_graph, fiedler_value, is_connected, knn_graph, laplacian


def path_graph(n):
    a = np.zeros((n, n), dtype=bool)
    for i in range(n - 1):
        a[i, i + 1] = a[i + 1, i] = True
    return a


def test_fiedler_known_graphs():
    # Path P3: Laplacian eigenvalues {0, 1, 3}; complete K4: {0, 4, 4, 4}.
    assert np.isclose(fiedler_value(path_graph(3)), 1.0)
    k4 = ~np.eye(4, dtype=bool)
    assert np.isclose(fiedler_value(k4), 4.0)
    # Path P4: 2 - 2cos(pi/4) = 2 - sqrt(2)
    assert np.isclose(fiedler_value(path_graph(4)), 2 - np.sqrt(2))


def test_laplacian_rows_sum_to_zero():
    L = laplacian(path_graph(5))
    assert np.allclose(L.sum(axis=1), 0)


def test_disconnected_graph_has_zero_lambda2():
    pos = np.array([[0, 0], [1, 0], [10, 0], [11, 0]], dtype=float)
    adj = disk_graph(pos, radius=2.0)
    assert fiedler_value(adj) < 1e-9
    assert not is_connected(adj)
    assert is_connected(disk_graph(pos, radius=20.0))


def test_disk_graph_boundary_and_no_self_loops():
    pos = np.array([[0, 0], [1, 0]], dtype=float)
    adj = disk_graph(pos, radius=1.0)  # exactly at range -> connected
    assert adj[0, 1] and adj[1, 0] and not adj.diagonal().any()


def test_knn_symmetrisation():
    # Robots 0,1,2 clustered; robot 3 far away. With k=1, 3's nearest is 2 but
    # 2's nearest is 1 -> raw k-NN is asymmetric.
    pos = np.array([[0, 0], [1, 0], [2.2, 0], [10, 0]], dtype=float)
    union = knn_graph(pos, k=1, mode="union")
    mutual = knn_graph(pos, k=1, mode="mutual")
    for adj in (union, mutual):
        assert (adj == adj.T).all() and not adj.diagonal().any()
    assert union[2, 3] and union[3, 2]  # one direction (3->2) suffices for union
    assert not mutual[2, 3] and not mutual[3, 2]  # 2->3 is missing for mutual
    assert (mutual <= union).all()
    assert union.sum(axis=1).min() >= 1  # union: everyone has >= k neighbours
