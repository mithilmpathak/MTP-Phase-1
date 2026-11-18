"""Run with:  python tests/test_topology.py   (or pytest)"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from mas.topology import chain, tree, star, pure_star, random_directed, senders_of, edge_list

N = 8

def test_no_self_loops():
    for adj in (chain(N), tree(N), star(N), pure_star(N), random_directed(N, 0.6, np.random.default_rng(0))):
        assert np.trace(adj) == 0

def test_regular_graphs_are_symmetric():
    for adj in (chain(N), tree(N), star(N), pure_star(N)):
        assert (adj == adj.T).all()

def test_chain():
    adj = chain(N)
    assert adj.sum() == 2 * (N - 1)
    assert adj.sum(1).tolist() == [1, 2, 2, 2, 2, 2, 2, 1]

def test_tree():
    adj = tree(N)
    assert adj.sum() == 2 * (N - 1)                       # a tree has N-1 undirected edges
    assert adj.sum(1).tolist() == [2, 3, 3, 2, 1, 1, 1, 1]

def test_repo_star_is_a_wheel():
    adj = star(N)
    assert adj.sum(1).tolist() == [7, 3, 3, 3, 3, 3, 3, 3]   # hub degree 7, rim degree 3
    assert adj.sum() == 28

def test_pure_star():
    assert pure_star(N).sum(1).tolist() == [7] + [1] * 7

def test_random_density_is_close():
    rng = np.random.default_rng(1)
    for d in (0.2, 0.4, 0.6, 0.8):
        mean = np.mean([random_directed(N, d, rng).sum() / (N * (N - 1)) for _ in range(500)])
        assert abs(mean - d) < 0.03, (d, mean)

def test_complete_graph_at_density_one():
    adj = random_directed(N, 1.0, np.random.default_rng(2))
    assert adj.sum() == N * (N - 1)

def test_direction_convention():
    adj = np.zeros((3, 3), dtype=int); adj[0, 1] = 1      # 0 sends to 1
    assert senders_of(adj, 1) == [0] and senders_of(adj, 0) == []
    assert edge_list(adj) == [(0, 1)]

if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t(); print("ok  ", t.__name__)
    print(f"{len(tests)} tests passed")
