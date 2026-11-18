"""
Communication topologies for the multi-agent system.

CONVENTION (taken from the official repo, agents.py L150):
    adj[i][j] == 1   means agent i SENDS to agent j.
    Agent j therefore reads its incoming views from COLUMN j:  senders = nonzero(adj[:, j]).

The regular topologies below reproduce `get_adj_matrix` in the official repo's utils.py
exactly, so our experiments use the same graphs. Note that the repo's "star" is really a
WHEEL graph (hub 0 connected to everyone, plus a ring through the outer nodes). We keep it
under the name "star" for comparability and also offer `pure_star` for later experiments.
"""
import numpy as np

REGULAR = ("chain", "tree", "star")


def chain(n: int) -> np.ndarray:
    adj = np.zeros((n, n), dtype=int)
    for i in range(n - 1):
        adj[i, i + 1] = adj[i + 1, i] = 1
    return adj


def tree(n: int) -> np.ndarray:
    """Binary tree rooted at 0 with bidirectional edges (children of i are 2i+1 and 2i+2)."""
    adj = np.zeros((n, n), dtype=int)
    for i in range(n):
        for child in (2 * i + 1, 2 * i + 2):
            if child < n:
                adj[i, child] = adj[child, i] = 1
    return adj


def star(n: int) -> np.ndarray:
    """Repo-compatible 'star': hub 0 linked to all, plus a ring 1-2-...-(n-1)-1 (a wheel graph)."""
    adj = np.zeros((n, n), dtype=int)
    for i in range(1, n):
        adj[0, i] = adj[i, 0] = 1
    for i in range(1, n - 1):
        adj[i, i + 1] = adj[i + 1, i] = 1
    adj[1, n - 1] = adj[n - 1, 1] = 1
    return adj


def pure_star(n: int) -> np.ndarray:
    """A true star: hub 0 linked to every other node, no other edges."""
    adj = np.zeros((n, n), dtype=int)
    adj[0, 1:] = 1
    adj[1:, 0] = 1
    return adj


def random_directed(n: int, density: float, rng: np.random.Generator) -> np.ndarray:
    """Directed Erdos-Renyi graph without self-loops (official repo: gen_graph.py L35-37).
    Each ordered pair (i, j), i != j, is an edge independently with probability `density`."""
    if not 0.0 <= density <= 1.0:
        raise ValueError("density must be in [0, 1]")
    adj = (rng.random((n, n)) <= density).astype(int)
    np.fill_diagonal(adj, 0)
    return adj


def make_topology(kind: str, n: int, density: float | None = None,
                  rng: np.random.Generator | None = None) -> np.ndarray:
    if kind == "chain":
        return chain(n)
    if kind == "tree":
        return tree(n)
    if kind == "star":
        return star(n)
    if kind == "pure_star":
        return pure_star(n)
    if kind == "random":
        if density is None or rng is None:
            raise ValueError("random topology needs `density` and `rng`")
        return random_directed(n, density, rng)
    raise ValueError(f"unknown topology '{kind}'")


def senders_of(adj: np.ndarray, j: int) -> list[int]:
    """Agents whose messages agent j reads (column j of adj)."""
    return np.nonzero(adj[:, j])[0].tolist()


def edge_list(adj: np.ndarray) -> list[tuple[int, int]]:
    """(sender, receiver) pairs, in the same order as adj.nonzero()."""
    rows, cols = adj.nonzero()
    return list(zip(rows.tolist(), cols.tolist()))
