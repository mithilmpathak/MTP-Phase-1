"""
Communication Topologies for the multi-agent systems

CONVENTION
 (taken from official repo, agents.py L150)
 adj[i][j] = 1 means agent i SENDS to agent j
 Agent j reads its incoming views from column j: senders = nonzero(adj[:, j])
The regular topologies below reproduce 'get_adj_matrix' in the official repo

so our experiment use the same graph.

Repo's star is actually a WHEEL GRAPH

We also offer pure_star for later experiments
"""

import numpy as np

REGULAR = ("chain", "tree", "star")

def chain(n : int) -> np.ndarray:
    adj = np.zeros((n,n), dtype = int)
    for i in range(n-1):
        adj[i, i+1] = adj[i+1, i] = 1
    return adj

def tree(n : int) -> np.ndarray:
    """
    Binary tree rooted at 0 with bidrectional edges (children of i are 2i + 1, 2 + 2)
    """
    adj = np.zeros((n,n), dtype=int)
    for i in range(n-1):
        for child in (2*i + 1, 2*i + 2):
            if child < n:
                adj[i,child] = adj[child, i] = 1
    return adj

def star(n:int) -> np.ndarray:
    """
    Repo-compatible 'star': hub 0 linked to all, plus a ring 1-2..-(n-1)  1 (a wheel graph)
    """
    adj = np.zeros((n,n), dtype = int)
    for i in range(1, n):
        adj[0,i] = adj[i,0] = 1
    for i in range(1, n-1):
        adj[i, i+1] = adj[i+1, i] = 1
    adj[1, n-1] = adj[n-1,1] = 1
    return adj

def pure_star(n: int) -> np.ndarray:
    """
    A true star: hub 0 linked to every other node, no other edges
    """
    adj = np.zeros((n,n), dtype = int)
    adj[0, 1:] = 1
    adj[1:, 0] = 1
    return adj

def random_directed(n: int, density: float, rng: np.random.Generator) -> np.ndarray:
    """
    Directed Erdos-Renyi graph without self-loops
    Each ordered pair (i,j), i!=j is an edge independently with probability
    """
    if not 0.0 <= density <= 1.0:
        raise ValueError("density must be in [0,1]")
    adj = (rng.random((n,n)) <= density).astype(int)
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
            raise ValueError("random topology needs 'density' and 'rng'")
        return random_directed(n, density, rng)
    raise ValueError(f"Unknown topology kind '{kind}'")

def senders_of(adj: np.ndarray, j: int) ->list[int]:
    """Agents whose messages agent j reads (column of j of adj)"""
    return np.nonzero(adj[:, j])[0].tolist()

def edge_list(adj: np.ndarray) -> list[tuple[int,int]]:
    """(sender, receiver pairs, in the same order as adj.nonzero())"""
    rows, cols = adj.nonzero()
    return list(zip(rows.tolist(), cols.tolist()))