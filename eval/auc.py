"""AUROC without sklearn, plus a bootstrap over GRAPHS (agents inside one graph are not independent)."""
import numpy as np


def auroc(scores, labels):
    """Probability that a random attacker gets a higher score than a random normal agent (ties count 1/2).
    Returns nan if only one class is present."""
    scores, labels = np.asarray(scores, dtype=float), np.asarray(labels).astype(int)
    pos, neg = scores[labels == 1], scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores))
    s = scores[order]
    i = 0
    while i < len(s):                       # average ranks over ties
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    r_pos = ranks[labels == 1].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def bootstrap_auroc(per_graph, B=500, seed=0):
    """per_graph: list of (scores, labels) per conversation. Returns (auroc, lo, hi), 95% interval over graphs."""
    rng = np.random.default_rng(seed)
    pool = lambda idx: (np.concatenate([per_graph[i][0] for i in idx]), np.concatenate([per_graph[i][1] for i in idx]))
    point = auroc(*pool(range(len(per_graph))))
    vals = []
    for _ in range(B):
        a = auroc(*pool(rng.integers(len(per_graph), size=len(per_graph))))
        if not np.isnan(a):
            vals.append(a)
    lo, hi = np.percentile(vals, [2.5, 97.5]) if vals else (float("nan"), float("nan"))
    return point, float(lo), float(hi)
