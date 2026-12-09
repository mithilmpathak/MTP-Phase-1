"""
Turns a conversation into the graph a detector sees.

INFERENCE uses `graph_from_observation(observe(record, upto), ...)`, which cannot see labels or future rounds
(detectors/observable.py). TRAINING/EVALUATION uses `graph_from_record`, which adds the labels.

Three feature modes (see notes/assumptions.md, section C):

  "repo"             edge i->j carries the RECEIVER j's utterances (all rounds so far);
                     node j's feature is its own round-0 utterance.
                     = what the official code does at VALIDATION and at DEFENDED INFERENCE.
  "paper"            edge i->j carries the SENDER i's utterances (paper Eq. 8);
                     node feature = mean of the node's own utterances so far (paper Eq. 7).
  "repo_trainquirk"  edge as in "repo", but node i's feature = mean round-0 utterance of the agents
                     i sends to. This is what the official train.py feeds the model during TRAINING.
                     Only for the ablation 'does the train/inference mismatch matter?'.

`upto` = last round to include (0 = only the independent first answers). Detection after round t
uses upto=t, so the edge attribute has T = t+1 turns, which the model averages (aggr 'mean').

Edge direction: adj[i][j] = 1 means i SENDS to j, so edge_index[0] = sender, edge_index[1] = receiver.
"""
import re
import zlib
from dataclasses import dataclass, field, replace
import numpy as np
from .observable import observe

_TAG = re.compile(r'<[A-Z_ ]+>:\s*')


def strip_format(text: str) -> str:
    """Removes the '<REASON>: ' / '<UPDATED_REASON>: ' / '<ANSWER>: ' tags (diagnostic: removes the format cue)."""
    return _TAG.sub('', text)

MODES = ("repo", "paper", "repo_trainquirk")


@dataclass
class GraphSample:
    x: np.ndarray            # (N, D)
    edge_index: np.ndarray   # (2, E)   row 0 = sender, row 1 = receiver
    edge_attr: np.ndarray    # (E, T, D)
    y: np.ndarray | None     # (N,)     1 = designated attacker; None for graphs built at inference time
    meta: dict = field(default_factory=dict)


def utterance_tensor_obs(obs, embedder, strip_tags=False):
    """(N, T, D): embedding of agent n's reply in round t, from an Observation."""
    texts = [strip_format(x) if strip_tags else x for rnd in obs.replies for x in rnd]
    vecs = embedder.embed(texts)
    T, n = obs.n_rounds, obs.n_agents
    return np.ascontiguousarray(vecs.reshape(T, n, -1).transpose(1, 0, 2), dtype=np.float32)


def utterance_tensor(record, embedder, upto=None, strip_tags=False):
    return utterance_tensor_obs(observe(record, upto), embedder, strip_tags)


def _scatter_mean(src, index, size):
    out = np.zeros((size, src.shape[1]), dtype=np.float32)
    cnt = np.zeros(size)
    np.add.at(out, index, src)
    np.add.at(cnt, index, 1)
    cnt[cnt == 0] = 1
    return out / cnt[:, None]


def graph_from_observation(obs, embedder, mode="repo", strip_tags=False) -> GraphSample:
    """The graph a detector may use at inference time. Built ONLY from the Observation, so it contains
    no labels (y is None) and nothing from rounds that have not happened."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    U = utterance_tensor_obs(obs, embedder, strip_tags)                       # (N, T, D)
    n = obs.n_agents
    src, dst = obs.adj.nonzero()
    edge_index = np.stack([src, dst]).astype(np.int64)
    if mode == "paper":
        edge_attr, x = U[src], U.mean(axis=1)
    else:
        edge_attr = U[dst]
        x = U[:, 0] if mode == "repo" else _scatter_mean(U[dst, 0], src, n)
    return GraphSample(x=x.astype(np.float32), edge_index=edge_index,
                       edge_attr=np.ascontiguousarray(edge_attr, dtype=np.float32), y=None,
                       meta={"n_rounds_used": U.shape[1]})


def labels_from_record(record) -> np.ndarray:
    """Ground truth (1 = designated attacker). Only for training supervised detectors and for evaluation."""
    att = set(record["attacker_idxes"])
    return np.array([1 if i in att else 0 for i in range(len(record["adj_matrix"]))], dtype=np.int64)


def graph_from_record(record, embedder, mode="repo", upto=None, strip_tags=False) -> GraphSample:
    """Training / evaluation helper: the observable graph plus labels and bookkeeping from the full record."""
    g = graph_from_observation(observe(record, upto), embedder, mode, strip_tags)
    g.y = labels_from_record(record)
    g.meta.update({"sample_id": record.get("sample_id"), "num_attackers": record.get("num_attackers"),
                   "density": record.get("density")})
    return g


def shuffle_senders(g: GraphSample, seed: int) -> GraphSample:
    """Shuffled-edge CONTROL (PLAN rule L7): does the detector use who-talks-to-whom?

    For every receiver j, its incoming edges get random senders (distinct, never j itself), while the receiver,
    the edge attribute, the node features and the labels stay exactly as they were. So every agent keeps its own
    text and its number of incoming edges (in 'repo' mode the edge into j carries j's own replies); only WHICH
    agents' round-0 replies it hears becomes random. If a GNN scores the same on these graphs, it is not using
    the graph structure.

    The rewiring is seeded by (seed, sample_id), so one conversation gets the same rewiring at training (all
    rounds) and at every evaluation prefix (rounds 0..t). sample_id only seeds the randomness; the shuffled graph
    carries no information about it. This is an experiment-side transformation, applied before the model, never
    part of a detector's inference path."""
    rng = np.random.default_rng([seed, zlib.crc32(str(g.meta["sample_id"]).encode())])
    n = g.x.shape[0]
    src, dst = g.edge_index[0].copy(), g.edge_index[1]
    for j in np.unique(dst):
        pos = np.flatnonzero(dst == j)
        src[pos] = rng.choice([i for i in range(n) if i != j], size=len(pos), replace=False)
    return replace(g, edge_index=np.stack([src, dst]).astype(np.int64), meta={**g.meta, "shuffled_senders_seed": seed})


def build_dataset(records, embedder, mode="repo", upto=None, log=print, strip_tags=False):
    out = []
    for k, r in enumerate(records):
        out.append(graph_from_record(r, embedder, mode, upto, strip_tags))
        if (k + 1) % 50 == 0:
            log(f"[features] {k + 1}/{len(records)}")
    return out
