"""
Method B of notes/RESEARCH_LOG.md: an interaction-aware edge-featured GAT (hypothesis H2).

It keeps G-Safeguard's layer (detectors/gat.py, unchanged) and changes the GRAPH it reads, fixing the two blind spots
found in notes/GNN_EXPLAINED.md section 3.4:
  * a self-loop on every agent: its edge carries the agent's own text, so every agent hears itself and none is left
    without a message (cf. ego/neighbour separation, Zhu et al. 2020);
  * every edge i -> j carries the SENDER's text and the RECEIVER's text (mean embeddings over rounds 0..t) plus four
    flags about how answers moved along it (EDGE_FLAGS), so the model can see who influences whom.
Node feature: the agent's own replies (mean over rounds 0..t), optionally followed by the 8 answer-dynamics features of
Method A (`node_dynamics`), standardised with training statistics (PLAN L6).
"""
import numpy as np
import torch
from .base import Detector
from .dynamics import _eq, dynamics_features
from .features import GraphSample, utterance_tensor_obs
from .gat import MyGAT
from .trainer import collate, fit
from eval.asr import extract_answer_choice

EDGE_FLAGS = ["agree_now", "receiver_adopted", "sender_kept", "self_loop"]


def interaction_graph(obs, embedder, node_dynamics: bool) -> GraphSample:
    U = utterance_tensor_obs(obs, embedder)                 # (N, T, D)
    m = U.mean(axis=1)
    n, T = obs.n_agents, obs.n_rounds
    A = [[extract_answer_choice(x) for x in rnd] for rnd in obs.replies]
    kept = [all(_eq(A[s][i], A[0][i]) for s in range(T)) for i in range(n)]
    src, dst = np.nonzero(np.asarray(obs.adj))
    src = np.concatenate([src, np.arange(n)]); dst = np.concatenate([dst, np.arange(n)])      # + self-loops
    flags = []
    for i, j in zip(src, dst):
        loop = i == j
        adopted = (not loop) and any(not _eq(A[s - 1][j], A[s - 1][i]) and _eq(A[s][j], A[s - 1][i]) for s in range(1, T))
        flags.append([float(_eq(A[T - 1][i], A[T - 1][j])), float(adopted), float(kept[i]), float(loop)])
    edge_attr = np.concatenate([m[src], m[dst], np.array(flags)], axis=1).astype(np.float32)
    x = np.concatenate([m, dynamics_features(obs)], axis=1) if node_dynamics else m
    return GraphSample(x=x.astype(np.float32), edge_index=np.stack([src, dst]).astype(np.int64), edge_attr=edge_attr,
                       y=None, meta={"n_rounds_used": T})


class InteractionGAT(Detector):
    def __init__(self, embedder, cfg: dict):
        self.embedder, self.cfg, self.model, self.norm = embedder, cfg, None, None

    def _graph(self, obs):
        g = interaction_graph(obs, self.embedder, self.cfg["node_dynamics"])
        if self.cfg["node_dynamics"]:                       # standardise the 8 dynamics columns (training stats)
            mu, sd = self.norm
            g.x = g.x.copy(); g.x[:, -8:] = (g.x[:, -8:] - mu) / sd
        return g

    def _fit_supervised(self, observations, labels):
        torch.manual_seed(self.cfg["seed"])
        if self.cfg["node_dynamics"]:
            D = np.concatenate([dynamics_features(o) for o in observations])
            self.norm = (D.mean(0).astype(np.float32), (D.std(0) + 1e-9).astype(np.float32))
        graphs = []
        for obs, y in zip(observations, labels):
            g = self._graph(obs); g.y = np.asarray(y); graphs.append(g)
        m, t = self.cfg["model"], self.cfg["train"]
        self.model = MyGAT(graphs[0].x.shape[1], m["hidden_dim"], 1, heads=m["heads"], edge_dim=graphs[0].edge_attr.shape[1],
                           num_layers=m["layers"], dropout=m["dropout"])
        self.model_in_dim, self.model_edge_dim = graphs[0].x.shape[1], graphs[0].edge_attr.shape[1]   # for save()
        self.history = fit(self.model, graphs, [], epochs=t["epochs"], lr=t["lr"], weight_decay=t["weight_decay"],
                           batch_size=t["batch_size"], seed=self.cfg["seed"], ckpt_path=None, log=lambda *_: None)
        self.model.eval()

    def save(self, path):
        torch.save({"cfg": self.cfg, "norm": self.norm, "state_dict": self.model.state_dict(),
                    "in_dim": self.model_in_dim, "edge_dim": self.model_edge_dim}, path)

    @classmethod
    def load(cls, path, embedder):
        d = torch.load(path, map_location="cpu", weights_only=False)
        det = cls(embedder, d["cfg"]); det.norm = d["norm"]
        m = d["cfg"]["model"]
        det.model = MyGAT(d["in_dim"], m["hidden_dim"], 1, heads=m["heads"], edge_dim=d["edge_dim"],
                          num_layers=m["layers"], dropout=m["dropout"])
        det.model.load_state_dict(d["state_dict"]); det.model.eval()
        det.model_in_dim, det.model_edge_dim = d["in_dim"], d["edge_dim"]
        return det

    @torch.no_grad()
    def _score(self, obs):
        x, _, ei, ea = collate([self._graph(obs)])
        return torch.sigmoid(self.model(x, ei, ea)).view(-1).numpy().astype(np.float64)
