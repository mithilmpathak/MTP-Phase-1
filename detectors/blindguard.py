"""
BlindGuard: an UNSUPERVISED attacker detector, trained only on attack-free conversations (D3).

Implemented from the BlindGuard paper (papers/BlindGuard: Methodology section, Algorithm 1, Appendix "Detailed
Experimental Setups"). Where the paper is silent, the official repository (cloned/BlindGuard, PI/train_un1.py with
defend_type SCL, PI/TAM.py GATSCL) was READ for conventions, not copied. Every choice: notes/assumptions.md, rows "BG".

Idea: no attacker is ever seen during training. Instead, the model learns what a NORMAL agent looks like inside
its conversation by solving a pretext task: some agents' embeddings are corrupted with random directional noise,
and a contrastive loss pulls normal agents together and pushes corrupted ones away. At test time an attacker,
being "unlike the others", should land far from its group.

  1. Node feature    x_i = frozen MiniLM embedding of agent i's LATEST reply in the observation (round t).
  2. Encoder         h_s = x_i (self), h_n = sum_j A_ij x_j (neighbours), h_g = mean_k x_k (whole group),
                     z_i = g([h_s || h_n || h_g]) (paper Eq. 2-3). A_ij = 1/indeg(i) if j sends to i. g = one linear
                     layer to 512 dims (as the repo; paper: "an MLP", hidden 512), or a 2-layer MLP if model.hidden is set.
  3. Pretext         per conversation pick k agents (repo: k = 3 of 8), x~ = x + alpha * ||x|| * eps/||eps||,
                     eps ~ N(0, I) (paper Eq. 4, alpha = 0.8); pseudo-label 1 for corrupted, 0 for the rest.
  4. Loss            the paper's contrastive loss (Eq. 5) within ONE conversation, one gradient step per conversation
                     (Algorithm 1): for anchor i and positive j (same label, j != i)
                         -log( e^{s_ij/tau} / (e^{s_ij/tau} + sum_{k negative} e^{s_ik/tau}) ),
                     averaged over positives and anchors; s = cosine similarity of z; tau = 0.3 (repo value).
                     NOTE: the denominator holds only this positive and the negatives (not all agents, as in the
                     standard Khosla et al. loss). With the standard loss the encoder collapses on our data
                     (notes/README.md section 4.6); with the paper's loss it does not.
  5. Score           s_i = - mean over k != i of cos(z_i, z_k): higher = less similar to the group = more suspicious.
The untrained version of step 5 on raw x is the "raw-embedding outlier" baseline (paper Eq. 7).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from .base import Detector


def corrupt(x: np.ndarray, alpha: float, rng: np.random.Generator) -> np.ndarray:
    """Directional noise, one random direction per row, of length alpha * ||x_row||."""
    eps = rng.standard_normal(x.shape)
    eps /= np.linalg.norm(eps, axis=-1, keepdims=True)
    return x + alpha * np.linalg.norm(x, axis=-1, keepdims=True) * eps


def neighbour_matrix(adj) -> np.ndarray:
    """A[i, j] = 1/indeg(i) if agent j sends to agent i (adj[j][i] = 1), else 0. Row i averages i's senders;
    an agent nobody sends to gets an all-zero row (its neighbour part is the zero vector)."""
    A = np.asarray(adj, dtype=np.float32).T
    deg = A.sum(axis=1, keepdims=True)
    return np.divide(A, deg, out=np.zeros_like(A), where=deg > 0)


def blindguard_loss(z: torch.Tensor, labels: torch.Tensor, tau: float) -> torch.Tensor:
    """Paper Eq. 5 for one conversation. P_i = agents with the same label as i, i excluded (paper's definition;
    the repo also counts i itself as a positive)."""
    z = F.normalize(z, dim=1)
    e = torch.exp(z @ z.T / tau)
    eye = torch.eye(len(z), dtype=torch.bool, device=z.device)
    same = labels[:, None] == labels[None, :]
    pos, neg = same & ~eye, ~same
    neg_sum = (e * neg).sum(1, keepdim=True)
    log_p = torch.log(e / (e + neg_sum))
    per_anchor = (log_p * pos).sum(1) / pos.sum(1).clamp(min=1)
    return -per_anchor[pos.sum(1) > 0].mean()


class Encoder(nn.Module):
    def __init__(self, dim, hidden, out, use_neighbour=True, use_global=True):
        super().__init__()
        self.use_neighbour, self.use_global = use_neighbour, use_global
        n_parts = 1 + int(use_neighbour) + int(use_global)
        if hidden is None:                                    # one linear layer (repo GATSCL.fc)
            self.mlp = nn.Sequential(nn.Linear(n_parts * dim, out))
        else:
            self.mlp = nn.Sequential(nn.Linear(n_parts * dim, hidden), nn.ReLU(), nn.Linear(hidden, out))

    def forward(self, X, A):                                  # one conversation: X (N, D), A (N, N)
        parts = [X]                                           # h_s
        if self.use_neighbour:
            parts.append(A @ X)                               # h_n
        if self.use_global:
            parts.append(X.mean(0, keepdim=True).expand_as(X))  # h_g
        return self.mlp(torch.cat(parts, dim=1))


class BlindGuard(Detector):
    def __init__(self, embedder, cfg: dict):
        self.embedder, self.cfg = embedder, cfg
        self.encoder, self.history = None, []

    def _features(self, obs):
        X = np.asarray(self.embedder.embed(list(obs.replies[-1])), dtype=np.float32)
        return X, neighbour_matrix(obs.adj)

    def _build(self, dim):
        m = self.cfg["model"]
        self.encoder = Encoder(dim, m["hidden"], m["out"], m["use_neighbour"], m["use_global"])

    def _fit_unsupervised(self, clean_observations):
        t, seed = self.cfg["train"], self.cfg["seed"]
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        data = [self._features(o) for o in clean_observations]       # embed once; corruption is redrawn every epoch
        self._build(data[0][0].shape[1])
        opt = torch.optim.Adam(self.encoder.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
        # paper appendix: cosine annealing, T_max = 10, eta_min = 1e-5
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=t["cosine_tmax"], eta_min=t["cosine_eta_min"])
        self.history = []
        for _ in range(t["epochs"]):
            self.encoder.train()
            losses = []
            for gi in rng.permutation(len(data)):                     # one conversation per step (Algorithm 1)
                X, A = data[gi]
                k = int(rng.integers(t["corrupt_min"], t["corrupt_max"] + 1))
                idx = rng.choice(len(X), size=k, replace=False)
                Xc = X.copy(); Xc[idx] = corrupt(X[idx], t["alpha"], rng)
                y = np.zeros(len(X), dtype=np.int64); y[idx] = 1
                loss = blindguard_loss(self.encoder(torch.as_tensor(Xc), torch.as_tensor(A)), torch.as_tensor(y), t["tau"])
                opt.zero_grad(); loss.backward(); opt.step()
                losses.append(loss.item())
            sched.step()
            self.history.append(float(np.mean(losses)))

    @torch.no_grad()
    def score_features(self, X, A) -> np.ndarray:
        """Score from features directly (used by _score, and by the pretext test)."""
        self.encoder.eval()
        z = F.normalize(self.encoder(torch.as_tensor(X, dtype=torch.float32), torch.as_tensor(A)), dim=1)
        S = z @ z.T
        n = len(z)
        return (-(S.sum(1) - S.diagonal()) / (n - 1)).numpy()     # - mean cosine to the OTHER agents

    def _score(self, obs):
        if self.encoder is None:
            raise RuntimeError("BlindGuard is not trained: call fit_unsupervised or load first")
        return self.score_features(*self._features(obs))

    def save(self, path):
        torch.save({"state": self.encoder.state_dict(), "dim": self.encoder.mlp[0].in_features, "cfg": self.cfg,
                    "history": self.history}, path)

    def load(self, path):
        ck = torch.load(path, map_location="cpu")
        m = self.cfg["model"]
        n_parts = 1 + int(m["use_neighbour"]) + int(m["use_global"])
        self._build(ck["dim"] // n_parts)
        self.encoder.load_state_dict(ck["state"])
        self.history = ck.get("history", [])
