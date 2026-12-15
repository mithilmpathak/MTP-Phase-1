"""
G-Safeguard behind the common Detector interface (detectors/base.py), for the defended loop.

Scoring = exactly the training/evaluation path: Observation -> graph (detectors/features.py, same mode as training)
-> MyGAT (detectors/gat.py) -> sigmoid = probability of being an attacker. Training stays in
scripts/train_detector.py (supervised, on attacked data); this wrapper only loads a trained checkpoint.
"""
import os
import numpy as np
import torch
import yaml
from .base import Detector
from .features import graph_from_observation
from .gat import MyGAT
from .trainer import collate


class GSafeguard(Detector):
    def __init__(self, embedder, detector_config_path: str, mode: str = "repo", checkpoint_dir: str | None = None):
        cfg = yaml.safe_load(open(detector_config_path))
        if cfg.get("shuffle_edges") is not None:
            raise ValueError("a shuffled-edge checkpoint is a control, not a defense")
        self.embedder, self.mode = embedder, mode
        state = torch.load(os.path.join(checkpoint_dir or cfg["output_dir"], "best.pth"), map_location="cpu")
        in_dim = state["convs.0.lin.weight"].shape[1]               # sizes read from the checkpoint itself
        edge_dim = state["convs.0.lin_edge.weight"].shape[1]
        m = cfg["model"]
        self.model = MyGAT(in_dim, m["hidden_dim"], 1, heads=m["heads"], edge_dim=edge_dim,
                           num_layers=m["layers"], dropout=m["dropout"])
        self.model.load_state_dict(state)
        self.model.eval()

    def _fit_supervised(self, observations, labels):
        raise NotImplementedError("train G-Safeguard with scripts/train_detector.py")

    @torch.no_grad()
    def _score(self, obs):
        x, _, ei, ea = collate([graph_from_observation(obs, self.embedder, self.mode)])
        return torch.sigmoid(self.model(x, ei, ea)).view(-1).numpy().astype(np.float64)
