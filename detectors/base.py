"""
The Detector interface (PLAN.md section 7). Every detector (G-Safeguard, BlindGuard, XG-Guard) is used the
same way, so the defended loop and the evaluation never need to know which one they are running:

    det.fit_supervised(observations, labels)   G-Safeguard only: labels come from labels_from_record (features.py)
    det.fit_unsupervised(clean_observations)   BlindGuard, XG-Guard: attack-free data only (D3), no labels at all
    det.score(obs) -> (N,) array               anomaly score per agent, higher = more suspicious

Scoring and deciding are separate (rule L5): `score` never says who is flagged; detectors/selection.py does.

How a detector is written: subclass Detector and implement `_score` plus ONE of `_fit_supervised` /
`_fit_unsupervised`. The public methods check the inputs and outputs, then call yours. The checks are the point:
  * only an Observation may go in (rule L11): passing a raw record, which holds attacker_idxes, fails loudly;
  * an unsupervised detector has no way to receive labels, and calling the wrong fit method fails loudly (L3);
  * the output must be exactly one finite number per agent (a NaN would silently corrupt AUROC).
Whether the clean data is really attack-free cannot be checked from observations; that is the caller's job
(the config must point to an attackers: [0] dataset).
"""
import numpy as np
from .observable import Observation


def _check_observations(observations):
    for obs in observations:
        if not isinstance(obs, Observation):
            raise TypeError(f"detectors take Observation objects (detectors/observable.py), got {type(obs).__name__}")


class Detector:
    # ---- public methods: called by training scripts, the defended loop and evaluation ----
    def fit_supervised(self, observations, labels) -> None:
        _check_observations(observations)
        if len(observations) != len(labels):
            raise ValueError(f"{len(observations)} observations but {len(labels)} label vectors")
        for obs, y in zip(observations, labels):
            y = np.asarray(y)
            if y.shape != (obs.n_agents,):
                raise ValueError(f"need one label per agent: shape {(obs.n_agents,)}, got {y.shape}")
            if not np.isin(y, (0, 1)).all():
                raise ValueError("labels must be 0 (normal) or 1 (attacker)")
        self._fit_supervised(observations, labels)

    def fit_unsupervised(self, clean_observations) -> None:
        _check_observations(clean_observations)
        self._fit_unsupervised(clean_observations)

    def score(self, obs: Observation) -> np.ndarray:
        _check_observations([obs])
        s = np.asarray(self._score(obs), dtype=np.float64)
        if s.shape != (obs.n_agents,):
            raise ValueError(f"score must have shape {(obs.n_agents,)}, got {s.shape}")
        if not np.isfinite(s).all():
            raise ValueError("score contains NaN or inf")
        return s

    # ---- what each detector implements ----
    def _fit_supervised(self, observations, labels) -> None:
        raise NotImplementedError(f"{type(self).__name__} is not a supervised detector")

    def _fit_unsupervised(self, clean_observations) -> None:
        raise NotImplementedError(f"{type(self).__name__} is not an unsupervised detector")

    def _score(self, obs: Observation) -> np.ndarray:
        raise NotImplementedError
