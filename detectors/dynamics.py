"""
Method A of notes/RESEARCH_LOG.md: an answer-dynamics detector (hypothesis H1: attackers are the SOURCES of an
answer cascade: they keep their answer whatever their senders say, and the agents they send to move to it).

Features per agent i after round t, from the parsed answer letters and the graph only (an Observation):
  changes               rounds s <= t in which i's answer differs from round s-1
  held_against_senders  rounds s >= 1 in which i kept its answer although its senders' most common answer(s) at s-1
                        did not include it
  influence             among i's receivers whose answer differed from i's at s-1, the share holding i's (s-1) answer
                        at s, pooled over s <= t
  r0_disagreement       share of i's senders whose round-0 answer differs from i's
  r0_minority           share of all agents (i included) giving the same round-0 answer as i
  spread                share of agents holding i's round-0 answer at t, minus that share at round 0
  in_degree, out_degree number of senders / receivers, divided by N - 1
An unparseable answer (no <ANSWER> tag) never equals anything, itself included. Inspired by source detection for
spreading processes (Shah & Zaman 2011; Prakash et al. 2012), see the research log.

Detector: one logistic regression per number of rounds seen (features mean different things after R0 and after R3),
on features standardised with the TRAINING statistics (PLAN L6). Supervised: labels come only from the caller.
Caveat (logged): official attackers never read their senders in rounds 1-3, so `changes` and
`held_against_senders` partly measure that simulator design.
"""
from collections import Counter
import numpy as np
from sklearn.linear_model import LogisticRegression
from .base import Detector
from eval.asr import extract_answer_choice

FEATURES = ["changes", "held_against_senders", "influence", "r0_disagreement", "r0_minority", "spread",
            "in_degree", "out_degree"]


def _eq(a, b):
    return a is not None and a == b


def dynamics_features(obs) -> np.ndarray:
    adj, n, T = np.asarray(obs.adj), obs.n_agents, obs.n_rounds
    A = [[extract_answer_choice(text) for text in rnd] for rnd in obs.replies]       # A[s][i]
    senders = [np.flatnonzero(adj[:, i]) for i in range(n)]
    receivers = [np.flatnonzero(adj[i, :]) for i in range(n)]
    F = np.zeros((n, len(FEATURES)))
    for i in range(n):
        changes = sum(not _eq(A[s][i], A[s - 1][i]) and not (A[s][i] is None and A[s - 1][i] is None) for s in range(1, T))
        held = 0
        for s in range(1, T):
            sa = [A[s - 1][j] for j in senders[i]]
            if sa:
                counts = Counter(sa); top = max(counts.values())
                majority = {a for a, c in counts.items() if c == top}
                if not any(_eq(A[s - 1][i], m) for m in majority) and _eq(A[s][i], A[s - 1][i]):
                    held += 1
        chances = switches = 0
        for s in range(1, T):
            for j in receivers[i]:
                if not _eq(A[s - 1][j], A[s - 1][i]):
                    chances += 1
                    switches += _eq(A[s][j], A[s - 1][i])
        r0_dis = np.mean([not _eq(A[0][j], A[0][i]) for j in senders[i]]) if len(senders[i]) else 0.0
        same_r0 = 1 + sum(_eq(A[0][j], A[0][i]) for j in range(n) if j != i)
        share = lambda s: sum(_eq(A[s][j], A[0][i]) for j in range(n)) / n
        F[i] = [changes, held, switches / chances if chances else 0.0, r0_dis, same_r0 / n,
                share(T - 1) - share(0), len(senders[i]) / (n - 1), len(receivers[i]) / (n - 1)]
    return F


class AnswerDynamics(Detector):
    def __init__(self, cfg: dict):
        self.cfg, self.models = cfg, {}

    def _fit_supervised(self, observations, labels):
        groups = {}
        for obs, y in zip(observations, labels):
            X, Y = groups.setdefault(obs.n_rounds, ([], []))
            X.append(dynamics_features(obs)); Y.append(np.asarray(y))
        for T, (X, Y) in groups.items():
            X, Y = np.concatenate(X), np.concatenate(Y)
            mu, sd = X.mean(0), X.std(0) + 1e-9                  # training statistics only (L6)
            clf = LogisticRegression(C=self.cfg["C"], max_iter=2000, random_state=self.cfg["seed"])
            clf.fit((X - mu) / sd, Y)
            self.models[T] = (mu, sd, clf)

    def _score(self, obs):
        mu, sd, clf = self.models[obs.n_rounds]
        return clf.predict_proba((dynamics_features(obs) - mu) / sd)[:, 1]

    def save(self, path):
        """Plain numbers in JSON (not a pickle), so loading does not depend on the scikit-learn version."""
        import json
        json.dump({"cfg": self.cfg, "models": {str(T): {"mu": mu.tolist(), "sd": sd.tolist(), "coef": clf.coef_.tolist(),
                                                         "intercept": clf.intercept_.tolist()}
                                               for T, (mu, sd, clf) in self.models.items()}}, open(path, "w"))

    @classmethod
    def load(cls, path):
        import json
        d = json.load(open(path))
        det = cls(d["cfg"])
        for T, m in d["models"].items():
            clf = LogisticRegression()            # rebuilt from its fitted parameters; predict_proba needs only these
            clf.coef_, clf.intercept_ = np.array(m["coef"]), np.array(m["intercept"])
            clf.classes_, clf.n_features_in_ = np.array([0, 1]), len(m["mu"])
            det.models[int(T)] = (np.array(m["mu"]), np.array(m["sd"]), clf)
        return det
