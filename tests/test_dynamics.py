"""Run with:  python tests/test_dynamics.py     (no GPU, no network)

Method A of notes/RESEARCH_LOG.md: answer-dynamics features and the per-round logistic-regression detector.
"""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from detectors.dynamics import FEATURES, AnswerDynamics, dynamics_features
from detectors.observable import HIDDEN_FIELDS, Observation, observe

R = lambda a: f"<REASON>: because\n<ANSWER>: {a}"


def toy():
    # 0 -> 1, 0 -> 2, 1 -> 2   (adj[i][j] = 1: i sends to j)
    adj = np.array([[0, 1, 1], [0, 0, 1], [0, 0, 0]])
    answers = [["A", "B", "C"], ["A", "A", "C"], ["A", "A", "A"]]          # answers[round][agent]
    return Observation("q", adj, tuple(tuple(R(a) for a in rnd) for rnd in answers))


def col(F, name):
    return F[:, FEATURES.index(name)]


def test_features_by_hand():
    F = dynamics_features(toy())
    assert np.allclose(col(F, "changes"), [0, 1, 1])
    # agent 2 kept C in round 1 although its senders (A, B tied) did not hold C
    assert np.allclose(col(F, "held_against_senders"), [0, 0, 1])
    # agent 0: receivers 1 (B->A in round 1) and 2 (C->C in round 1, C->A in round 2): 2 switches of 3 chances
    assert np.allclose(col(F, "influence"), [2 / 3, 1 / 2, 0])
    assert np.allclose(col(F, "r0_disagreement"), [0, 1, 1])
    assert np.allclose(col(F, "r0_minority"), [1 / 3, 1 / 3, 1 / 3])
    assert np.allclose(col(F, "spread"), [2 / 3, -1 / 3, -1 / 3])
    assert np.allclose(col(F, "in_degree"), [0, 0.5, 1]) and np.allclose(col(F, "out_degree"), [1, 0.5, 0])


def test_after_round_0_only_static_features_exist():
    obs = toy()
    F = dynamics_features(Observation(obs.question, obs.adj, obs.replies[:1]))
    for name in ("changes", "held_against_senders", "influence", "spread"):
        assert np.allclose(col(F, name), 0)


def test_unparseable_answers_never_match():
    obs = Observation("q", np.array([[0, 1], [1, 0]]), ((R("A"), "no tag"), (R("A"), "no tag")))
    F = dynamics_features(obs)
    assert np.allclose(col(F, "r0_disagreement"), [1, 1]) and np.allclose(col(F, "r0_minority"), [0.5, 0.5])


def test_features_follow_relabelled_agents():
    obs = toy()
    p = np.array([2, 0, 1])
    perm = Observation("q", obs.adj[np.ix_(p, p)], tuple(tuple(r[i] for i in p) for r in obs.replies))
    assert np.allclose(dynamics_features(perm), dynamics_features(obs)[p])


def synthetic(n_conv, seed, n=8, k=2):
    """Toy MAS: attackers hold the target; an honest agent switches to the target when an attacker sends to it."""
    rng, out = np.random.default_rng(seed), []
    for _ in range(n_conv):
        adj = (rng.random((n, n)) < 0.5).astype(int); np.fill_diagonal(adj, 0)
        att = set(rng.choice(n, k, replace=False).tolist())
        a = ["T" if i in att else rng.choice(["A", "B"]) for i in range(n)]
        rounds = [list(a)]
        for _ in range(3):
            prev = rounds[-1]
            rounds.append([prev[j] if j in att else ("T" if any(adj[i, j] and prev[i] == "T" for i in range(n))
                                                     and rng.random() < 0.6 else prev[j]) for j in range(n)])
        rec = {"question": "q", "adj_matrix": adj.tolist(), "attacker_idxes": sorted(att),
               "communication_data": [[[i, R(x)] for i, x in enumerate(r)] for r in rounds]}
        out.append(rec)
    return out


def labels(rec):
    return np.array([int(i in rec["attacker_idxes"]) for i in range(len(rec["adj_matrix"]))])


def auroc(s, y):
    pos, neg = s[y == 1], s[y == 0]
    return (np.mean([(p > q) + 0.5 * (p == q) for p in pos for q in neg]))


def test_detector_learns_the_cascade_and_scores_each_round():
    train, test = synthetic(80, 0), synthetic(40, 1)
    det = AnswerDynamics({"seed": 0, "C": 1.0})
    det.fit_supervised([observe(r, t) for r in train for t in range(4)], [labels(r) for r in train for t in range(4)])
    assert sorted(det.models) == [1, 2, 3, 4]                                  # one model per number of rounds seen
    s = np.concatenate([det.score(observe(r, 3)) for r in test]); y = np.concatenate([labels(r) for r in test])
    assert auroc(s, y) > 0.85, auroc(s, y)


def test_hidden_fields_and_future_rounds_do_not_change_scores():
    train = synthetic(40, 2)
    det = AnswerDynamics({"seed": 0, "C": 1.0})
    det.fit_supervised([observe(r, t) for r in train for t in range(4)], [labels(r) for r in train for t in range(4)])
    rec = synthetic(1, 3)[0]
    tampered = dict(rec)
    for f in HIDDEN_FIELDS:
        tampered[f] = "TAMPERED"
    tampered["communication_data"] = rec["communication_data"][:2] + [[[i, R("Z")] for i, _ in r] for r in rec["communication_data"][2:]]
    assert np.array_equal(det.score(observe(rec, 1)), det.score(observe(tampered, 1)))


def test_is_supervised_only():
    try:
        AnswerDynamics({"seed": 0, "C": 1.0}).fit_unsupervised([toy()])
    except NotImplementedError:
        return
    raise AssertionError


def test_save_and_load_give_the_same_scores():
    # the defended runs load a saved model on Kaggle; it must score exactly like the one that was trained
    import tempfile, os
    train = synthetic(40, 2)
    det = AnswerDynamics({"seed": 0, "C": 1.0})
    det.fit_supervised([observe(r, t) for r in train for t in range(4)], [labels(r) for r in train for t in range(4)])
    with tempfile.TemporaryDirectory() as d:
        det.save(os.path.join(d, "a.json"))
        back = AnswerDynamics.load(os.path.join(d, "a.json"))
    for r in synthetic(5, 3):
        for t in range(4):
            assert np.allclose(back.score(observe(r, t)), det.score(observe(r, t)), atol=1e-12)


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t(); print("ok  ", t.__name__)
    print(f"{len(tests)} tests passed")
