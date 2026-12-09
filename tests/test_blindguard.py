"""Run with:  python tests/test_blindguard.py     (no GPU, no network; needs torch)

BlindGuard (detectors/blindguard.py): corruption, neighbour matrix, contrastive loss, training, leak safety.
"""
import asyncio, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from mas.conversation import run_conversation
from mas.data import synthetic_questions
from mas.llm import MockLLM
from mas.plan import build_plan
from detectors.blindguard import BlindGuard, blindguard_loss, corrupt, neighbour_matrix
from detectors.embedder import HashEmbedder
from detectors.observable import HIDDEN_FIELDS, Observation, observe

CFG = {"seed": 0, "model": {"hidden": None, "out": 64, "use_neighbour": True, "use_global": True},
       "train": {"epochs": 10, "lr": 0.001, "weight_decay": 0.0002, "cosine_tmax": 10, "cosine_eta_min": 1e-5,
                 "alpha": 0.8, "corrupt_min": 3, "corrupt_max": 3, "tau": 0.3}}


class TopicEmbedder(HashEmbedder):
    """Test-only stand-in for MiniLM: unit-length vectors, and replies share a common direction plus a small
    text-specific part (real replies in one conversation are ~0.9 cosine-similar). HashEmbedder alone gives
    every distinct text an unrelated random vector, so 'unlike the group' would not exist."""
    def embed(self, texts):
        base = np.random.default_rng(123).standard_normal(self.dim)
        V = base + 0.3 * super().embed(texts)
        return (V / np.linalg.norm(V, axis=1, keepdims=True)).astype(np.float32)


def records(attackers, n, seed):
    out = []
    for spec in build_plan(synthetic_questions(40), attackers=attackers, densities=(0.4, 0.8), cell_size=n, seed=seed):
        r = dict(spec); r["communication_data"] = asyncio.run(run_conversation(spec, MockLLM(), rounds=3)); out.append(r)
    return out


CLEAN = records((0,), 10, 0)                              # 20 attack-free conversations
ATTACKED = records((2,), 2, 1)
TRAINED = BlindGuard(TopicEmbedder(), CFG)
TRAINED.fit_unsupervised([observe(r, t) for r in CLEAN for t in range(4)])


def test_corruption_has_the_stated_norm_and_random_directions():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((5, 384))
    xc = corrupt(x, 0.8, rng)
    # ||x~ - x|| = alpha * ||x|| for every row (directional noise of fixed relative size)
    assert np.allclose(np.linalg.norm(xc - x, axis=1), 0.8 * np.linalg.norm(x, axis=1))
    d = (xc - x) / np.linalg.norm(xc - x, axis=1, keepdims=True)
    assert np.abs(d @ d.T - np.eye(5)).max() < 0.3          # directions of different rows are unrelated


def test_neighbour_matrix_averages_the_senders():
    adj = np.array([[0, 1, 1], [0, 0, 1], [0, 0, 0]])      # 0 -> 1, 0 -> 2, 1 -> 2
    A = neighbour_matrix(adj)
    assert np.allclose(A, [[0, 0, 0], [1, 0, 0], [0.5, 0.5, 0]])   # agent 0 hears nobody; 2 averages 0 and 1


def test_loss_prefers_separated_classes():
    labels = torch.tensor([0, 0, 0, 1, 1, 1])
    good = torch.tensor([[1., 0], [1, 0.1], [1, -0.1], [-1, 0], [-1, 0.1], [-1, -0.1]])
    bad = good[[0, 3, 1, 4, 2, 5]]                           # same points, labels now mixed across clusters
    assert blindguard_loss(good, labels, 0.3) < blindguard_loss(bad, labels, 0.3)


def test_loss_matches_the_paper_formula_by_hand():
    # 3 agents, labels [0, 0, 1], tau = 1. z chosen so the cosines are s01 = 1, s02 = s12 = 0.
    z = torch.tensor([[1., 0], [1, 0], [0, 1]])
    y = torch.tensor([0, 0, 1])
    # anchors 0 and 1: one positive (cos 1), one negative (cos 0): -log(e / (e + 1)); anchor 2 has no positive
    want = -np.log(np.e / (np.e + 1))
    assert abs(blindguard_loss(z, y, 1.0).item() - want) < 1e-6


def test_training_loss_decreases_and_does_not_collapse():
    h = TRAINED.history
    assert np.mean(h[-3:]) < np.mean(h[:3]), h
    # collapse (all z equal) gives every term -log(1 / (1 + #negatives)); the final loss must be clearly below it.
    # Margin 0.1 set from observation: on this mock data the loss falls slowly (1.51 -> 1.33 in 10 epochs);
    # on real D3 it falls 1.48 -> 1.08. The old standard-SupCon version stayed exactly AT the collapse value.
    collapse = (5 * np.log(1 + 3) + 3 * np.log(1 + 5)) / 8      # 8 agents, 3 corrupted
    assert h[-1] < collapse - 0.1, (h[-1], collapse)


def test_learns_the_pretext_task_on_unseen_clean_graphs():
    # after training, a freshly corrupted agent should usually get the highest score in its conversation
    rng, hits, emb = np.random.default_rng(5), 0, TopicEmbedder()
    held_out = records((0,), 10, 9)
    for r in held_out:
        obs = observe(r, 1)
        X = emb.embed(list(obs.replies[-1]))
        k = int(rng.integers(len(X)))
        X[k] = corrupt(X[k:k + 1], 0.8, rng)[0]
        hits += int(np.argmax(TRAINED.score_features(X, neighbour_matrix(obs.adj))) == k)
    assert hits >= 0.7 * len(held_out), hits


def test_scores_follow_the_agents_when_they_are_relabelled():
    obs = observe(ATTACKED[0], 2)
    p = np.random.default_rng(0).permutation(obs.n_agents)
    perm = Observation(obs.question, obs.adj[np.ix_(p, p)], tuple(tuple(rnd[i] for i in p) for rnd in obs.replies))
    assert np.allclose(TRAINED.score(perm), TRAINED.score(obs)[p], atol=1e-5)


def test_hidden_fields_and_future_rounds_do_not_change_scores():
    rec = ATTACKED[1]
    tampered = dict(rec)
    for f in HIDDEN_FIELDS:
        tampered[f] = "TAMPERED"
    tampered["communication_data"] = rec["communication_data"][:2] + [
        [[i, "completely different text " * 5] for i, _ in rnd] for rnd in rec["communication_data"][2:]]
    assert np.array_equal(TRAINED.score(observe(rec, 1)), TRAINED.score(observe(tampered, 1)))


def test_is_unsupervised_only():
    try:
        BlindGuard(TopicEmbedder(), CFG).fit_supervised([observe(CLEAN[0])], [np.zeros(8)])
    except NotImplementedError:
        return
    raise AssertionError("BlindGuard must refuse labels")


def test_ablation_without_neighbour_and_global_runs():
    cfg = {**CFG, "model": {**CFG["model"], "use_neighbour": False, "use_global": False},
           "train": {**CFG["train"], "epochs": 2}}
    d = BlindGuard(TopicEmbedder(), cfg)
    d.fit_unsupervised([observe(r, 0) for r in CLEAN[:4]])
    assert d.score(observe(ATTACKED[0], 0)).shape == (8,)


def test_save_and_load_give_identical_scores():
    import tempfile, os
    path = os.path.join(tempfile.mkdtemp(), "bg.pth")
    TRAINED.save(path)
    other = BlindGuard(TopicEmbedder(), CFG); other.load(path)
    obs = observe(ATTACKED[0], 3)
    assert np.allclose(other.score(obs), TRAINED.score(obs))


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t(); print("ok  ", t.__name__)
    print(f"{len(tests)} tests passed")
