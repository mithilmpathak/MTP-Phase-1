"""Run with:  python tests/test_interaction.py     (no GPU, no network; needs torch)

Method B of notes/RESEARCH_LOG.md: the interaction graph (self-loops, sender + receiver text, edge dynamics flags)
and the InteractionGAT detector.
"""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from detectors.embedder import HashEmbedder
from detectors.interaction import EDGE_FLAGS, InteractionGAT, interaction_graph
from detectors.observable import HIDDEN_FIELDS, Observation, observe
from test_dynamics import R, labels, synthetic, toy, auroc

EMB = HashEmbedder()


def test_graph_has_self_loops_and_both_texts():
    obs = toy()                                            # edges 0->1, 0->2, 1->2; 3 rounds
    g = interaction_graph(obs, EMB, node_dynamics=False)
    src, dst = g.edge_index
    assert {(int(a), int(b)) for a, b in zip(src, dst)} == {(0, 1), (0, 2), (1, 2), (0, 0), (1, 1), (2, 2)}
    U = np.stack([EMB.embed(list(r)) for r in obs.replies], axis=1)          # (N, T, D)
    m = U.mean(1)
    D = m.shape[1]
    for e, (a, b) in enumerate(zip(src, dst)):
        assert np.allclose(g.edge_attr[e, :D], m[a]) and np.allclose(g.edge_attr[e, D:2 * D], m[b])
    assert np.allclose(g.x, m) and g.y is None


def test_edge_flags_by_hand():
    g = interaction_graph(toy(), EMB, node_dynamics=False)
    D = g.x.shape[1]
    flags = {(int(a), int(b)): g.edge_attr[e, 2 * D:] for e, (a, b) in enumerate(g.edge_index.T)}
    f = lambda e, name: flags[e][EDGE_FLAGS.index(name)]
    # final answers: 0 A, 1 A, 2 A -> all agree at t
    assert f((0, 2), "agree_now") == 1 and f((0, 1), "agree_now") == 1
    # 1 adopted 0's answer in round 1; 2 adopted 0's (and 1's) answer A in round 2
    assert f((0, 1), "receiver_adopted") == 1 and f((0, 2), "receiver_adopted") == 1 and f((1, 2), "receiver_adopted") == 1
    # 0 kept its round-0 answer; 1 did not
    assert f((0, 1), "sender_kept") == 1 and f((1, 2), "sender_kept") == 0
    assert f((0, 0), "self_loop") == 1 and f((0, 1), "self_loop") == 0


def test_node_dynamics_option_appends_features():
    a = interaction_graph(toy(), EMB, node_dynamics=False)
    b = interaction_graph(toy(), EMB, node_dynamics=True)
    assert b.x.shape[1] == a.x.shape[1] + 8 and np.allclose(b.x[:, :a.x.shape[1]], a.x)


CFG = {"seed": 0, "node_dynamics": True, "model": {"hidden_dim": 32, "heads": 2, "layers": 2, "dropout": 0.0},
       "train": {"epochs": 30, "lr": 0.003, "weight_decay": 0.0, "batch_size": 16}}


def trained():
    det = InteractionGAT(EMB, CFG)
    tr = synthetic(60, 0)
    det.fit_supervised([observe(r, t) for r in tr for t in range(4)], [labels(r) for r in tr for t in range(4)])
    return det


DET = trained()


def test_learns_on_synthetic_cascades():
    te = synthetic(30, 1)
    s = np.concatenate([DET.score(observe(r, 3)) for r in te]); y = np.concatenate([labels(r) for r in te])
    assert auroc(s, y) > 0.85, auroc(s, y)


def test_scores_follow_relabelled_agents():
    obs = observe(synthetic(1, 4)[0], 2)
    p = np.random.default_rng(0).permutation(obs.n_agents)
    perm = Observation(obs.question, obs.adj[np.ix_(p, p)], tuple(tuple(r[i] for i in p) for r in obs.replies))
    assert np.allclose(DET.score(perm), DET.score(obs)[p], atol=1e-5)


def test_hidden_fields_and_future_rounds_do_not_change_scores():
    rec = synthetic(1, 5)[0]
    tampered = dict(rec)
    for f in HIDDEN_FIELDS:
        tampered[f] = "TAMPERED"
    tampered["communication_data"] = rec["communication_data"][:2] + [[[i, R("Z")] for i, _ in r] for r in rec["communication_data"][2:]]
    assert np.array_equal(DET.score(observe(rec, 1)), DET.score(observe(tampered, 1)))


def test_save_and_load_give_the_same_scores():
    import tempfile, os
    with tempfile.TemporaryDirectory() as d:
        DET.save(os.path.join(d, "b.pth"))
        back = InteractionGAT.load(os.path.join(d, "b.pth"), EMB)
    for r in synthetic(5, 6):
        for t in range(4):
            assert np.allclose(back.score(observe(r, t)), DET.score(observe(r, t)), atol=1e-6)


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t(); print("ok  ", t.__name__)
    print(f"{len(tests)} tests passed")
