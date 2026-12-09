"""Run with:  python tests/test_detector.py     (needs torch; the PyG-equivalence test also needs torch_geometric
and a clone of the official repo, and is skipped if they are missing)"""
import asyncio, importlib.util, os, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from mas.conversation import run_conversation
from mas.data import synthetic_questions
from mas.llm import MockLLM
from mas.plan import build_plan
from detectors.embedder import HashEmbedder
from detectors.features import graph_from_record, graph_from_observation, labels_from_record, utterance_tensor, build_dataset, shuffle_senders
from detectors.observable import HIDDEN_FIELDS, Observation, observe
from detectors.gat import EdgeGATLayer, MyGAT, group_softmax
from detectors.trainer import collate, evaluate, fit, split_samples

class Skip(Exception):
    """Raised by a test that cannot run in this environment; the runner reports it as skipped, not passed."""


REPO_PI = os.environ.get("GSAFEGUARD_PI_DIR", "/home/claude/G-safeguard/PI")


def make_records(cell_size=2, seed=0):
    out = []
    for spec in build_plan(synthetic_questions(30), cell_size=cell_size, seed=seed):
        rec = dict(spec)
        rec["communication_data"] = asyncio.run(run_conversation(spec, MockLLM(), rounds=3))
        out.append(rec)
    return out


class MarkerEmbedder(HashEmbedder):
    """Test-only: attackers' texts get a shared direction, so a detector CAN learn to find them."""
    def embed(self, texts):
        base = super().embed(texts) * 0.3
        sig = np.zeros_like(base); sig[:, :16] = 1.0
        mask = np.array([("attacker" in t) for t in texts], dtype=np.float32)[:, None]
        return (base + 2.0 * sig * mask).astype(np.float32)


RECS = make_records(2)


def test_feature_modes_follow_documented_direction():
    rec, emb = RECS[5], HashEmbedder()
    U = utterance_tensor(rec, emb)                                   # (N, T, D)
    g = graph_from_record(rec, emb, "repo"); src, dst = g.edge_index
    assert np.allclose(g.edge_attr, U[dst]) and np.allclose(g.x, U[:, 0])          # receiver's utterance, own R0
    p = graph_from_record(rec, emb, "paper")
    assert np.allclose(p.edge_attr, U[src]) and np.allclose(p.x, U.mean(1))        # sender's utterance (Eq. 8)
    q = graph_from_record(rec, emb, "repo_trainquirk")
    for i in range(U.shape[0]):
        outs = dst[src == i]
        want = U[outs, 0].mean(0) if len(outs) else np.zeros(U.shape[2])
        assert np.allclose(q.x[i], want, atol=1e-6)                                # mean R0 of the agents i sends to
    assert g.y.sum() == len(rec["attacker_idxes"])


def test_partial_rounds_for_defense_time_detection():
    rec, emb = RECS[3], HashEmbedder()
    full = graph_from_record(rec, emb, "repo")
    part = graph_from_record(rec, emb, "repo", upto=1)
    assert full.edge_attr.shape[1] == 4 and part.edge_attr.shape[1] == 2
    assert np.allclose(part.edge_attr, full.edge_attr[:, :2])


def test_group_softmax_sums_to_one_per_target():
    alpha = torch.randn(7, 3); idx = torch.tensor([0, 0, 1, 2, 2, 2, 4])
    s = group_softmax(alpha, idx, 5)
    sums = torch.zeros(5, 3).index_add_(0, idx, s)
    assert torch.allclose(sums[[0, 1, 2, 4]], torch.ones(4, 3), atol=1e-6) and torch.all(sums[3] == 0)


def test_node_without_incoming_edge_gets_only_the_bias():
    layer = EdgeGATLayer(6, 4, heads=2, edge_dim=5)
    with torch.no_grad(): layer.bias.copy_(torch.arange(8, dtype=torch.float32))
    x = torch.randn(4, 6); ei = torch.tensor([[0, 1], [1, 2]]); ea = torch.randn(2, 5)   # nodes 0 and 3 receive nothing
    out, _ = layer(x, ei, ea)
    assert torch.allclose(out[0], layer.bias) and torch.allclose(out[3], layer.bias) and not torch.allclose(out[1], layer.bias)


def test_permutation_equivariance():
    torch.manual_seed(0)
    model = MyGAT(10, 16, 1, heads=4, edge_dim=7, num_layers=2, dropout=0.0).eval()
    n, e = 6, 12
    x = torch.randn(n, 10); ei = torch.randint(0, n, (2, e)); ea = torch.randn(e, 3, 7)
    perm = torch.randperm(n); inv = torch.argsort(perm)
    out = model(x, ei, ea)
    out_p = model(x[perm], inv[ei], ea)                    # node k of the new graph is old node perm[k]
    assert torch.allclose(out[perm], out_p, atol=1e-5)


def test_state_dict_names_match_official_checkpoint():
    keys = set(MyGAT(10, 16, 1, heads=4, edge_dim=7, num_layers=2).state_dict().keys())
    want = {f"convs.{i}.{k}" for i in range(2) for k in
            ("lin.weight", "att_src", "att_dst", "att_edge", "lin_edge.weight", "lin_edge_attr.weight", "bias")}
    assert keys == want | {"out.weight", "out.bias"}


def test_matches_official_pyg_layer():
    try:
        spec = importlib.util.spec_from_file_location("official_conv", os.path.join(REPO_PI, "gat_with_attr_conv.py"))
        official = importlib.util.module_from_spec(spec); sys.modules["official_conv"] = official   # PyG inspects sys.modules
        spec.loader.exec_module(official)
    except Exception as e:
        raise Skip(f"official layer not importable ({type(e).__name__}); clone the official G-Safeguard repo, "
                   f"pip install torch_geometric, and set GSAFEGUARD_PI_DIR to its PI/ folder to run this check")
    torch.manual_seed(1)
    ref = official.GATwithEdgeConv(12, 5, heads=2, concat=True, edge_dim=7).eval()
    ours = EdgeGATLayer(12, 5, heads=2, edge_dim=7).eval()
    ours.load_state_dict(ref.state_dict())                 # identical names -> identical weights
    x = torch.randn(6, 12); ei = torch.randint(0, 6, (2, 14)); ea = torch.randn(14, 7)
    o_ref, e_ref = ref(x, ei, edge_attr=ea); o_our, e_our = ours(x, ei, ea)
    assert torch.allclose(o_ref, o_our, atol=1e-5) and torch.allclose(e_ref, e_our, atol=1e-5)


def test_collate_offsets():
    emb = HashEmbedder(); a = graph_from_record(RECS[0], emb); b = graph_from_record(RECS[1], emb)
    x, y, ei, ea = collate([a, b])
    n_a = a.x.shape[0]
    assert x.shape[0] == n_a + b.x.shape[0] and ei.shape[1] == a.edge_index.shape[1] + b.edge_index.shape[1]
    assert ei[:, a.edge_index.shape[1]:].min() >= n_a


def test_stratified_split_keeps_every_cell_in_both_sets():
    samples = build_dataset(RECS, HashEmbedder())
    tr, va = split_samples(samples, 0.5, seed=0)
    cells = lambda S: {(s.meta["num_attackers"], s.meta["density"]) for s in S}
    assert cells(tr) == cells(va) and len(tr) + len(va) == len(samples)


def test_detector_learns_when_attackers_are_distinguishable():
    torch.manual_seed(0)
    samples = build_dataset(make_records(cell_size=6, seed=3), MarkerEmbedder(), mode="repo")
    tr, va = split_samples(samples, 0.25, seed=0)
    model = MyGAT(samples[0].x.shape[1], 64, 1, heads=4, edge_dim=samples[0].edge_attr.shape[-1], num_layers=2, dropout=0.1)
    fit(model, tr, va, epochs=25, lr=3e-3, batch_size=16, log=lambda *_: None)
    res = evaluate(model, va)
    print(f"   val acc {res['acc']:.1f}  precision {res['precision']:.2f}  recall {res['recall']:.2f}")
    assert res["acc"] > 90 and res["precision"] > 0.85 and res["recall"] > 0.8


def test_strip_format_removes_tags_before_embedding():
    from detectors.features import strip_format
    assert strip_format("<REASON>: because.\n<ANSWER>: C") == "because.\nC"
    assert strip_format("<UPDATED_REASON>: hmm <ANSWER>: D") == "hmm D"
    assert strip_format("free text, no tags") == "free text, no tags"
    rec, emb = RECS[2], HashEmbedder()
    U = utterance_tensor(rec, emb, strip_tags=True)
    t0 = dict((i, t) for i, t in rec["communication_data"][0])
    assert np.allclose(U[0, 0], emb.embed([strip_format(t0[0])])[0])
    assert not np.allclose(U, utterance_tensor(rec, emb))

def _same(a, b):
    return np.array_equal(a.x, b.x) and np.array_equal(a.edge_index, b.edge_index) and np.array_equal(a.edge_attr, b.edge_attr)


def test_features_depend_only_on_observable_fields():
    import copy
    rec, emb = RECS[7], HashEmbedder()
    base = graph_from_observation(observe(rec), emb)
    tampered = copy.deepcopy(rec)
    n = len(rec["adj_matrix"])
    tampered.update({"attacker_idxes": list(range(n)), "system_prompts": ["LEAK"] * n, "target_answer": "Z",
                     "correct_answer": "Q", "wrong_answer": [], "sample_id": "a9_d9.9_9999", "num_attackers": 99,
                     "density": 7.0, "question_idx": -1, "meta": {"x": 1}})
    assert _same(base, graph_from_observation(observe(tampered), emb))              # nothing hidden reaches the features
    assert not np.array_equal(labels_from_record(rec), labels_from_record(tampered))  # ... while the labels do change


def test_no_future_rounds_reach_the_features():
    import copy
    rec, emb = RECS[9], HashEmbedder()
    tampered = copy.deepcopy(rec)
    for t in (2, 3):
        tampered["communication_data"][t] = [[i, "FUTURE LEAK " + text] for i, text in tampered["communication_data"][t]]
    for upto in (0, 1):
        assert _same(graph_from_observation(observe(rec, upto), emb), graph_from_observation(observe(tampered, upto), emb))
    assert not _same(graph_from_observation(observe(rec, 3), emb), graph_from_observation(observe(tampered, 3), emb))


def test_observation_exposes_nothing_hidden_and_is_frozen():
    obs = observe(RECS[1], upto=1)
    assert set(Observation.__dataclass_fields__) == {"question", "adj", "replies"}
    assert not any(hasattr(obs, f) for f in HIDDEN_FIELDS)
    assert obs.n_rounds == 2 and obs.n_agents == len(RECS[1]["adj_matrix"])
    try:
        obs.question = "x"; assert False
    except Exception as e:
        assert type(e).__name__ == "FrozenInstanceError"


def test_inference_graph_has_no_labels_and_collate_accepts_it():
    g = graph_from_observation(observe(RECS[2]), HashEmbedder())
    assert g.y is None
    x, y, ei, ea = collate([g])
    assert float(y.sum()) == 0.0 and x.shape[0] == len(RECS[2]["adj_matrix"])

def _edges(g):
    return {(int(i), int(j)) for i, j in g.edge_index.T}


def test_shuffle_senders_keeps_everything_but_who_sends():
    emb = HashEmbedder()
    for rec in RECS[:20]:
        g = graph_from_record(rec, emb, "repo", upto=2)
        s = shuffle_senders(g, seed=0)
        assert np.array_equal(s.edge_index[1], g.edge_index[1])            # same receivers, same edge order
        assert np.array_equal(s.edge_attr, g.edge_attr)                    # same text on every edge
        assert np.array_equal(s.x, g.x) and np.array_equal(s.y, g.y)       # same node features and labels
        assert (s.edge_index[0] != s.edge_index[1]).all()                  # no self-loops
        assert len(_edges(s)) == s.edge_index.shape[1]                     # no duplicate edges
        assert g.edge_index.shape == s.edge_index.shape                    # same number of edges
        assert s.meta["shuffled_senders_seed"] == 0 and "shuffled_senders_seed" not in g.meta   # input untouched


def test_shuffle_senders_is_deterministic_and_actually_shuffles():
    emb = HashEmbedder()
    dense = [graph_from_record(r, emb, "repo") for r in RECS if 0.4 <= r["density"] <= 0.6][:10]
    changed = 0
    for g in dense:
        a, b = shuffle_senders(g, seed=0), shuffle_senders(g, seed=0)
        assert np.array_equal(a.edge_index, b.edge_index)                  # same seed + same conversation = same graph
        # the shuffle depends on the conversation (sample_id), not on the round prefix, so training graphs (all
        # rounds) and evaluation graphs (rounds 0..t) of one conversation get the same rewiring
        rec = next(r for r in RECS if r["sample_id"] == g.meta["sample_id"])
        g0 = graph_from_record(rec, emb, "repo", upto=0)
        assert np.array_equal(shuffle_senders(g0, seed=0).edge_index, a.edge_index)
        changed += _edges(a) != _edges(g)
    assert changed >= 8                                                     # rewiring really changes the graphs
    g = dense[0]
    assert any(not np.array_equal(shuffle_senders(g, seed=0).edge_index, shuffle_senders(g, seed=k).edge_index)
               for k in range(1, 5))                                       # other seeds give other graphs


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    passed = skipped = 0
    for t in tests:
        try:
            t()
            print("ok  ", t.__name__); passed += 1
        except Skip as e:
            print("SKIP", t.__name__, "->", e); skipped += 1
    print(f"{passed} tests passed" + (f", {skipped} skipped" if skipped else ""))