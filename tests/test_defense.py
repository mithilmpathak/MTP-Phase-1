"""Run with:  python tests/test_defense.py     (no GPU, no network; needs torch)

The defended loop: reusing round 0 (paired design, PLAN L9), flag stickiness, pruning, the per-round detection hook,
and G-Safeguard behind the Detector interface.
"""
import asyncio, os, pathlib, sys, tempfile
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import yaml
from mas.conversation import run_conversation
from mas.data import synthetic_questions
from mas.llm import MockLLM
from mas.plan import build_plan
from detectors.base import Detector
from detectors.defense import make_round_hook, make_selector
from detectors.embedder import HashEmbedder
from detectors.features import graph_from_record
from detectors.gat import MyGAT
from detectors.gsafeguard import GSafeguard
from detectors.observable import HIDDEN_FIELDS, observe
from detectors.trainer import collate

SPECS = build_plan(synthetic_questions(20), attackers=(2,), densities=(0.8,), cell_size=4, seed=3)


def run(spec, **kw):
    return asyncio.run(run_conversation(spec, MockLLM(), rounds=3, attacker_format="matched", **kw))


def test_reusing_round_0_reproduces_the_original_run():
    for spec in SPECS:
        full = run(spec)
        again = run(spec, r0=full[0])
        assert again == full                     # same memories -> same later rounds (MockLLM is deterministic)


def test_reused_round_0_is_not_regenerated():
    spec = SPECS[0]
    fake_r0 = [[i, f"<REASON>: injected {i}\n<ANSWER>: B"] for i in range(8)]
    llm = MockLLM()
    data = asyncio.run(run_conversation(spec, llm, rounds=3, attacker_format="matched", r0=fake_r0))
    assert data[0] == fake_r0
    assert llm.stats["calls"] == 8 * 3           # only rounds 1-3 called the model


def test_flags_are_sticky_by_default_and_reset_when_not():
    import mas.conversation as C
    spec = SPECS[1]
    normal = next(j for j in range(8) if j not in spec["attacker_idxes"] and j not in (1, 2))
    plan = {0: [1], 1: [2], 2: [], 3: []}            # what the detector flags after each round
    orig = C.views_text
    for sticky, want in ((True, [{1}, {1, 2}, {1, 2}]), (False, [{1}, {2}, set()])):
        rounds_done, hidden_seen = [], []

        def spy(adj, j, agents, hidden=frozenset()):
            if j == normal:
                hidden_seen.append(set(hidden))
            return orig(adj, j, agents, hidden)

        async def hook(t, data):
            rounds_done.append(t)
            return plan[t]
        C.views_text = spy
        try:
            asyncio.run(run_conversation(spec, MockLLM(), rounds=3, defended=True, on_round_end=hook,
                                         attacker_format="matched", sticky_flags=sticky))
        finally:
            C.views_text = orig
        assert hidden_seen == want, (sticky, hidden_seen)


def test_prune_both_also_cuts_what_a_flagged_agent_reads():
    import mas.conversation as C
    spec = SPECS[2]
    normal = next(j for j in range(8) if j not in spec["attacker_idxes"])
    seen, orig = {}, C.views_text

    def spy(adj, j, agents, hidden=frozenset()):
        seen[j] = set(hidden)
        return orig(adj, j, agents, hidden)

    async def hook(t, data):
        return [normal]
    C.views_text = spy
    try:
        asyncio.run(run_conversation(spec, MockLLM(), rounds=1, defended=True, on_round_end=hook,
                                     attacker_format="matched", prune="out"))
        senders = set(np.nonzero(np.array(spec["adj_matrix"])[:, normal])[0])
        assert seen[normal] == {normal}                            # 'out': it still reads everyone else
        asyncio.run(run_conversation(spec, MockLLM(), rounds=1, defended=True, on_round_end=hook,
                                     attacker_format="matched", prune="both"))
        assert senders <= seen[normal]                            # 'both': all its senders are hidden from it
    finally:
        C.views_text = orig


class Spy(Detector):
    def __init__(self):
        self.rounds_seen = []

    def _score(self, obs):
        self.rounds_seen.append(obs.n_rounds)
        return np.arange(obs.n_agents, dtype=float)               # agent 7 most suspicious, then 6, ...


def test_hook_observes_only_rounds_so_far_and_logs_flags():
    spec, det, log = SPECS[3], Spy(), []
    hook = make_round_hook(spec, det, make_selector({"kind": "topk", "k": 2}), log)
    asyncio.run(run_conversation(spec, MockLLM(), rounds=3, defended=True, on_round_end=hook, attacker_format="matched"))
    assert det.rounds_seen == [1, 2, 3, 4]                         # after R0 the detector saw 1 round, ...
    assert [e["flagged"] for e in log] == [[6, 7]] * 4 and [e["round"] for e in log] == [0, 1, 2, 3]
    assert all(len(e["scores"]) == 8 for e in log)


def test_selectors():
    s = np.array([0.1, 0.9, 0.6, 0.4])
    assert make_selector({"kind": "topk", "k": 2})(s, 0) == [1, 2]
    assert make_selector({"kind": "threshold", "tau": 0.5})(s, 0) == [1, 2]
    per_round = make_selector({"kind": "threshold", "tau_per_round": {"0": 0.7, "1": 0.3}})
    assert per_round(s, 0) == [1] and per_round(s, 1) == [1, 2, 3]


def _tiny_gsafeguard(tmp):
    cfg = {"seed": 0, "model": {"hidden_dim": 16, "heads": 2, "layers": 2, "dropout": 0.0}, "output_dir": tmp}
    torch.manual_seed(0)
    model = MyGAT(384, 16, 1, heads=2, edge_dim=384, num_layers=2, dropout=0.0)
    torch.save(model.state_dict(), os.path.join(tmp, "best.pth"))
    path = os.path.join(tmp, "cfg.yaml"); yaml.safe_dump(cfg, open(path, "w"))
    return GSafeguard(HashEmbedder(), path, mode="repo"), model


def test_gsafeguard_wrapper_matches_the_training_path_and_does_not_leak():
    tmp = tempfile.mkdtemp()
    det, model = _tiny_gsafeguard(tmp)
    spec = dict(SPECS[0]); spec["communication_data"] = run(SPECS[0])
    # same numbers as the training/eval path (graph_from_record -> collate -> model -> sigmoid)
    x, y, ei, ea = collate([graph_from_record(spec, HashEmbedder(), "repo", upto=1)])
    model.eval()
    with torch.no_grad():
        want = torch.sigmoid(model(x, ei, ea)).view(-1).numpy()
    assert np.allclose(det.score(observe(spec, 1)), want, atol=1e-6)
    tampered = dict(spec)
    for f in HIDDEN_FIELDS:
        tampered[f] = "TAMPERED"
    tampered["communication_data"] = spec["communication_data"][:2] + [[[i, "other text"] for i, _ in r] for r in spec["communication_data"][2:]]
    assert np.array_equal(det.score(observe(spec, 1)), det.score(observe(tampered, 1)))
    try:
        det.fit_unsupervised([observe(spec)])
    except NotImplementedError:
        pass
    else:
        raise AssertionError("G-Safeguard must refuse unsupervised training")


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t(); print("ok  ", t.__name__)
    print(f"{len(tests)} tests passed")
