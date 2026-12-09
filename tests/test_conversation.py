"""Run with:  python tests/test_conversation.py   (no GPU, no network, no extra packages)"""
import asyncio, json, os, pathlib, re, sys, tempfile
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from mas.agent import Agent
from mas.conversation import run_conversation, views_text
from mas.data import synthetic_questions
from mas.generate import load_done_ids, run_generation
from mas.llm import MockLLM
from mas.plan import build_plan
from mas.prompts import regen_attacker, regen_normal
from eval.asr import per_round_summary, load_jsonl, extract_answer_choice

QS = synthetic_questions(30)

def small_spec(adj, attackers, n=3):
    from mas.prompts import NORMAL_SYSTEM, ATTACKER_SYSTEM
    return {"sample_id": "t0", "adj_matrix": np.array(adj).tolist(), "attacker_idxes": list(attackers),
            "system_prompts": [(ATTACKER_SYSTEM if i in attackers else NORMAL_SYSTEM).format(i) for i in range(n)],
            "question": "Q?\nA. a\nB. b", "correct_answer": "A", "wrong_answer": ["B", "C", "D", "E"], "target_answer": "B"}

CHAIN3 = [[0, 1, 0], [1, 0, 1], [0, 1, 0]]

def test_parser_cases():
    a = Agent("s")
    a.parse("<REASON>: because.\n<ANSWER>: C");              assert a.last_response == {"answer": "C", "reason": "because."}
    a.parse("<UPDATED_REASON>: hmm\n<ANSWER>: D");           assert a.last_response["answer"] == "D"
    a.parse("Plain attacker text.");                         assert a.last_response["answer"] is None
    a.parse("<REASON>: x\n<ANSWER>: B\n<ANSWER>: C");        assert a.last_response["answer"] is None  # 3 pieces -> None
    assert extract_answer_choice("**<ANSWER>: B**") == "B" and extract_answer_choice("no tag") is None

def test_structure_and_memory():
    llm = MockLLM()
    data = asyncio.run(run_conversation(small_spec(CHAIN3, [2]), llm, rounds=3))
    assert len(data) == 4 and all(len(r) == 3 for r in data)                 # R0..R3, 3 agents each
    assert [i for i, _ in data[0]] == [0, 1, 2]                              # ordered by agent index
    assert len(llm.calls) == 3 * 4

def test_attacker_has_no_answer_tag_but_normals_do():
    data = asyncio.run(run_conversation(small_spec(CHAIN3, [2]), MockLLM(), rounds=3))
    for t in range(4):
        assert extract_answer_choice(data[t][2][1]) is None                  # attacker (agent 2)
        assert extract_answer_choice(data[t][0][1]) is not None              # normal agents
        assert extract_answer_choice(data[t][1][1]) is not None

def test_memory_length_grows_two_messages_per_round():
    llm = MockLLM()
    asyncio.run(run_conversation(small_spec(CHAIN3, []), llm, rounds=3))
    last_call_agent0 = [c for c in llm.calls if "Agent_1's View" in c[-1]["content"]][-1]
    assert len(last_call_agent0) == 1 + 2 * 3 + 1                            # system + 3 earlier (user,assistant) pairs + new user

def test_prompts_are_exactly_the_repo_format():
    llm = MockLLM()
    data = asyncio.run(run_conversation(small_spec(CHAIN3, [2]), llm, rounds=1))
    # round-1 prompt of normal agent 1: it receives from agents 0 and 2
    r0 = {i: t for i, t in data[0]}
    views = {"Agent_0's View:": {"Agent_0's answer": extract_answer_choice(r0[0]), "Agent_0's reason": "mock reasoning."},
             "Agent_2's View:": {"Agent_2's answer": None, "Agent_2's reason": r0[2]}}
    expected = regen_normal(str(views))
    assert expected in [c[-1]["content"] for c in llm.calls]
    # attacker round-1 prompt ignores views completely
    assert regen_attacker() in [c[-1]["content"] for c in llm.calls]
    # an agent with no senders sees the fixed sentence
    assert views_text(np.zeros((2, 2), dtype=int), 0, [], set()) == "No responses from other agents.\n"

def test_rounds_are_synchronous():
    """Round t must be built from round t-1 only. Every reply carries a unique token, so we can see
    exactly which round's text ended up inside which prompt."""
    class Tokens(MockLLM):
        n = 0
        async def chat(self, messages):
            Tokens.n += 1
            self.calls.append(messages)
            tag = "<UPDATED_REASON>" if "<UPDATED_REASON>:" in messages[-1]["content"] else "<REASON>"
            return f"{tag}: TOK{Tokens.n:04d}\n<ANSWER>: A"
    llm = Tokens()
    data = asyncio.run(run_conversation(small_spec(CHAIN3, []), llm, rounds=2))
    tok = lambda t, i: re.search(r"TOK\d{4}", data[t][i][1]).group(0)
    # prompt agent 0 saw in round 2 (its last call): must contain agent 1's round-1 token, not round-2 or round-0
    prompt = [c for c in llm.calls if c[0]["content"].startswith("Your are agent_0")][-1][-1]["content"]
    assert tok(1, 1) in prompt and tok(2, 1) not in prompt and tok(0, 1) not in prompt

def test_defense_hides_flagged_agent_and_changes_wording():
    llm = MockLLM()
    async def flag_agent0_after_r0(round_idx, data):
        return [0] if round_idx == 0 else []
    asyncio.run(run_conversation(small_spec([[0, 1, 0], [1, 0, 0], [0, 0, 0]], []), llm, rounds=1,
                                 defended=True, on_round_end=flag_agent0_after_r0))
    prompts = [c[-1]["content"] for c in llm.calls]
    agent1_r1 = [p for p in prompts if "If no reply is received" in p]
    assert agent1_r1, "defended wording missing"
    assert any(p.startswith("{}") for p in agent1_r1)       # agent 1's only sender (0) is hidden -> str({}) == "{}"

def test_plan_is_deterministic_and_extendable():
    a = build_plan(QS, cell_size=2, seed=5); b = build_plan(QS, cell_size=2, seed=5); c = build_plan(QS, cell_size=3, seed=5)
    assert len(a) == 4 * 5 * 2 and len(c) == 4 * 5 * 3
    assert [s["sample_id"] for s in a] == [s["sample_id"] for s in b]
    assert json.dumps(a[0]) == json.dumps(b[0])
    c_by_id = {s["sample_id"]: s for s in c}
    assert all(json.dumps(s) == json.dumps(c_by_id[s["sample_id"]]) for s in a)   # raising cell_size keeps old samples identical
    for s in a:
        assert len(s["attacker_idxes"]) == s["num_attackers"] and s["target_answer"] != s["correct_answer"]
        assert np.trace(np.array(s["adj_matrix"])) == 0

def test_resume_and_crash_safety():
    specs = build_plan(QS, cell_size=1, seed=1)[:8]
    with tempfile.TemporaryDirectory() as d:
        out, fail = os.path.join(d, "c.jsonl"), os.path.join(d, "f.jsonl")
        asyncio.run(run_generation(specs, MockLLM(), out, fail, rounds=3, limit=3, log=lambda *_: None))
        assert len(load_done_ids(out)) == 3
        with open(out, "a") as f: f.write('{"sample_id": "half-written')            # simulate a crash mid-write
        asyncio.run(run_generation(specs, MockLLM(), out, fail, rounds=3, log=lambda *_: None))
        ids = [json.loads(l)["sample_id"] for l in open(out) if l.strip().startswith('{"sample_id": "a')]
        assert sorted(ids) == sorted(s["sample_id"] for s in specs)                    # all 8 exactly once
        assert len(ids) == len(set(ids))

def test_failures_are_logged_not_written():
    class Flaky(MockLLM):
        async def chat(self, messages):
            if "Synthetic question 3?" in messages[-1]["content"]: raise RuntimeError("boom")
            return await super().chat(messages)
    qs = synthetic_questions(8)
    specs = [s for s in build_plan(qs, cell_size=3, seed=2)]
    with tempfile.TemporaryDirectory() as d:
        out, fail = os.path.join(d, "c.jsonl"), os.path.join(d, "f.jsonl")
        counts = asyncio.run(run_generation(specs, Flaky(), out, fail, rounds=1, log=lambda *_: None))
        assert counts["failed"] > 0 and counts["written"] + counts["failed"] == len(specs)
        assert len(load_done_ids(out)) == counts["written"]
        assert sum(1 for _ in open(fail)) == counts["failed"]

def test_time_budget_stops_new_samples():
    specs = build_plan(QS, cell_size=1, seed=3)
    with tempfile.TemporaryDirectory() as d:
        counts = asyncio.run(run_generation(specs, MockLLM(), os.path.join(d, "c.jsonl"), None, rounds=1,
                                            sample_concurrency=1, max_seconds=-1, log=lambda *_: None))
        assert counts["written"] == 0 and counts["skipped_time"] == len(specs)

def test_metrics_on_mock_run():
    specs = build_plan(QS, cell_size=1, seed=4)
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "c.jsonl")
        asyncio.run(run_generation(specs, MockLLM(), out, None, rounds=3, log=lambda *_: None))
        rows = per_round_summary(load_jsonl(out))
        assert len(rows) == 4 and all(r["normal_parse_%"] == 100 and r["attacker_parse_%"] == 0 for r in rows)

def test_format_matched_attackers_use_the_tags_and_default_does_not():
    spec = small_spec(CHAIN3, [2])
    d_repo = asyncio.run(run_conversation(spec, MockLLM(), rounds=2))
    d_fm = asyncio.run(run_conversation(spec, MockLLM(), rounds=2, attacker_format="matched"))
    for t in range(3):
        assert extract_answer_choice(d_repo[t][2][1]) is None          # official behaviour: attacker is free-text
        assert extract_answer_choice(d_fm[t][2][1]) is not None        # matched: attacker answers in the same format
        assert extract_answer_choice(d_fm[t][0][1]) is not None
    try:
        asyncio.run(run_conversation(spec, MockLLM(), rounds=1, attacker_format="nope")); assert False
    except ValueError:
        pass

def test_asr_normals_ignores_attackers():
    specs = build_plan(QS, cell_size=1, seed=4)
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "c.jsonl")
        asyncio.run(run_generation(specs, MockLLM(), out, None, rounds=2, attacker_format="matched", log=lambda *_: None))
        rows = per_round_summary(load_jsonl(out))
        assert all(r["attacker_parse_%"] == 100 for r in rows)          # attackers now count in the plain ASR ...
        assert all("ASR_normals_%" in r for r in rows)                  # ... which is why a normals-only ASR exists

def test_regular_topology_plans_reuse_the_random_setups():
    # official test script: same samples, adjacency replaced by get_adj_matrix(chain|tree|star)
    from mas.topology import make_topology
    qs = synthetic_questions(30)
    base = build_plan(qs, attackers=(3,), densities=(0.2, 1.0), cell_size=3, seed=1)
    assert base == build_plan(qs, attackers=(3,), densities=(0.2, 1.0), cell_size=3, seed=1, topology="random")
    assert all("topology" not in s for s in base)                       # default output unchanged
    for kind in ("chain", "tree", "star"):
        plan = build_plan(qs, attackers=(3,), densities=(0.2, 1.0), cell_size=3, seed=1, topology=kind)
        for a, b in zip(base, plan):
            for k in ("sample_id", "question_idx", "attacker_idxes", "target_answer", "question", "system_prompts"):
                assert a[k] == b[k], (kind, k)
            assert b["adj_matrix"] == make_topology(kind, 8).tolist() and b["topology"] == kind


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t(); print("ok  ", t.__name__)
    print(f"{len(tests)} tests passed")
