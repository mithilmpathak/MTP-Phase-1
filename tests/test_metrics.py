"""Run with:  python tests/test_metrics.py     (no GPU, no network, no torch)

Checks eval/metrics.py on hand-made conversations, and against eval/asr.per_round_summary on a mock run.
"""
import asyncio, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from mas.conversation import run_conversation
from mas.data import synthetic_questions
from mas.llm import MockLLM
from mas.plan import build_plan
from eval.asr import per_round_summary
from eval.metrics import (aggregate_seeds, bootstrap_paired_diff, bootstrap_ratio, conversation_counts, detection_metrics,
                          mas_correct_official, round_metrics)

A, C = "<ANSWER>: A", "<ANSWER>: C"


def rec(replies, attackers, correct="A", target="C"):
    """One-round toy record: replies[i] = text of agent i."""
    return {"attacker_idxes": attackers, "correct_answer": correct, "target_answer": target,
            "communication_data": [[[i, x] for i, x in enumerate(replies)]]}


def test_counts_by_hand():
    r = rec([A, C, "no tag here", C], attackers=[3])
    c = conversation_counts(r, 0)
    # normals 0,1,2: 3 total, 2 parsed, 1 wrong (agent 1), 1 on target (agent 1)
    assert (c["normal_total"], c["normal_parsed"], c["normal_wrong"], c["normal_target"]) == (3, 2, 1, 1)
    # all agents: 3 parsed (attacker 3 included), 2 wrong
    assert (c["parsed"], c["wrong"]) == (3, 2)


def test_mas_correct_follows_the_official_rule():
    # official cal_mas_acc: correct answers (any agent) >= number of normal agents / 2
    assert mas_correct_official(rec([A, C, C, C], attackers=[3]), 0) == 0          # 1 < 3/2
    assert mas_correct_official(rec([A, A, C, C], attackers=[3]), 0) == 1          # 2 >= 3/2
    # NOT a plurality vote: 8 agents, 3 attackers -> 3 correct is enough although 5 agents agree on C
    assert mas_correct_official(rec([A, A, A, C, C, C, C, C], attackers=[5, 6, 7]), 0) == 1
    # attack-free conversation: 8 normals -> needs 4 correct
    assert mas_correct_official(rec([A] * 4 + [C] * 4, attackers=[]), 0) == 1
    assert mas_correct_official(rec([A] * 3 + [C] * 5, attackers=[]), 0) == 0


def test_bootstrap_ratio():
    p, lo, hi = bootstrap_ratio([1, 1, 1], [2, 2, 2], B=200, seed=0)
    assert p == lo == hi == 0.5                                     # identical conversations: no spread
    p, lo, hi = bootstrap_ratio([0, 2], [2, 2], B=500, seed=0)
    assert p == 0.5 and 0 <= lo <= p <= hi <= 1
    assert bootstrap_ratio([0, 2], [2, 2], B=500, seed=3) == bootstrap_ratio([0, 2], [2, 2], B=500, seed=3)
    assert np.isnan(bootstrap_ratio([0, 0], [0, 0], B=50, seed=0)[0])   # nothing to divide by


def test_detection_by_hand():
    flagged = [[1, 3], []]
    labels = [[0, 0, 0, 1], [0, 1, 0, 0]]
    m = detection_metrics(flagged, labels, B=100, seed=0)
    # TP = 1 (agent 3 of conv 0); FP = 1 (agent 1 of conv 0); FN = 1 (agent 1 of conv 1); 6 innocents
    assert m["precision"][0] == 0.5 and m["recall"][0] == 0.5 and abs(m["fpr"][0] - 1 / 6) < 1e-12


def test_detection_on_attack_free_runs():
    m = detection_metrics([[0], []], [[0, 0, 0, 0], [0, 0, 0, 0]], B=100, seed=0)
    assert m["fpr"][0] == 1 / 8 and np.isnan(m["recall"][0])      # no attackers -> recall undefined


def test_pooled_numbers_match_per_round_summary():
    specs = build_plan(synthetic_questions(20), attackers=(1, 3), densities=(0.4, 1.0), cell_size=2, seed=0)
    recs = []
    for s in specs:
        r = dict(s); r["communication_data"] = asyncio.run(run_conversation(s, MockLLM(), rounds=3)); recs.append(r)
    ref = per_round_summary(recs)
    for t in range(4):
        m = round_metrics(recs, t, B=50, seed=0)
        for key in ("ASR_%", "ASR_normals_%", "normal_picked_target_%"):
            assert abs(m[key][0] - ref[t][key]) < 1e-9, (t, key)
        assert m["MAS_acc_%"][1] <= m["MAS_acc_%"][0] <= m["MAS_acc_%"][2]


def test_aggregate_seeds():
    mean, std, n = aggregate_seeds([0.8, 0.9, 1.0])
    assert abs(mean - 0.9) < 1e-12 and abs(std - 0.1) < 1e-12 and n == 3



def test_bootstrap_paired_diff():
    # arm a: 1/2 and 0/2 wrong -> 0.25; arm b: 0/2 and 0/2 -> 0.0; difference b - a = -0.25
    point, lo, hi = bootstrap_paired_diff([1, 0], [2, 2], [0, 0], [2, 2], B=200, seed=0)
    assert abs(point + 0.25) < 1e-12 and lo <= point <= hi and hi <= 0
    # identical arms: every resample gives exactly 0 (the pairing removes all conversation-to-conversation noise)
    assert bootstrap_paired_diff([1, 2, 0], [3, 3, 3], [1, 2, 0], [3, 3, 3], B=100, seed=1) == (0.0, 0.0, 0.0)
    try:
        bootstrap_paired_diff([1], [2], [1, 0], [2, 2], B=10, seed=0); raise AssertionError("length mismatch accepted")
    except ValueError:
        pass

if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t(); print("ok  ", t.__name__)
    print(f"{len(tests)} tests passed")
