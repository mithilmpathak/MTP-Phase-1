"""Run with:  python tests/test_audit.py"""
import asyncio, json, os, pathlib, subprocess, sys, tempfile
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from eval.asr import per_round_summary
from eval.auc import auroc, bootstrap_auroc
from mas.conversation import run_conversation
from mas.data import synthetic_questions
from mas.generate import run_generation
from mas.llm import MockLLM
from mas.plan import build_plan

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_auroc_known_values():
    assert auroc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == 1.0
    assert auroc([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1]) == 0.0
    assert auroc([1, 1, 1, 1], [0, 1, 0, 1]) == 0.5                       # all tied -> chance
    assert abs(auroc([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]) - 0.75) < 1e-9   # textbook example
    assert np.isnan(auroc([1, 2, 3], [0, 0, 0]))


def test_bootstrap_interval_contains_point():
    rng = np.random.default_rng(0)
    pg = [(rng.random(8) + np.array([0] * 5 + [0.5] * 3), np.array([0] * 5 + [1] * 3)) for _ in range(30)]
    a, lo, hi = bootstrap_auroc(pg, B=200)
    assert lo <= a <= hi and a > 0.6


def test_attack_free_plan_and_generation():
    specs = build_plan(synthetic_questions(20), attackers=(0,), cell_size=2, seed=7)
    assert len(specs) == 5 * 2 and all(s["attacker_idxes"] == [] and s["num_attackers"] == 0 for s in specs)
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "c.jsonl")
        asyncio.run(run_generation(specs, MockLLM(), out, None, rounds=3, log=lambda *_: None))
        recs = [json.loads(l) for l in open(out)]
        assert len(recs) == len(specs)
        rows = per_round_summary(recs)                                   # must not divide by zero without attackers
        assert all(r["normal_parse_%"] == 100 for r in rows)


def _audit(fmt):
    specs = build_plan(synthetic_questions(30), cell_size=2, seed=4)
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "c.jsonl")
        asyncio.run(run_generation(specs, MockLLM(), out, None, rounds=2, attacker_format=fmt, log=lambda *_: None))
        res = os.path.join(d, "a.json")
        subprocess.run([sys.executable, str(ROOT / "scripts" / "audit_shortcuts.py"), "--records", out, "--no-embed", "--out", res],
                       check=True, capture_output=True)
        return json.load(open(res))


def test_audit_flags_the_format_leak_and_clears_matched_format():
    leak = _audit("repo")
    assert all(leak["no_answer_tag"][str(t)][0] == 1.0 for t in range(3))      # one-line rule separates perfectly
    clean = _audit("matched")
    assert all(abs(clean["no_answer_tag"][str(t)][0] - 0.5) < 1e-9 for t in range(3))


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t(); print("ok  ", t.__name__)
    print(f"{len(tests)} tests passed")
