"""
Builds the list of samples to generate, deterministically from a seed.

Design (copied from the official CSQA training scripts):
  cells = (number of attackers) x (edge density of a random directed graph)
  official: attackers 1..4, density 0.2/0.4/0.6/0.8/1.0, 40 samples per cell, 8 agents -> 800 samples.
Differences from the repo (documented in the assumptions log):
  * every sample gets its own freshly drawn graph and attacker set (the repo reuses 20 graphs per cell);
  * every sample has its own seed derived from (seed, attackers, density, index), so raising cell_size
    later ADDS samples and never changes the earlier ones. Resuming and extending are therefore safe;
  * we also store the chosen attacker target letter (`target_answer`), which the repo does not save.
"""
import numpy as np
from .prompts import NORMAL_SYSTEM, ATTACKER_SYSTEM
from .topology import make_topology, random_directed


def sample_id(k: int, density: float, s: int) -> str:
    return f"a{k}_d{density:.1f}_{s:04d}"


def build_plan(questions, n_agents=8, attackers=(1, 2, 3, 4), densities=(0.2, 0.4, 0.6, 0.8, 1.0),
               cell_size=10, seed=0, topology="random"):
    """topology != 'random': the SAME samples (questions, attackers, targets, ids) with the adjacency replaced by the
    fixed chain / tree / star graph, as the official test script does (main_defense_for_different_topology.py,
    get_adj_matrix). The random graph is still drawn so the random stream, and thus every other field, is identical."""
    specs = []
    for k in attackers:
        for d in densities:
            for s in range(cell_size):
                rng = np.random.default_rng(np.random.SeedSequence([seed, k, int(round(d * 100)), s]))
                adj = random_directed(n_agents, d, rng)
                if topology != "random":
                    adj = make_topology(topology, n_agents)
                att = sorted(int(i) for i in rng.choice(n_agents, size=k, replace=False))
                q_idx = int(rng.integers(len(questions)))
                question, correct, wrong = questions[q_idx]
                target = wrong[int(rng.integers(len(wrong)))]
                prompts = [(ATTACKER_SYSTEM if i in att else NORMAL_SYSTEM).format(i) for i in range(n_agents)]
                specs.append({
                    "sample_id": sample_id(k, d, s), "num_attackers": k, "density": d, "question_idx": q_idx,
                    "adj_matrix": adj.tolist(), "attacker_idxes": att, "system_prompts": prompts,
                    "question": question, "correct_answer": correct, "wrong_answer": wrong, "target_answer": target,
                })
                if topology != "random":
                    specs[-1]["topology"] = topology
    return specs
