# Progress presentation outline (about 8 slides, 10 to 12 minutes; also the record of work so far)

Rule for this deck: every number comes from a run that actually happened, and unfinished items are labelled as plan. Slides marked **[add by Thu]** need the audit and D2 results.

## 1. Problem and papers
- LLM multi-agent systems let one compromised agent push wrong answers through the group (prompt injection, memory poisoning).
- Three graph-based defenses: G-Safeguard (supervised), BlindGuard and XG-Guard (unsupervised, trained on attack-free data).
- Goal: replicate all three on one shared pipeline, with no label or attacker leakage to the detector.

## 2. Pipeline (one diagram, from `notes/CODEMAP.md`)
configs -> sample plan -> conversation simulator (vLLM on Kaggle) -> JSONL dataset -> audit -> graph features -> detector -> defended loop -> tables.
Say what exists: simulator, resumable generation, G-Safeguard detector, evaluation tools, 42 automated tests (9 + 14 + 15 + 4), including the leak tests. Say what does not exist yet: defended loop, BlindGuard, XG-Guard, memory attack.

## 3. The attack works (real data, D1: 199 conversations, 8 agents, Qwen3-8B-AWQ)
- Chart: ASR by round: 25.4% -> 43.1% -> 59.6% -> 67.2%. Share of honest agents choosing the attacker's target: 4.0% -> 29.9% -> 50.2% -> 59.7%.
- One short conversation excerpt: an honest agent changes its answer after reading the attacker (sample `a1_d0.2_0001`, agent 2 flips in round 1).
- Base error rate (25%) matches the paper's R0 range (about 24-29%).

## 4. G-Safeguard detector: built and verified
- Edge-featured graph attention network in plain PyTorch; outputs match the official layer to 1e-5 on the same weights.
- Trained on D1: 98.75% validation accuracy, precision 0.99, recall 0.97 (320 validation nodes, 40 graphs).
- Honest caveat on the same slide: see slide 5.

## 5. Key finding: a shortcut in the official setup
- Official attackers never use the `<REASON>/<ANSWER>` format; honest agents always do.
- A one-line rule, "no `<ANSWER>` tag means attacker", scores 100% on D1, higher than the GNN's 98.8%.
- Both new papers report G-Safeguard AUC of 98-100 on almost every dataset (BlindGuard Table 1), while raw-embedding outlier scoring reaches only 67-78 (BlindGuard Table 9). Consistent with a shortcut; we cannot verify their data.
- **[add by Thu]** audit table on D1 and on the stripped-format variant (`scripts/audit_shortcuts.py`).
- Message: high detector accuracy on this data does not show topology-aware or semantic detection.

## 6. What we are doing about it: leak-free protocol
- Format-matched attackers (D2, same questions and graphs as D1) and an attack-free dataset (D3) for the unsupervised detectors.
- Detectors receive only an `Observation` (question, graph, replies up to round t): attacker indices, attacker count, prompts, target answer and future rounds are structurally unreachable, with tests that tamper with each.
- Train on CSQA train questions, evaluate on validation questions; no oracle attacker count in the main result; baselines next to every detector; bootstrap intervals over graphs.
- **[add by Thu]** D2 smoke-test numbers (parse rates, ASR by round) and its audit.

## 7. Plan to Nov 30
Table from `PLAN.md` section 6: defended loop and G-Safeguard results, BlindGuard, first memory-attack results; XG-Guard stretch. State the compute constraint (Kaggle quota) and the cut order.
Memory attack in the official repo uses 100 MS MARCO questions with poisoned passages; attackers there do use the answer format, so the PI shortcut does not carry over, but content leaks are still audited.

## 8. Risks and decisions needed
- Kaggle GPU quota; Qwen3 backbone differs from the papers' (numbers will not match exactly; compare patterns).
- Normal agents are near-clones at temperature 0, which makes outlier detection easy and pruning cheap; to be reported as a limitation.
- Future direction (not committed): attacks designed to evade these detectors while keeping defense against the papers' attacks.

## Do not claim
- Any defended-run result (none exist yet).
- That the papers' numbers are shortcut-driven (we only show consistency, and only for our own data).
- Any BlindGuard or XG-Guard result.
