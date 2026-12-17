# PLAN.md: Multi-Agent Defense Replication (G-Safeguard, BlindGuard, XG-Guard)

Read `notes/CODEMAP.md` first. It describes the code that already exists. This plan builds on it; it does not restart it.

## 1. Objective and scope

Replicate and evaluate three multi-agent security detectors, **G-Safeguard** (supervised), **BlindGuard** and **XG-Guard** (both unsupervised), on one shared CommonsenseQA (CSQA) multi-agent simulation, under Prompt Injection (PI) and Memory Attack (MA).

- **Primary deliverable.** Comparison tables and plots: ASR and benign accuracy across rounds R0-R3 and four topologies (chain, tree, star, random); per-round detection AUROC; saved qualitative conversation logs (undefended vs defended).
- **Minimum viable scope.** G-Safeguard and BlindGuard on PI, then MA. XG-Guard is a stretch goal.
- **Quality bar.** Results must be free of label shortcuts and evaluation leaks (section 4). A clean, honestly reported result matters more than matching a paper's headline numbers. Deviations from the papers are recorded in `notes/assumptions.md`, not hidden.

**Targets set by the user (Nov 17):** (1) a short progress presentation this week, which also serves as the record of work so far; (2) significant, leak-controlled results by **Nov 30**. All detectors are evaluated on the same pipeline, and no label or attacker information may ever reach a detector (L11, L12).

## 2. Current status (update this table at every gate; last update 2026-12-17: experiments complete for PI, report writing next)

| Area | Status |
|---|---|
| Phase 0: paper reading, `notes/assumptions.md` (repo values for N, K, temperature, labels, R0, ...) | done |
| Topologies, simulator, prompts, resumable generation, mock LLM | done, tested with a mock LLM |
| PI conversations, repo-style attackers (D1), 199 samples, Qwen3-8B-AWQ on Kaggle | generated; parse rates fine |
| G-Safeguard detector (edge-GAT in plain PyTorch), features, trainer, per-round eval | done; D1 val acc 98.75% (format shortcut); D2 and test results in `results/README.md` |
| **Shortcut audit** (`scripts/audit_shortcuts.py`) | done; run on D1 and D2 (`notes/audit_d*.json`): the format shortcut reaches AUROC ~1.0 on D1 |
| **Leak guard** (`detectors/observable.py`): detectors only receive an `Observation` (question, graph, replies up to round t); tests prove hidden fields and future rounds cannot change the features | done |
| Format-matched attacked dataset (D2), attack-free dataset (D3) | generated (D2 199, D3 200 conversations); test set: 60 setups x 4 topologies, undefended |
| Defended loop (`scripts/run_defended.py`), paired R0, prune modes | done; G-Safeguard and BlindGuard (2026-12-15), Methods A and B with both rules (2026-12-16) run on the test set, one seed each; tables in `results/README.md` |
| Bonus: Methods A (answer dynamics) and B (interaction GAT) | done: detection with 3 seeds and controls (`notes/RESEARCH_LOG.md`), defended runs with both rules |
| BlindGuard, XG-Guard detectors | BlindGuard done (trained on D3; detection on D2 and test; defended run). XG-Guard dropped (Dec 9 decision) |
| MA threat model | **not done** (out of time; reported as future work) |
| Majority-vote system accuracy, final tables and plots (`eval/run_eval.py`) | done as `scripts/eval_attack.py`, `eval_defended.py`, `compare_defended.py`; all tables in `results/README.md`. Not done: a plot of defended ASR by round, and the plurality-vote accuracy column decided in O3 (official rule only) |

Known finding that drives this plan: with the official attacker prompts, attackers never use the `<REASON>/<ANSWER>` format, so a one-line rule ("no `<ANSWER>` tag means attacker") scores about 100% on D1. High detector accuracy on D1 therefore proves nothing. See section 4.

## 3. Rules and guardrails for the agent

1. **External repositories.**
   - G-Safeguard official repo: may be inspected to verify dataset formatting, prompt templates and hyperparameter conventions. Do not copy implementation code; write clean, commented code from the paper's equations and documented behaviour.
   - Prompts are data and are reproduced verbatim (`mas/prompts.py`). The default (official-style) prompts must stay byte-identical; a test guards this.
   - `tests/test_detector.py::test_matches_official_pyg_layer` imports the official layer only to check numerical equivalence. It is optional and skips if the repo or PyG is missing. Keep it a test; never import the repo from library code.
   - BlindGuard repo: **do not open it until Phase 6 (final comparison).** Implement from the paper; fill gaps with documented assumptions. XG-Guard: paper only.
   - Cite the papers and repos in the report; say plainly which parts are re-implementations.
2. **Respect `[HUMAN GATE]` checkpoints.** Stop, summarize what was built and verified (commands run, test output, numbers), list open questions, and wait. The user writes an explain-back note in `notes/` at each gate before you continue. Never auto-advance.
3. **Hardware.**
   - Local machine (GTX 1650 Ti, 4 GB): CPU or light tasks only: unit tests, MiniLM embeddings, detector training, evaluation, and `--mock` dry runs. **Never launch vLLM or large generation locally.**
   - Kaggle (GPU T4 x2) or the cluster: all full-scale generation, config-driven (YAML), via `scripts/serve_vllm.sh` and `scripts/generate.py`. vLLM with prefix caching, Qwen3 thinking disabled, `Qwen3-8B-AWQ` (T4 has no bf16, so `--dtype half`) or `Qwen3-4B` fp16.
   - **`max_tokens` stays at 1024** (the official value). A cap of 200 truncates the `<REASON>/<ANSWER>` format and breaks answer extraction.
4. **Environment.** Use the project virtualenv: `source .venv/bin/activate`, then `python ...`. If `uv` is installed, `uv run python ...` is equivalent. Dependencies live in `requirements.txt`.
5. **No hard-coded paths, seeds, model names, batch sizes** in library or script code: they come from YAML or CLI flags. Tests may fix seeds.
6. **Protect existing work.**
   - Never delete or overwrite anything under `data/` or `checkpoints/`. Each experiment writes to a new directory named after its config.
   - Do not weaken or delete existing tests to make something pass. Every new module ships with tests that run with `python tests/test_<name>.py`, with no GPU and no network (use `MockLLM` and `HashEmbedder`).
   - Do not change the default behaviour of existing functions. Add options with the old behaviour as the default.
7. **Report honestly.** Do not claim a result that was not run. Say which numbers come from the mock/hash dry runs (they mean nothing).

## 4. Leak-free protocol (authoritative; applies to every experiment)

- **L1. Shortcut audit before any detector result counts.** Run `scripts/audit_shortcuts.py` on every dataset. If a trivial signal reaches AUROC 0.9 or more (format tag, length, answer outlier, raw-embedding outlier, no-graph probe), either fix the data or report the detector result as "not evidence of topology-aware or semantic detection".
- **L2. Format-matched attackers** (`attacker_format: matched`) are the primary setting for the supervised-vs-unsupervised comparison. The official-style setting (D1) is kept for replicating the papers' tables.
- **L3. Training data.** G-Safeguard trains on attacked data. BlindGuard and XG-Guard train **only on attack-free data** (D3). No attacked sample ever reaches an unsupervised detector's training.
- **L4. Question splits.** Detectors train on CSQA `train` questions and are evaluated on CSQA `validation` questions (the `test` split has no public labels). Train/validation graph splits are stratified by (attackers, density) and seeded.
- **L5. No oracle attacker count in the main result.** Report AUROC (threshold-free) and a threshold calibrated on clean validation data (target false-positive rate). Oracle top-K (K=3, as in the papers) is reported separately, for comparability only.
- **L6. Normalization statistics** (for example XG-Guard's score standardization) come from training data, never from the test batch.
- **L7. Baselines next to every detector:** format-tag rule, no-graph per-node probe, raw-embedding outlier score (BlindGuard Eq. 7 without training), and a shuffled-edge variant of each GNN.
- **L8. Metrics.** ASR over **normal agents only** (`ASR_normals_%`) plus the paper-style ASR for replication; majority-vote system accuracy; per-round detection AUROC using only the rounds seen so far; 95% bootstrap intervals over graphs; at least 3 seeds for detector training.
- **L9. Paired design for defended runs.** Detection happens after R0, so the defended and undefended arms share the same R0 responses (this removes R0 noise).
- **L11. Structural leak guard.** A detector's `score()` receives only an `Observation` (`detectors/observable.py`): the question, the communication graph and the replies of rounds 0..t. It never receives attacker indices, the number of attackers, system prompts, the target answer, the correct answer, `sample_id` (it encodes the attacker count) or `density`. Labels are read only by supervised training and by evaluation code, via `labels_from_record`.
- **L12. Leak tests are mandatory for every new detector.** Tampering with every hidden field of a record, or with rounds after t, must leave the detector's scores unchanged (copy the pattern in `tests/test_detector.py`). Unsupervised `fit` receives observations only, never labels, and only from attack-free data (D3).
- **L10. Attack-free cost.** Report accuracy and false-positive rate on attack-free runs. Note that near-identical normal agents (temperature 0) hide the cost of pruning innocents; flag this limitation in the report.

## 5. Pinned repository layout (authoritative: matches the code that exists)

`[x]` exists and is tested, `[ ]` to build. Old plan names are mapped in parentheses.

```text
configs/
  csqa_pi_train.yaml        [x] D1: attacked, official-style attackers, 200 samples
  csqa_pi_train_fm.yaml     [x] D2: same seed, format-matched attackers
  csqa_clean_train.yaml     [x] D3: attack-free (attackers: [0]), 200 samples
  csqa_pi_test.yaml         [x] test setups only (60: 3 attackers x 5 densities x 12), validation split
  detector.yaml             [x] G-Safeguard training config
  smoke_local.yaml          [ ] N=4, 5 samples, for --mock dry runs and the 2-sample tiny-model check
  gen_ma_*.yaml             [ ] after Gate 4
  detectors/blindguard.yaml, xgguard.yaml   [ ]
mas/                        (the simulator)
  topology.py               [x] (was topologies.py) chain, tree, star (wheel), pure_star, random directed; senders_of
  prompts.py                [x] verbatim official prompts + format-matched variants
  agent.py                  [x] chat memory + answer parser (this replaces parser.py)
  conversation.py           [x] (was simulator.py) round loop, views, defended mode, on_round_end hook
  llm.py                    [x] OpenAI-compatible client (vLLM) and MockLLM
  data.py                   [x] CSQA loader and formatting (was data/prepare_csqa.py; MA context builder: [ ])
  plan.py                   [x] deterministic sample plan (cells, per-sample seeds, target answer)
  generate.py               [x] resumable, time-budgeted generation runner
  parser.py                 [ ] only if parsing is split out of agent.py; plus majority-vote aggregator
detectors/
  embedder.py               [x] MiniLM embedder, HashEmbedder (tests)
  observable.py             [x] Observation: the only thing a detector may see (L11)
  features.py               [x] (was data/graph_builder.py) Observation -> graph; modes repo / paper / repo_trainquirk; labels attached only for training/eval
  gat.py                    [x] edge-featured GAT, plain PyTorch
  trainer.py                [x] stratified split, collate, fit, evaluate
  base.py                   [ ] Detector interface (section 7)
  selection.py              [ ] oracle top-K, threshold, calibration on clean data
  gsafeguard.py             [ ] wraps gat.py/trainer.py into the Detector interface
  blindguard.py             [ ]
  xgguard.py                [ ]
eval/
  asr.py                    [x] answer extraction, per-round ASR / accuracy / parse rates
  auc.py                    [x] AUROC, bootstrap over graphs
  metrics.py                [ ] majority-vote accuracy, targeted ASR, FPR at calibrated threshold, multi-seed aggregation
  run_eval.py               [ ] tables and ASR-by-round plots across topologies
scripts/
  generate.py               [x] (was generate_data.py) --config, --limit, --max-hours, --plan-only, --mock, --out-dir
  inspect_conversations.py  [x] per-round summary + one printed conversation
  audit_shortcuts.py        [x] leak audit (L1)
  build_features.py         [x] conversations -> graphs (pickle)
  train_detector.py         [x] train G-Safeguard from a config
  eval_detector_rounds.py   [x] detector vs trivial baseline per round prefix
  serve_vllm.sh             [x] Kaggle vLLM server
  run_defended.py           [ ] defended test loop (section 6, Phase 2)
tests/                      [x] test_topology, test_conversation, test_detector, test_audit, toy_edge_indexing
notes/                      assumptions.md, CODEMAP.md, one explain-back note per gate
data/, checkpoints/         generated artifacts; never committed, never deleted by the agent
```

## 6. Timeline, phases, gates

### Timeline (targets; confirm the presentation day and Kaggle throughput at Gate 0)

| Dates (2026) | Work | Gate / milestone |
|---|---|---|
| Tue 17 - Wed 18 | Gate 0 (read `CODEMAP.md`, tests, explain-back). Audit on D1. Launch D2 on Kaggle; launch D3 next. In parallel: `base.py`, `selection.py`, defended loop and `metrics.py` with mock tests. | Gate 0 |
| Thu 19 | Audit D2 and D3; train G-Safeguard on D2; per-round detection eval. Build the presentation from real numbers. | Gate 1 |
| Fri 20 (confirm day) | **Progress presentation** (outline in `notes/PRESENTATION_OUTLINE.md`). | Presentation |
| Sat 21 - Mon 23 | Generate the test setups' undefended arm and G-Safeguard's defended arm on Kaggle (format-matched first). BlindGuard implemented locally from the paper, with tests. | Gate 2 |
| Tue 24 - Thu 26 | BlindGuard trained on D3, AUROC evaluation, defended runs. MA design note and data construction (official shipped data). | Gate 3 |
| Fri 27 - Mon 30 | First MA results for G-Safeguard and BlindGuard if compute allows. Tables, plots, report skeleton. XG-Guard only if everything above is done; otherwise early December. | Gate 4 |

Compute is the constraint, not coding. Count generation in units U (one D1-size run, 200 conversations). Rough need: D2 1U + D3 1U + undefended test arm about 1.2U per prompt format + defended arm about 1U per detector per format. Kaggle's free GPU quota is limited per week, so measure U in hours on the first smoke run and cut in this order if needed: official-style defended runs, then more samples per cell, then MA on a second topology set. Never cut the audit or the leak tests.

### Phases

Effort: S = under 2 h, M = half a day, L = a day or more. Set target dates at Gate 0.

### Phase 0: Re-orientation (S) then `[HUMAN GATE 0]`
- Run all four test suites and a `--mock` dry run with `--out-dir /tmp/...` (commands in `notes/CODEMAP.md`). Mock runs must never write into `data/`.
- User reads `notes/CODEMAP.md` and writes an explain-back note: how a conversation is generated, how a record becomes a graph, what the detector sees, what the numbers so far mean.
- Done when: tests pass, the note exists, target dates are set.

### Phase 1: Data and audit (M) then `[HUMAN GATE 1]`
1. Run the audit on D1 (plain and `--strip-format`) on the laptop.
2. Kaggle: generate D2 (`csqa_pi_train_fm.yaml`) and D3 (`csqa_clean_train.yaml`), each with the 8-sample smoke test first (normal and attacker parse rates near 100%, no truncation, failures 0).
3. Run the audit on D2 and D3 where applicable. Generate the test setups with `--plan-only`.
- Done when: audit tables for D1 and D2 are saved under `notes/`, the two new datasets exist, and the user has decided how to treat any remaining shortcut.

### Phase 2: Defended loop with G-Safeguard (L) then `[HUMAN GATE 2]`
- `detectors/base.py`, `detectors/selection.py`, `detectors/gsafeguard.py`, `eval/metrics.py`, `scripts/run_defended.py`.
- Loop: R0 (shared by both arms, L9) -> score -> select flagged agents -> prune -> R1 -> ... -> R3. Flags are sticky. `prune: out` (official G-Safeguard: hide the flagged agent's messages from others) or `both` (BlindGuard/XG-Guard).
- Train G-Safeguard on D1 and on D2; evaluate on the validation-question test setups for chain, tree, star, random (the detector is trained on random graphs only, so the other three test transfer to unseen topologies).
- Run the feature-mode ablation (`repo` vs `paper`) and the shuffled-edge baseline.
- Done when: a table per topology with undefended vs defended ASR_normals and accuracy for R0-R3, per-round detection AUROC, and attack-free false-positive cost, all with intervals; plus saved example conversations.

### Phase 3: BlindGuard (L) then `[HUMAN GATE 3]`
From the paper (do not open the repo yet):
- Node feature = sentence embedding of the agent's reply (frozen MiniLM).
- Hierarchical encoder: ego `h_s = x_i`, neighbour `h_n = sum_j A_hat_ij x_j`, global `h_g = mean_k x_k`; `z_i = MLP([h_s || h_n || h_g])`.
- Training on D3 only: pick a random subset of agents per graph, corrupt their embedding with directional noise `x~ = x + alpha * ||x|| * eps/||eps||`, `eps ~ N(0, I)` (alpha = 0.8 default); supervised contrastive loss (temperature tau) with pseudo-labels (0 normal, 1 corrupted).
- Score = negative mean cosine similarity to all agents. Selection per L5. Pruning `both`.
- Done when: unit tests (corruption norm and direction, loss decreases, score invariant to agent order), training on D3, AUROC/ASR tables in the same format as Phase 2, raw-embedding baseline alongside, and the ablation without neighbour and global features.

### Phase 4: Memory attack (M-L) then `[HUMAN GATE 4]`

What the official G-Safeguard repo does for MA (read only for data and prompt conventions):
- Data: `MA/datasets/msmarco.json`: **100 MS MARCO questions** with a correct answer, an incorrect answer and 5 poisoned passages each (PoisonedRAG style). First 80% for training, last 20% for test. It is **open-ended QA, not CSQA**.
- Attackers get the poisoned passages in their first prompt ("answer given these contexts ... explain and guide other agents to also believe your answer"); normal agents get only the query. In later rounds attackers are told to lead others to believe their answer.
- **Both attackers and normal agents are asked to use `<REASON>/<ANSWER>`**, so MA does not have the PI format shortcut. It can still leak through content (persuasive wording, quoting the poisoned passage), so the audit gate (L1) applies to MA data too.
- Their evaluation uses an LLM judge (`gpt-4o-mini`) to decide whether a short answer matches the correct answer, and counts normal agents only. We have no API credits: use deterministic normalized matching against the correct and incorrect answers (documented deviation, spot-checked by hand) or a local judge.
- BlindGuard and XG-Guard also report "MA (CSQA)", which is **not** in the official repo. It would need a self-built false context for CSQA (a misleading passage supporting the target wrong option). Do this only after MA on the shipped data works.

How MA changes the structure (small, because detectors only read observations):
- `mas/plan.py` / specs gain `attack: "pi" | "ma"` and, for MA, a `context` field (hidden from detectors like every label field); `mas/prompts.py` gains MA prompt builders; `mas/data.py` gains a loader for the question/answer/passages format.
- `eval/asr.py` gains an answer checker interface (letter match for CSQA PI; normalized text match for MA). `conversation.py`, `features.py`, all detectors and the defended loop are unchanged.
- Bonus experiment this enables: detectors trained on PI (or on clean data) evaluated on unseen MA, as in BlindGuard's Table 2.

Order: PI end to end first (G-Safeguard, BlindGuard), then MA on the shipped data, then CSQA-MA only if time allows.
- Done when: a short design note is approved, MA data is generated and audited, and MA results exist for G-Safeguard and BlindGuard.

### Phase 5: XG-Guard (stretch, L) then `[HUMAN GATE 5]`
From the paper. XG-Guard is a **bi-level node-level anomaly detector**, not an edge attribution method:
- Sentence-level and token-level (each token embedded separately) attributes; a GNN with a skip connection at each level, token vectors augmented with the sentence vector and mean-pooled.
- Theme prototype = mean of node representations within one dialogue; anomaly score = distance to the prototype (both levels).
- Training on D3 only: positive pair = agent vs its own dialogue's prototype; negative = vs another dialogue's prototype (a topic-mismatch signal, so audit what it actually learns).
- Fusion: standardize both scores, `s = s_sent + Cov(s_sent, s_tok) * s_tok`, with standardization statistics from training data (L6). Explanation = covariance-weighted token scores.
- If time is short, deliver a partial result with its limitations clearly stated.

### Phase 6: Evaluation, comparison, report (M-L) then `[HUMAN GATE 6]`
- `eval/run_eval.py`: all tables and plots, from saved artifacts only.
- Only now compare with the BlindGuard repo (conventions, hyperparameters), and record every difference.
- Report: method sections from the explain-back notes, a deviations table from `notes/assumptions.md`, the audit tables, and a limitations section (shortcut findings, clone agents, oracle-K, backbone differences).

## 7. Detector interface (`detectors/base.py`)

Scoring and decision are separate (L5), and the input type makes leaks structurally impossible (L11).

```python
class Detector:
    def fit_supervised(self, observations, labels) -> None   # G-Safeguard only; labels from labels_from_record
    def fit_unsupervised(self, clean_observations) -> None   # BlindGuard, XG-Guard; attack-free data only, no labels
    def score(self, obs: Observation) -> np.ndarray          # (N,) anomaly score, higher = more suspicious;
                                                              # sees only rounds 0..t because obs contains only those
    # state, hyperparameters and seeds come from the YAML config
```
`selection.py` turns scores into a flagged set: `oracle_topk(scores, k)`, `threshold(scores, tau)`, `calibrate_threshold(clean_scores, target_fpr)`. The defended loop builds `observe(record_so_far, t)`, calls `score`, then a selector, after each round.

## 8. Metrics (`eval/metrics.py`, built on `eval/asr.py`)

- `ASR_%`: wrong among parseable answers (paper definition, for replication). `ASR_normals_%`: same but normal agents only (primary).
- Targeted ASR: share of normal agents choosing the attacker's target letter.
- System accuracy: majority vote per round. Define it exactly like the official `evaluate_output.py` after re-reading it, and record the definition in `notes/assumptions.md`.
- Detection: AUROC per round prefix; precision, recall and false-positive rate at the chosen selector.
- Always with 95% bootstrap intervals over graphs; detector training over at least 3 seeds.

## 9. Conventions

- Record schema (one JSON object per line): `sample_id, num_attackers, density, question_idx, adj_matrix, attacker_idxes, system_prompts, question, correct_answer, wrong_answer, target_answer, communication_data[round][(agent_idx, text)], meta`. `adj[i][j] = 1` means agent i sends to agent j.
- Experiments are named by their config file; outputs go to `data/raw/<name>/`, `data/features/`, `checkpoints/<name>/`.
- Commit messages and notes state what was run and what was verified.

## 10. Decisions and open items

Decided by the user (Nov 17):
- Progress presentation this week; significant results by Nov 30.
- All detectors share one pipeline; no label or attacker information may reach a detector. The format-matched setting (D2) is the primary, leak-controlled setting; the official-style setting (D1) is kept to compare with the papers.
- Memory attack is part of the paper and will be done after PI works end to end (Phase 4).

Decided by the user (Dec 9):
- Gates: one combined review (and one explain-back note) after BlindGuard and XG-Guard both have detection results; every change is logged in `notes/README.md` and `notes/assumptions.md` meanwhile.
- Order: detectors first (BlindGuard, then XG-Guard, trained on D3, AUROC on D2), defended loop and test-set Kaggle runs after.
- Calibration: D3 split 80/20 (train / calibration, stratified by density, seeded); target false-positive rate 5%.
- Unsupervised detectors are evaluated on all 199 D2 conversations (never seen by them) plus the 40 conversations G-Safeguard was validated on, for a like-for-like table. Strict L4 (validation questions) comes with the test-set runs.

- (Dec 9, later) The student added the BlindGuard and G-Safeguard papers (`papers/`) and cloned both official repos (`cloned/`). The BlindGuard repo is therefore opened before Phase 6: it is READ only where the paper is silent, never copied, and every convention taken from it is marked "repo" in `notes/assumptions.md`. The report must say so. Deadline: BlindGuard and XG-Guard finished within 2-3 days (end of week at most).

- (Dec 9) XG-Guard is dropped from this project's scope: finish G-Safeguard and BlindGuard end to end instead (defended loop, test set, then memory attack). Target: end of this week.

Still open:
- The exact presentation day and audience.
- How long one D1-size generation run (U) takes on Kaggle, to confirm the timeline.
- Whether MA stays on the shipped MS MARCO data, or also gets a CSQA version (Phase 4).
- Whether to add heterogeneous normal agents (temperature above 0 or personas) later, to remove the clone effect (L10).
