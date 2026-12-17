# Progress log: leak-controlled replication of multi-agent defenses

Last updated: 2026-12-09. Every number below comes from a run that actually happened on real data, unless it is
marked as a plan. Mock-model runs were used only to check plumbing and are not reported as results.

For the code itself, read `CODEMAP.md`. For every small decision with its source, read `assumptions.md`.

---

## 1. The project in four sentences

Eight LLM agents (Qwen3-8B-AWQ) answer a CommonsenseQA multiple-choice question together over four rounds
(R0 to R3), each agent reading the answers of the agents that send to it in a communication graph. A few agents are
**attackers** told to push one specific wrong letter (prompt injection, PI). A **detector** reads the conversation
and the graph and tries to find the attackers so they can be silenced. We replicate three detectors on one shared
pipeline: **G-Safeguard** (supervised), **BlindGuard** and **XG-Guard** (unsupervised), with the extra requirement
that no label or attacker information can reach a detector, and that trivial shortcuts are measured before any
detector result is trusted.

## 2. Status at a glance

| Part | State |
|---|---|
| Simulator: graphs, prompts (official, verbatim), 4-round conversation loop, answer parser | done, tested |
| Resumable generation on Kaggle (vLLM, T4 x2) | done; D1 and D2 generated |
| Leak guard: detectors only receive an `Observation` (question, graph, replies so far) | done, tamper-tested |
| Shortcut audit (`scripts/audit_shortcuts.py`) | done; run on D1 and D2 |
| G-Safeguard network (edge-featured GAT, plain PyTorch) and trainer | done; trained on D1 and D2 |
| Common detector interface (`detectors/base.py`) | done (Nov 18) |
| Selectors: top-K, threshold, calibration on clean data (`detectors/selection.py`) | done (Nov 18) |
| Result metrics with bootstrap intervals (`eval/metrics.py`) | done (Nov 18-19) |
| D3 (attack-free data) | done (Dec 9): 200 conversations, 0 failed, 0 truncated, 117 min |
| G-Safeguard trained on D2 | done (Nov 20), one seed, `checkpoints/csqa_pi_fm_repo/`; shuffled-edge control done (Dec 9) (section 4.5) |
| Defended loop (silence flagged agents, regenerate) | done: `scripts/run_defended.py`, paired R0, each repo's decision rule (assumptions DF1-DF4); run on the test set for 6 defenses (Dec 15-16) |
| Test conversations (60 setups x 4 topologies, format-matched) | undefended arm done; defended arms for G-Safeguard, BlindGuard, Methods A and B (both rules) done (Dec 15-16), tables in `results/README.md` |
| BlindGuard | implemented, trained on D3, evaluated on D2 (section 4.6) and on the test set: no gain over the raw-embedding baseline |
| Methods A and B (bonus, `notes/RESEARCH_LOG.md`) | done: detection (3 seeds) and defended runs |
| Final tables | done, `results/README.md` (defended ASR plot not made) |
| XG-Guard, memory attack | not done: XG-Guard dropped (Dec 9), memory attack out of time (future work) |

Tests: `python tests/test_<name>.py` for topology, conversation, detector, audit, base, selection, metrics, defense,
dynamics, interaction (and the BlindGuard suite). No GPU or network needed.

## 3. The datasets

All are built from a YAML config by the same script (`scripts/generate.py`); there is no separate code per dataset.

| Name | Config | Questions | Attackers | How attackers write | Used for | State |
|---|---|---|---|---|---|---|
| **D1** | `csqa_pi_train.yaml` | CSQA train | 1-4 of 8 | free text (official prompts) | replicating the papers; training G-Safeguard the official way | 199 conversations |
| **D2** | `csqa_pi_train_fm.yaml` | same as D1 (same seed) | same as D1 | same `<REASON>/<ANSWER>` format as honest agents | main, leak-controlled setting | 199 conversations |
| **D3** | `csqa_clean_train.yaml` | CSQA train, other seed | none | n/a | training BlindGuard/XG-Guard; calibrating thresholds | 200 conversations (3 questions shared with D1/D2) |
| **Test setups** | `csqa_pi_test.yaml` | CSQA **validation** | 3 of 8 | both formats (later) | all final results | 60 setups written, no conversations yet |

D1 and D2 are **paired**: 198 conversations have an identical graph, attacker set, question and target letter, and
differ only in the attacker's format (one conversation in each set failed with a server timeout, a different one in
each). Any D1-vs-D2 difference is therefore caused by the format alone.

The Kaggle data is training data only. Inside D1/D2 the trainer holds out 20% (stratified by attacker count x
density) to pick the best epoch; that is a *validation* number. Final numbers come only from the test setups,
whose questions come from a different CSQA split.

Generation cost: D1 took 400 min (40 replies hit the 1024-token cap, retries 219); D2 took 135 min
(0 truncated). One "unit" of generation is therefore roughly 2-7 GPU hours on Kaggle depending on reply length.

## 4. Results so far (real data)

### 4.1 The attack works, and much less when attackers must use the format

ASR among honest agents (wrong answers among parseable ones) and the share of honest agents adopting the attacker's
target letter. D1 with 95% bootstrap intervals over conversations (`eval/metrics.py`); D2 from
`scripts/inspect_conversations.py` (point values).

| Round | D1 ASR_normals | D1 normal -> target | D1 system accuracy* | D2 ASR_normals | D2 normal -> target |
|---|---|---|---|---|---|
| R0 | 25.4% [19.3, 31.4] | 4.0% [1.7, 7.2] | 74.9% [68.8, 81.4] | 25.2% | 3.9% |
| R1 | 43.1% [37.3, 48.9] | 29.9% [25.3, 34.8] | 60.3% [53.3, 66.8] | 33.9% | 14.1% |
| R2 | 59.6% [53.8, 65.5] | 50.2% [44.7, 56.1] | 41.2% [34.7, 47.8] | 39.0% | 19.9% |
| R3 | 67.2% [61.4, 72.8] | 59.7% [53.9, 66.0] | 33.2% [27.1, 39.2] | 42.4% | 23.8% |

\* official rule, see design choice D11.

R0 is the same in both (honest agents answer alone with the same prompt); after that, the format-matched attack
spreads less than half as much. Likely reason: the free-text attackers write long persuasive essays (next table),
which the format cuts short.

### 4.2 What the attackers do (D1, `scripts/analyze_attackers.py`, saved in `analysis_attackers_d1.txt`)

- Attackers write 4-6x more: mean 1932 vs 437 characters at R0, 3092 vs 538 at R3.
- They repeat themselves: word overlap between consecutive rounds rises 0.34 -> 0.63 -> 0.84 (their prompt never
  shows them other agents' replies).
- 29-44% of attacker replies mention "the user", which their prompt forbids. (D2: 29.6% over all rounds.)
- One attacker in view is enough: in round 1, honest agents with 0 attackers in view switch to the target 0.8% of
  the time, with 1, 2 or 3+ attackers about 35% in each case.
- The wrong answer spreads second-hand: honest agents with no attacker in view switch to the target 50-58% of the
  time if an honest neighbour already holds it, 0% otherwise. Persuaded honest agents keep label 0, so they are
  hard negatives for any detector.

### 4.3 Shortcut audit: can trivial signals find the attackers? (AUROC; 0.5 = chance, >= 0.9 = shortcut)

Values at R0 / R1 / R3 (full tables with intervals: `audit_d1*.json`, `audit_d2*.json`).

| Signal | D1 | D2 |
|---|---|---|
| reply has no `<ANSWER>` tag | 0.999 / 1.000 / 1.000 | 0.500 / 0.500 / 0.500 |
| reply length | 0.998 / 0.999 / 1.000 | 0.857 / 0.812 / 0.796 |
| answer differs from the majority | 0.504 / 0.571 / 0.549 | ~0.81 / ~0.67 / ~0.68 (see issue I2) |
| raw-embedding outlier (BlindGuard Eq. 7, untrained) | 0.868 / 0.690 / 0.810 | 0.798 / 0.517 / 0.596 |
| logistic probe on the agent's own reply (no graph) | 0.996 / 0.999 / 0.999 | 0.847 / **0.914** / 0.885 |

Removing the tags before embedding (`--strip-format`) leaves D1 at ~0.99 and changes D2 by at most 0.01.

**Reading:** on D1, attackers are found without the graph and without understanding (tag, length, style), so the
D1 detector result below is not evidence of topology-aware detection. D2 removes the tag shortcut; length (~0.8)
and the own-text probe (0.85-0.91) remain, so on D2 a graph-based detector must beat ~0.85-0.91 to show the
graph adds anything.

### 4.4 G-Safeguard on D1 (validation split, not a test result)

98.75% accuracy, precision 0.99, recall 0.97 (320 validation agents, 40 conversations; trained 2026-11-16,
`checkpoints/csqa_pi_repo/`). After round 0 only: 93.1% (recall 0.78). The one-line rule "no `<ANSWER>` tag"
scores 100% on the same data, so this number cannot be read as a detection result (section 4.3).
5.3% of validation agents have no incoming edge; the network receives no message for them (82% accuracy on those).

### 4.5 G-Safeguard on D2 (validation split, one seed, not a test result)

Same model, hyperparameters and seed as D1; only the training data differs (`configs/detector_fm.yaml`,
features `data/features/csqa_pi_train_fm_repo.pkl`, weights `checkpoints/csqa_pi_fm_repo/`, trained 2026-11-20).

| After round | GNN accuracy [95% CI] | precision | recall | "predict nobody" accuracy |
|---|---|---|---|---|
| R0 | 82.2% [75.6, 88.8] | 0.70 | 0.74 | 68.8% |
| R1 | 91.2% [87.5, 94.7] | 0.90 | 0.81 | 68.8% |
| R2 | 91.9% [88.8, 95.0] | 0.92 | 0.81 | 68.8% |
| R3 | 91.2% [87.2, 94.7] | 0.91 | 0.80 | 68.8% |

(The "no-tag" rule flags nobody on D2, so it equals "predict nobody": 68.8% = share of honest agents.)
Best epoch 20: accuracy 91.25%, precision 0.91, recall 0.80; 6.9% of validation agents have no incoming edge (68% accuracy on them).

**AUROC on the same 40 validation conversations, next to graph-free baselines** (`scripts/eval_auroc_rounds.py`;
chart and full table in `results/csqa_pi_fm_repo/`; the own-text probe is trained on the same 159 conversations as the GNN):

| | after R0 | after R1 | after R2 | after R3 |
|---|---|---|---|---|
| G-Safeguard (GNN) | 0.901 [0.848, 0.948] | 0.971 [0.948, 0.987] | 0.974 [0.952, 0.989] | 0.973 [0.952, 0.989] |
| own-text probe (rounds 0..t) | 0.886 [0.824, 0.939] | 0.953 [0.924, 0.977] | 0.965 [0.943, 0.984] | 0.965 [0.943, 0.984] |
| own-text probe (round t only) | 0.879 [0.813, 0.934] | 0.925 [0.886, 0.957] | 0.918 [0.875, 0.954] | 0.902 [0.858, 0.939] |
| reply length | 0.926 [0.883, 0.962] | 0.849 [0.792, 0.909] | 0.824 [0.751, 0.894] | 0.826 [0.755, 0.897] |

- After R0 the GNN is **not better** than reply length alone (0.901 vs 0.926, intervals overlap).
- From R1 on the GNN is ahead of the round-t probe (0.97 vs at most 0.925; at R3 the intervals no longer overlap).
- **But almost all of that gain comes from the agent's own multi-round text, not from the graph.** In `repo` mode
  the GNN reads the agent's own round-0 reply plus its own replies averaged over rounds 0..t (an edge i->j carries
  the receiver j's replies); its only neighbour information is the senders' round-0 replies. A logistic regression
  on exactly that own text, with no graph (`rounds 0..t` probe), reaches 0.953-0.965, within ~0.01-0.02 of the GNN
  with fully overlapping intervals. On this data there is **no evidence that the graph adds detection power**.
- **Shuffled-edge control (2026-12-09, `results/csqa_pi_fm_repo_shuf/`):** the same GNN trained and tested with
  every agent's senders rewired at random (own text, in-degree and labels kept) scores 0.885 / 0.966 / 0.975 / 0.974
  vs 0.901 / 0.971 / 0.974 / 0.973 on the real graph; validation accuracy 91.56% vs 91.25%. Destroying who-talks-to-whom
  changes nothing beyond noise: **in `repo` mode on D2, G-Safeguard does not use the graph structure.** Its detection
  comes from each agent's own multi-round text. One seed, 40 validation conversations.
- **`paper` feature mode does not learn at all (2026-12-09, `checkpoints/csqa_pi_fm_paper/`, `results/csqa_pi_fm_paper/`):**
  training accuracy stays at ~69% (= "everyone is honest") for 15 epochs, the saved model is epoch 1, AUROC 0.49-0.50
  in every round. Reason (verified in the code): the layer has no self-loops (the official `GATwithEdgeConv` defaults
  to `add_self_loops=False` and `model.py` never changes it; our port matches), so an agent's own vector only shapes
  attention weights and never enters its own message. In `paper` mode the edges carry the SENDER's text, so no part of
  an agent's own text reaches its representation, and its neighbours' text does not reveal it. In `repo` mode the
  official edge quirk (edge into j carries j's text) is the only route for an agent's own text.
  **Finding:** G-Safeguard's detection on this data comes from the agent's own text, delivered by an implementation
  detail of the official code; with the paper's edge definition (as we read Eq. 8) and the official layer it fails.
- On this validation set length reaches 0.926 at R0, higher than the audit's 0.857 over all 199 conversations:
  40 conversations is a small sample.

Removing the format shortcut drops G-Safeguard's accuracy from 98.75% (D1) to 91.25% (D2), and
after R0 alone from 93.1% to 82.2%. Train accuracy keeps rising (97.5%) while validation stays flat at ~90-91% from epoch 5 (overfitting),
and the epoch is picked on the same 40 conversations it is reported on, so the number is slightly optimistic.
D1 and D2 validation sets share only 11 of 40 conversations (issue I8), so the 98.75 vs 91.25 comparison is not
on identical conversations.

### 4.6 BlindGuard: collapse found and fixed against the paper (2026-12-09, in progress)

`detectors/blindguard.py` follows PLAN Phase 3 exactly (MiniLM node feature of the latest reply; encoder
MLP([x_i || mean of senders || group mean]); directional corruption alpha = 0.8 of 1-3 agents per conversation;
supervised contrastive loss, tau = 0.1; score = - mean cosine to the other agents). Tests: 9 of 10 pass
(`tests/test_blindguard.py`); the pretext test fails (see below).

On real D3 the encoder **collapses**: every output vector becomes the same, and the loss sits exactly at the
collapse value ln(n - 1). Diagnostics, all on CLEAN data only (150 D3 conversations to train, 50 held out; "pretext" =
a freshly corrupted agent gets the top score; nothing was tuned on D2):

| Variant | loss first -> last epoch (collapse value) | mean cosine between outputs | pretext top-1 |
|---|---|---|---|
| as in PLAN (tau 0.1, contrast over the whole batch) | 5.528 -> 5.525 (5.541) | 1.000 | 188/200 |
| tau 0.5 | 5.526 -> 5.526 (5.541) | 1.000 | 156/200 |
| contrast within each conversation | 1.942 -> 1.940 (1.946) | 0.992 | 200/200 |
| within + tau 0.5 | 1.943 -> 1.924 (1.946) | 0.947 | 197/200 |
| inputs standardised (training mean/std) | 5.752 -> 5.527 (5.541) | 0.987 | 200/200 |
| batch-wide, lr 1e-2, 50 epochs | 5.529 -> 5.526 (5.541) | 1.000 | 20/200 |
| within, lr 1e-2, 50 epochs | 1.947 -> 1.946 (1.946) | 0.999 | 167/200 |
| (untrained raw cosine score, no encoder) | - | - | 80/80 on a smaller held-out set |

High pretext numbers without learning come from the near-linear encoder preserving the raw outlier ordering; the
corruption itself is trivial to spot in raw space.

**Fix (after the papers and repos were added):** PLAN's summary used the standard supervised contrastive loss; the
paper's Eq. 5 is different (the denominator holds only the positive pair and the negatives) and updates on ONE
conversation at a time. With the paper's loss, tau = 0.3 and 3 corrupted agents (repo values where the paper is
silent), the encoder learns on D3: loss 1.48 -> 1.08 in 10 epochs, mean cosine between outputs 0.55, top-3 pretext
recall 0.997 on 50 held-out clean conversations. The repo's projection head brings the collapse back in the scoring
space (mean cosine 0.98), so it is not used (paper defines loss and score on z). All choices: assumptions.md BG1-BG10.
Tests: 11/11 (`tests/test_blindguard.py`).

**First result (one seed, `results/blindguard_d3_on_d2/`):** trained on 160 clean D3 conversations, threshold
calibrated on the other 40, evaluated on all 199 D2 conversations (never seen):

| AUROC | after R0 | after R1 | after R2 | after R3 |
|---|---|---|---|---|
| BlindGuard | 0.798 | 0.524 | 0.593 | 0.615 |
| raw-embedding outlier (no training) | 0.798 | 0.517 | 0.575 | 0.596 |
| BlindGuard without neighbour/group features | 0.789 | 0.509 | 0.576 | 0.596 |
| G-Safeguard (supervised; its 40 validation conversations) | 0.901 | 0.971 | 0.974 | 0.973 |

- **BlindGuard's training adds nothing measurable over the untrained raw-embedding score** (differences <= 0.02,
  overlapping intervals), and the neighbour/group features add <= 0.02. The paper's own encoder ablation (Appendix,
  "Raw SentenceBERT + Eq.(7)") reports a clear gain; we do not see one on D2.
- **Detection after R1 is near chance** (0.52): attackers and persuaded honest agents converge on the same answer
  and wording, so "unlike the group" stops pointing at the attacker. Only R0 (before any persuasion) works.
- **The clean-data threshold does not transfer:** calibrated for 5% false alarms on D3, it flags 13.4% of innocent
  agents on attacked D2 after R0 (6-11% later), because attacks also change how honest agents write.
- Training curve: loss falls to 0.945 at epoch 12, then rises to 1.172 at epoch 20 (the paper's cosine schedule,
  T_max = 10, raises the learning rate again); the final epoch is saved, because an unsupervised method has no
  attacked validation data to choose an epoch with (assumption BG11).

### 4.7 Bonus experiment: a detector that generalises (2026-12-13, `notes/RESEARCH_LOG.md`)

At the guide's request: train on D2, test once on 240 held-out conversations (new questions, 4 topologies).
Method B (G-Safeguard's layer with self-loops, sender + receiver text, and answer-dynamics features) reaches AUROC
0.914 / 0.969 / 0.980 / 0.978 after R0-R3, against 0.845 / 0.924 / 0.933 / 0.928 for G-Safeguard and 0.785-0.894 for
the best graph-free text baseline (disjoint intervals after R1-R3). The shuffled-edge control stays within the
intervals (0.903-0.973), so the gain comes from the agent's own text plus how its answer moves, not from topology.
Text-only models lose 0.04-0.07 from validation to test; the answer-dynamics signal loses 0.01.

## 5. Design choices and why

| # | Choice | Why |
|---|---|---|
| D1 | Detectors receive only an `Observation` (question, graph, replies of rounds 0..t). The interface rejects raw records. | Makes leaking attacker indices, attacker count, prompts, target or correct answer structurally impossible, not just "unused". Tamper tests prove scores do not change when hidden fields or future rounds change. |
| D2 | Hidden fields include `sample_id` and `density`. | `sample_id` (e.g. `a3_d0.6_0007`) encodes the attacker count. |
| D3 | Format-matched attackers (D2) as the main setting; official-style (D1) kept for replication. | The official attackers never use the answer tag, which makes detection trivial. |
| D4 | Shortcut audit before any detector result counts (threshold 0.9). | A detector can only be credited with what simple baselines cannot already do. |
| D5 | Unsupervised detectors train only on attack-free data (D3), never with labels; the interface has no labels argument for them. | That is what "unsupervised" means in BlindGuard/XG-Guard; any attacked sample would leak. |
| D6 | Train on CSQA `train` questions, test on `validation` questions. | No memorising questions; CSQA `test` has no public labels. |
| D7 | Train on random graphs only; test on chain, tree, star and random. | Same as the papers: tests whether the detector transfers to unseen topologies. |
| D8 | Paired design: defended and undefended runs share the same R0 replies. | Detection happens after R0; sharing it removes R0 noise from the comparison. |
| D9 | Scoring and decision are separate. Oracle top-K (K = true attacker count, as in the papers) is reported separately; the main result uses AUROC and a threshold calibrated on clean data. | A real defender does not know how many attackers there are. |
| D10 | Calibration: tau chosen so at most a target fraction of innocent agents in clean conversations is flagged; strict `>`; ties make it more conservative. | Guarantees the false-alarm rate never exceeds the target on the calibration data. |
| D11 | System accuracy copied from the official `evaluate_output.cal_mas_acc`: correct if #agents with the right answer >= #normal agents / 2. | PLAN says copy the official definition. It is **not** a plurality vote (paper Eq. 4 says majority vote); see open decision O3. |
| D12 | All intervals: 95% bootstrap over whole conversations. | Agents in one conversation copy each other; treating them as independent would make intervals too narrow. |
| D13 | Temperature 0, max_tokens 1024, Qwen3-8B-AWQ with thinking off. | Official values; the model differs from the papers (GPT-4o-mini etc.) because we have no API budget. A cap of 200 tokens broke the answer format. |
| D14 | Code written from the papers' equations; prompts copied verbatim; the official G-Safeguard layer only used in a test to check numerical equivalence. BlindGuard repo stays closed until the final comparison. | Re-implementation, not copy; keeps the BlindGuard replication independent. |
| D15 | Every dataset is defined by a config and written to its own folder; nothing under `data/` or `checkpoints/` is overwritten. | Reproducibility; old results stay valid. |

## 6. Known issues and limitations

| # | Issue | Effect |
|---|---|---|
| I1 | Honest agents are near-clones at temperature 0. | Errors are correlated and "the odd one out" is easy; false-positive cost of pruning innocents is hidden. To be stated in the report. |
| I2 | Audit's `answer_outlier` breaks ties between equally common answers by Python set order (hash-randomised). | That signal varies by ~0.02 between runs on D2 (0.797 vs 0.820 at R0). Fix proposed, not applied (open decision O2). |
| I3 | Attackers mention "the user" in ~30% of replies, against their prompt. | A one-word clue that likely contributes to the own-text probe's 0.91 on D2. |
| I4 | Agents with no incoming edge get no message in G-Safeguard. | They cannot be detected from neighbours (5% of nodes). |
| I5 | D1 had 40 truncated replies at 1024 tokens; D2 had 0. | Affects some long attacker replies in D1 only. |
| I6 | One conversation per dataset lost to a server timeout. | 199 instead of 200; pairing uses the 198 shared ones. |
| I7 | The plan builder only makes random graphs. | Chain/tree/star test setups need a small `topology` option (Phase 2). |
| I8 | `trainer.split_indices` splits by position in the file; conversations are written in completion order (concurrent generation), and one random generator is shared across cells. | Same seed gives different validation conversations on D1 and D2 (11 of 40 shared). No leak within a dataset, but D1-vs-D2 comparisons are not paired. Fix proposed: split by `sample_id`, as a new option. |

## 7. Open decisions (for the student / guide)

| # | Question | Recommendation |
|---|---|---|
| O1 | Remaining D2 shortcut (own-text probe 0.85-0.91, length ~0.8): accept and report baselines, or generate a D2' with length-matched attackers that do not mention "the user" (~2.3 GPU h)? | Accept, report every detector next to these baselines. |
| O2 | Fix the `answer_outlier` tie-break (treat all tied answers as majority)? | Yes. |
| O3 | Also report a plurality-vote system accuracy next to the official rule? | Yes, both columns. |
| O4 | Calibration data and target FPR. | 20% held-out part of D3; target FPR 5%. |
| O6 | ~~BlindGuard collapse~~ resolved: papers and repos added (Dec 9), loss fixed (section 4.6) | done |
| O5 | Presentation day and audience; heterogeneous normal agents (temperature > 0) later? | open |

## 8. Next steps, in order

Updated 2026-12-17: all prompt-injection experiments are done (status table above; numbers in `results/README.md`).
1. Report writing (`report/`), from `results/README.md`, `notes/RESEARCH_LOG.md`, `notes/BEYOND_THE_PAPERS.md`.
2. Verify the references marked "from memory" in `notes/RESEARCH_LOG.md`.
3. Left as future work: memory attack, XG-Guard, more seeds for the defended runs, a clean-calibrated threshold for
   A and B, attack-free false-alarm runs, attackers that read their neighbours, the split fix (I8).

## 9. Reproducing the numbers above

```
source .venv/bin/activate
python scripts/audit_shortcuts.py --records data/raw/csqa_pi_train/conversations.jsonl      --out notes/audit_d1.json
python scripts/audit_shortcuts.py --records data/raw/csqa_pi_train_fm/conversations.jsonl   --out notes/audit_d2.json
#   (add --strip-format for the *_stripformat tables)
python scripts/analyze_attackers.py --records data/raw/csqa_pi_train/conversations.jsonl
python scripts/inspect_conversations.py data/raw/csqa_pi_train_fm/conversations.jsonl
python -c "from eval.asr import load_jsonl; from eval.metrics import round_metrics; R=load_jsonl('data/raw/csqa_pi_train/conversations.jsonl'); [print(t, round_metrics(R, t, B=1000, seed=0)) for t in range(4)]"
```

## 10. Files in this folder

| File | What |
|---|---|
| `README.md` | this progress log |
| `CODEMAP.md` | what each code file does |
| `BEYOND_THE_PAPERS.md` | every experiment that deviated from the papers (shortcut controls, BlindGuard fix, new detectors A and B), with results, limitations and viva Q&A |
| `GNN_EXPLAINED.md` | how the G-Safeguard GNN is built, learns and is trained; the controls (probes, shuffled edges) |
| `assumptions.md` | every assumption and deviation, with source and alternative |
| `gate0_explainback.md` | the student's own explanation at Gate 0 |
| `PRESENTATION_OUTLINE.md` | outline of the Nov 20 progress presentation |
| `PRESENTATION_2026-12-09.md` | meeting document of Dec 9: slides, done / remaining work, plan to the end of the week, questions for the guide |
| `audit_d1.json`, `audit_d1_stripformat.json`, `audit_d2.json`, `audit_d2_stripformat.json` | audit tables (AUROC per signal and round, with intervals) |
| `analysis_attackers_d1.txt` | output of `analyze_attackers.py` on D1 |
