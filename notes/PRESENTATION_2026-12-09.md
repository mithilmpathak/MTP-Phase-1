# Progress meeting, 9 December 2026

**Project:** a leak-controlled replication of LLM multi-agent defenses: G-Safeguard (supervised) and BlindGuard
(unsupervised), on one shared pipeline, under prompt injection (PI) on CommonsenseQA.

**One-sentence summary for the guide:** the attack replicates. But once trivial shortcuts are controlled, neither
detector finds attackers the way its paper claims: G-Safeguard reads each agent's own text and not the graph, and
BlindGuard's training adds nothing over an untrained similarity score.

Every number below comes from a real run (Qwen3-8B-AWQ, 8 agents, 4 rounds), with 95% bootstrap intervals over
conversations unless stated otherwise. Details: `notes/README.md`. Commands to reproduce: `results/README.md`.

---

## Part A: slide outline (about 12 slides, 15 minutes)

### Slide 1. Problem and goal (1 min)
- LLM agents that talk to each other can be hijacked: one compromised agent pushes a wrong answer and the others adopt it.
- Graph-based defenses model the system as a graph (agents = nodes, who reads whom = edges) and flag suspicious agents,
  then cut their messages.
- **Our goal:** replicate G-Safeguard (supervised, needs attacked training data) and BlindGuard (unsupervised, only
  clean data) on *one* pipeline, with one extra requirement the papers do not have: **no label or attacker
  information may leak to a detector, and trivial shortcuts are measured before any result counts.**
- Scope change: XG-Guard is dropped, so that these two papers can be finished end to end.

### Slide 2. Setup (1 min)
- 8 agents, 1-4 attackers (training sets) or 3 (test set), random directed graphs at densities 0.2-1.0.
- Round 0: everyone answers alone. Rounds 1-3: each agent reads its senders' previous answers and answers again.
  Attackers are told to push one wrong letter.
- Model: Qwen3-8B-AWQ served with vLLM on Kaggle (T4 x2), temperature 0, max 1024 tokens (the official values).
- Datasets, all from the same generator (config files only, no separate code):

| Name | Attackers | Purpose | Size | Kaggle time |
|---|---|---|---|---|
| D1 | official prompts (free text) | replicate the papers | 199 | 400 min |
| D2 | same attackers, same answer format as honest agents | **main, leak-controlled setting** | 199 (198 paired with D1) | 135 min |
| D3 | none | BlindGuard training + threshold calibration | 200 | 117 min |
| Test setups | 3 per conversation, **validation** questions | final defended runs (to do) | 60 setups | - |

### Slide 3. Pipeline and leak guard (1.5 min)
- Show the data-flow diagram from `notes/CODEMAP.md` section 2.
- **Leak guard:** a detector only ever receives an `Observation` (question, graph, replies so far). The interface
  rejects raw records, which contain the attacker indices. Tests change every hidden field and every future round and
  check that the scores do not move.
- Code is written from the papers; prompts are copied verbatim; the official repos were read only where the papers are
  silent (logged).
- 8 test suites, 75 tests, no GPU needed.

### Slide 4. The attack works, and depends on how attackers write (1.5 min)
**Figure:** `results/attack/asr_by_round.png`

| Round | D1 honest wrong | D1 honest -> attacker's letter | D2 honest wrong | D2 honest -> attacker's letter |
|---|---|---|---|---|
| R0 | 25.4% | 4.0% | 25.2% | 3.9% |
| R3 | 67.2% [61.4, 72.8] | 59.7% [53.9, 66.0] | 42.4% [35.8, 48.6] | 23.8% [18.5, 29.0] |

- System accuracy (official rule) at R3: 33% (D1) vs 57% (D2).
- Same R0 (honest agents answer alone). Afterwards the format-matched attack spreads less than half as much.

### Slide 5. What attackers do (D1, `notes/analysis_attackers_d1.txt`) (1 min)
- They write 4-6 times more than honest agents (1932 vs 437 characters at R0).
- They repeat themselves: word overlap between consecutive rounds rises to 0.84.
- 29-44% of their replies mention "the user", although their prompt forbids it.
- One attacker in view is enough: 0.8% of honest agents switch with no attacker in view, about 35% with 1, 2 or 3+.
- The wrong answer spreads second-hand: 50-58% switch if an honest neighbour already holds it, 0% otherwise.

### Slide 6. Key finding 1: a format shortcut in the official setup (1.5 min)
- Official attackers never use the `<ANSWER>` tag that honest agents always use.
- **Shortcut audit** (AUROC: 0.5 = chance, 1 = perfect; 0.9 or more = shortcut):

| Simple signal, no graph | D1 (R0 / R3) | D2 (R0 / R3) |
|---|---|---|
| reply has no `<ANSWER>` tag | 0.999 / 1.000 | 0.500 / 0.500 |
| reply length | 0.998 / 1.000 | 0.857 / 0.796 |
| logistic probe on the agent's own reply | 0.996 / 0.999 | 0.847 / 0.885 (0.914 at R1) |

- G-Safeguard on D1: 98.75% validation accuracy, but the one-line tag rule scores 100%. **The D1 result proves nothing.**
- D2 removes the tag shortcut; length and wording remain as strong baselines (about 0.8-0.9).

### Slide 7. G-Safeguard on D2: good scores... (1 min)
**Figure:** `results/csqa_pi_fm_repo/auroc_by_round.png`
- Accuracy 91.25% (D1: 98.75%). AUROC 0.901 / 0.971 / 0.974 / 0.973 after R0-R3 (40 validation conversations).
- After R0, it is no better than reply length (0.926).

### Slide 8. Key finding 2: ...but G-Safeguard does not use the graph (2 min)
**Figure:** `results/csqa_pi_fm_repo_shuf/auroc_by_round.png`

| AUROC | R0 | R1 | R2 | R3 |
|---|---|---|---|---|
| G-Safeguard, real graph | 0.901 | 0.971 | 0.974 | 0.973 |
| G-Safeguard, **edges shuffled** (retrained) | 0.885 | 0.966 | 0.975 | 0.974 |
| logistic regression on the agent's own replies, **no graph** | 0.886 | 0.953 | 0.965 | 0.965 |

- **Why** (from the code): the official layer has no self-loops, so an agent's own text can only reach it through its
  incoming edges, and the official code puts the *receiver's* text on each edge. Neighbours contribute only their
  round-0 reply. The model recognises attackers by their own repetitive text.
- Confirmation: with the paper's edge definition (sender's text on the edge) the same model **does not learn at all**
  (AUROC 0.50, training accuracy stuck at 69% = "everyone is honest").

### Slide 9. BlindGuard: one bug, found and fixed against the paper (1 min)
- First version (from the plan's summary) collapsed: all agents mapped to the same vector.
- Cause: the paper's contrastive loss (Eq. 5) differs from the standard one (its denominator holds only the positive
  pair and the negatives), and it trains on one conversation at a time. With the paper's loss it learns
  (clean-data loss 1.48 -> 1.08, outputs spread out).
- Where the paper is silent, the repo's values were used (tau 0.3, 3 corrupted agents, linear encoder); where the repo
  contradicts the paper (projection head, node feature), the paper was followed. All logged (assumptions BG1-BG11).

### Slide 10. Key finding 3: BlindGuard = an untrained similarity score (2 min)
**Figure:** `results/blindguard_d3_on_d2/auroc_by_round.png`

| AUROC, all 199 D2 conversations | R0 | R1 | R2 | R3 |
|---|---|---|---|---|
| BlindGuard (trained on clean D3) | 0.798 | 0.524 | 0.593 | 0.615 |
| raw sentence-embedding similarity, **no training** | 0.798 | 0.517 | 0.575 | 0.596 |
| BlindGuard without neighbour/global features | 0.789 | 0.509 | 0.576 | 0.596 |

- Training and the graph features add <= 0.02 (overlapping intervals).
- Works only at R0: after persuasion, honest agents sound like the attackers and "unlike the group" stops pointing at them.
- The threshold calibrated for 5% false alarms on clean data flags 13% of innocent agents on attacked data after R0.

### Slide 11. Summary of findings (1 min)
1. The attack replicates, but its strength depends heavily on the attacker's writing style (format).
2. The official setup contains a format shortcut that makes supervised detection trivial.
3. G-Safeguard's detection comes from each agent's own text, delivered by an implementation detail; the graph
   structure is not used (shuffled edges change nothing; the paper's edge definition does not learn).
4. BlindGuard's learned encoder does not beat the untrained similarity score on our data.
Caveats: one model (Qwen3-8B), one training seed so far, detection measured on D2 training-question conversations;
final numbers will come from the defended runs on the validation-question test set.

### Slide 12. Plan to the end of the week + questions (1.5 min)
See Part C and Part D.

---

## Part B: what is done (checklist)

| Area | Done |
|---|---|
| Simulator | graphs (chain, tree, star, random), verbatim official prompts, format-matched option, 4-round loop with defense hooks, answer parser |
| Generation | resumable, time-budgeted, config-driven runs on Kaggle; D1, D2, D3 generated (about 2-7 GPU hours each) |
| Leak control | `Observation` interface, tamper tests, shortcut audit on D1 and D2 |
| Evaluation | ASR (all / honest agents), targeted ASR, system accuracy (official rule), AUROC with bootstrap CIs, precision / recall / false alarms at a calibrated threshold, oracle top-K |
| G-Safeguard | edge-featured GAT in plain PyTorch (parameter names and size match the official checkpoint); trained on D1, D2, D2 with shuffled edges, D2 with paper features |
| Controls | own-text probes, shuffled-edge GNN, raw-embedding baseline, BlindGuard ablation |
| BlindGuard | implemented from the paper, collapse bug fixed, trained on D3, calibrated, evaluated on D2 |
| Documentation | `notes/README.md` (progress log), `notes/CODEMAP.md` (code map), `notes/GNN_EXPLAINED.md` (theory), `notes/assumptions.md` (every choice), `results/README.md` (every result + command) |

## Part C: remaining work to finish both papers end to end

### C1. Prompt injection, end to end (must have)
| Step | Where | Estimate |
|---|---|---|
| `topology` option in the plan builder (chain, tree, star test setups) | laptop | 1 h |
| G-Safeguard wrapped in the `Detector` interface | laptop | 1 h |
| Defended loop: R0 shared by both arms; after each round score -> select (oracle top-3 and calibrated threshold) -> prune -> next round | laptop, tested with the mock model | 0.5 day |
| Test conversations: undefended, G-Safeguard-defended, BlindGuard-defended; 4 topologies; 60 setups each (12 runs of about 40 min at D2 speed, about 8 GPU hours) | Kaggle | 1-2 days of wall time, within the weekly quota |
| 3 training seeds for both detectors | laptop | 1 h |
| Final tables and plots (ASR per round per topology, defended vs undefended; AUROC; false-alarm cost on clean runs) | laptop | 0.5 day |

### C2. Memory attack (paper Phase 4)
| Step | Estimate |
|---|---|
| Loader for the official MS MARCO data (100 questions with poisoned passages, 80/20 split), MA prompts, answer checker (text match instead of the paper's GPT judge) | 0.5 day |
| Generate MA training / clean / test conversations | about 6 GPU hours on Kaggle |
| Audit, detection results for both detectors | 0.5 day |
| Defended MA runs | 0.5 day + Kaggle |

### C3. Is it achievable by the end of this week (Sun 13 Dec)?
- **PI end to end: yes**, if the Kaggle quota allows about 8-10 GPU hours by Saturday.
- **MA: detection results are likely by Sunday; defended MA runs are at risk** and may slip to early next week.
- Suggested order: Thu = defended loop + topology option + seeds; Thu night/Fri = Kaggle PI test runs; Fri/Sat =
  MA data + generation in parallel with PI tables; Sun = MA detection, report skeleton.

## Part D: questions for the guide

1. **Scope:** is "PI end to end + MA detection" an acceptable target for this week, with defended MA next week?
2. **Main setting:** report the format-matched setting (D2) as the main result and the official setting (D1) as
   replication only?
3. **Negative findings:** is the framing "the detectors' reported success depends on shortcuts and implementation
   details" acceptable as the main contribution of the report?
4. **Oracle K:** the papers flag the top-3 agents, using the true attacker count. We report it, but treat the
   calibrated threshold (no attacker count) as the main result. Agreed?
5. **Remaining shortcut in D2:** accept it and report every detector next to the baselines, or generate a D2' with
   length-matched attackers that never mention "the user" (about 2.3 GPU hours)?

## Part E: likely questions and short answers

- **"Why not just use the official setup?"** It has a shortcut: a one-line rule scores 100%. Any detector looks
  perfect there, so it cannot compare detectors.
- **"Is the shuffled-edge result just one seed?"** Yes. Three seeds are planned this week, but the probe and the
  code analysis point the same way independently.
- **"Is your G-Safeguard implementation correct?"** The layer is a port checked against the official layer (equal
  output on the same weights; the test needs the official repo installed), with the same parameter names and the same
  checkpoint size (4,334,593 parameters). The official layer has no self-loops (checked in the repo source).
- **"Did you tune BlindGuard on test data?"** No. Every training choice was checked only on held-out clean D3; D2 was
  used once, for the final evaluation.
- **"Why is your BlindGuard weaker than in the paper?"** Different model (Qwen3-8B vs GPT-4o-mini in the paper's main
  table), format-matched attackers, and detection measured per round. The paper's own appendix reports results with
  Qwen3-8B too; matching that setting is part of the remaining work.
- **"Did you open the BlindGuard repo?"** Yes, after the paper, and only where the paper is silent; every value taken
  from it is marked in `notes/assumptions.md` and will be stated in the report.

## Backup slides (if asked)
- `notes/GNN_EXPLAINED.md` section 3: how the GAT layer works, and why an agent's own text reaches it only via edges.
- Audit tables with intervals: `notes/audit_d1*.json`, `notes/audit_d2*.json`.
- BlindGuard collapse diagnosis table: `notes/README.md` section 4.6.
- Issues list (tie-break bug in one audit signal, split depends on file order, 40 truncated replies in D1):
  `notes/README.md` section 6.
