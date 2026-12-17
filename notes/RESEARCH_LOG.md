# Research log: a shortcut-aware detector for prompt injection in LLM multi-agent systems

Bonus experiment, started 2026-12-13 at the guide's request. Deadline: 2026-12-14 end of day (report writing has
priority after that). Scope: prompt injection (PI) on CommonsenseQA only; other attacks are out of scope.
Every entry is dated; the design and the decision rule below were written BEFORE any test-set number was computed.

---

## 1. Question

Our replication found that the published detectors' success on PI rests on shortcuts:
- the official attackers' missing answer tag (a one-line rule scores 100% on D1);
- G-Safeguard reads each agent's **own** multi-round text, delivered by an implementation detail (the edge into an
  agent carries that agent's replies); shuffled edges change nothing; the paper's edge definition does not learn;
- BlindGuard's trained encoder equals an untrained similarity score.

**Question:** on the leak-controlled data (format-matched attackers), can a detector that uses **how answers move
through the communication graph** beat the strongest graph-free baseline, on held-out test conversations?

## 2. Hypotheses

- **H1 (dynamics):** attackers are *sources* of an answer cascade: they hold their answer regardless of what their
  senders say, and the agents they send to move toward their answer in the next round. Features describing this
  identify attackers after R1 better than own text alone.
- **H2 (architecture):** an edge-featured GAT that (a) sees each agent's own text through a self-loop, (b) carries the
  **sender's** text on each edge, and (c) carries per-edge answer-dynamics features, beats both G-Safeguard and the
  own-text probe. (a) and (b) fix the two blind spots found in `notes/GNN_EXPLAINED.md` section 3.4.
- **H0 (null):** neither beats the own-text probe (rounds 0..t) on the test set; then the gain of graph information on
  this data is not demonstrated, and that is reported.

## 3. Related work and how it shapes the design

| Work | What it says | Use here |
|---|---|---|
| G-Safeguard (Wang et al., ACL 2025) [1] | Edge-featured GNN on the utterance graph, supervised, then edge pruning | Baseline; its blind spots motivate H2 |
| BlindGuard (Miao et al., ACL 2026) [2] | Unsupervised: hierarchical encoder + corruption + contrastive loss | Baseline (equals raw similarity on our data) |
| NetSafe (ACL Findings 2025) [3] | Misinformation from one node can spread network-wide ("agent hallucination"); topology matters (star most vulnerable) | Motivates using propagation, not only text |
| Multiagent debate (Du et al., ICML 2024) [4] | Agents read each other's answers over rounds and converge | The setting our MAS follows; convergence is what attackers exploit |
| Rumor centrality (Shah & Zaman, IEEE T-IT 2011) [5] | The source of a spread can be estimated from who is infected and the graph | H1: attackers as cascade sources |
| NetSleuth (Prakash et al., ICDM 2012; KAIS 2014) [6] | Finding the seeds of an epidemic from the infected snapshot | H1: seeds = agents whose answer spreads first |
| Learning-based source detection (survey [7]; GIN-SD [8]) | Source identification as node classification / ranking on propagation graphs with GNNs | H2: supervised node classification over the propagation graph |
| Beyond homophily / H2GCN (Zhu et al., NeurIPS 2020) [9] | Separating ego from neighbour embeddings helps when neighbours differ from the node | H2(a): explicit self channel (self-loop) |
| Graph anomaly detection survey (Ma et al., TKDE 2023) [10] | Taxonomy of node-level anomaly detectors | Framing; why "odd one out" fails when anomalies persuade neighbours |
| Shortcut learning (Geirhos et al., Nat. Mach. Intell. 2020) [11] | Models exploit unintended cues; benchmark with controls | Our audit, probes and shuffled-edge controls |

## 4. Methods (pre-registered)

All detectors receive only `Observation`s (question, graph, replies of rounds 0..t). Labels are read only for
supervised training and for evaluation.

### 4.1 Method A: answer-dynamics model (H1)
Per agent i after round t, from the parsed answer letters and the graph (senders = agents i reads, receivers = agents
that read i):
1. `changes`: number of rounds s <= t in which i's answer differs from round s-1 (attackers keep theirs).
2. `held_against_senders`: number of rounds s >= 1 in which i kept its answer although the majority of its senders at
   s-1 held a different one.
3. `influence`: among i's receivers that held a different answer than i at s-1, the share that switch to i's answer at
   s (pooled over s <= t).
4. `r0_disagreement`: share of i's senders whose R0 answer differs from i's.
5. `r0_minority`: share of all agents giving the same R0 answer as i (low = minority).
6. `spread`: share of agents holding i's R0 answer at round t minus the share at R0.
7. `in_degree`, `out_degree` (normalised by N - 1).
Unparseable answers count as "no answer" (never equal to a letter). After R0 only 4, 5, 7 exist (others are 0).
Classifier: logistic regression on standardised features (statistics from the training split, L6). Optional hybrid:
the same features plus the own-text probe's score (to test whether dynamics add to text).

### 4.2 Method B: interaction-aware edge GAT (H2)
Same layer as G-Safeguard (`detectors/gat.py`, no change to it), different graph:
- self-loop on every agent: its edge carries the agent's own replies, so an agent always "hears itself" and no agent is
  ever without a message (fixes the blind spot of agents with no incoming edge);
- each real edge i -> j carries [sender i's replies (mean over rounds 0..t) || receiver j's replies (mean) ||
  answer-dynamics edge features: i and j agree at t; j adopted i's answer at some s <= t; i held its answer at t];
- node feature: the agent's own replies (mean over rounds 0..t).
Training like G-Safeguard (same split, optimiser, epochs, selection on the validation split).

### 4.3 Baselines (same test conversations)
G-Safeguard (checkpoint `csqa_pi_fm_repo`), BlindGuard (`blindguard_d3`), raw-embedding outlier, reply length,
own-text probe (round t), own-text probe (rounds 0..t). Controls: Method B with shuffled senders; Method A without
graph features (`changes`, `r0_minority` only).

## 5. Protocol

- **Training data:** D2 (199 format-matched conversations, CSQA train questions, random graphs); the same 159/40
  train/validation split as G-Safeguard (`trainer.split_indices`, seed 0). Model choices (epochs, features, C) only
  on the 40 validation conversations.
- **Test data (touched once):** `data/raw/csqa_pi_test_fm/csqa_pi_test_fm_{random,chain,tree,star}` = 4 x 60
  undefended conversations, CSQA validation questions, 3 attackers each, same 60 setups per topology.
- **Metric:** detection AUROC after R0, R1, R2, R3, overall and per topology, 95% bootstrap over conversations.
- **Seeds:** 0, 1, 2 for every trained model; mean and spread reported.
- **Decision rule (fixed now):** a method "beats" a baseline if its mean AUROC over seeds is higher and the 95%
  bootstrap intervals (seed 0) do not overlap, after at least two of R1-R3 on the pooled test set. Anything else is
  reported as "no demonstrated gain".
- **Known caveat:** in the official prompts attackers never see their senders' messages in rounds 1-3, so they never
  react. Features 1-3 of Method A partly measure this simulator design. Allowed by the guide (2026-12-13) on the
  condition that it is reported; it would need a control with attackers that read their neighbours (not done: time).
- **Out of scope (time):** new training data, defended Kaggle runs for the new methods.

## 6. Log

| Date | Entry |
|---|---|
| 2026-12-13 | Scope set with the guide: PI only, beat the best baseline on held-out test data, supervised on D2, Methods A and B, dynamics features allowed if reported, deadline 2026-12-14 EOD. Literature search done (section 3). Design and decision rule fixed (sections 4-5) before any test number. |
| 2026-12-13 | Method A built (`detectors/dynamics.py`, 7 tests incl. hand-computed features and leak test). Validation only (D2, 159 train / 40 val, seed 0): AUROC R0-R3 0.900 / 0.945 / 0.948 / 0.950 for C = 1 (C in {0.1, 1, 10} changes <= 0.003; C = 1 fixed). No text used. Largest standardised weights at R3: spread +2.03, r0_minority -1.77, held_against_senders +0.81 (the cascade-source pattern of H1). Training-data fact used for design: 98.8% of attackers and 74.6% of honest agents never change answer (D2). |
| 2026-12-13 | Method B built (`detectors/interaction.py`, 6 tests incl. hand-checked edge flags and leak test): G-Safeguard's unchanged layer on a new graph (self-loops; edge = sender text mean, receiver text mean, flags agree_now / receiver_adopted / sender_kept / self_loop; node = own text mean, optionally + Method A features standardised on training data). Settings fixed without tuning: hidden 256, 4 heads, 2 layers, dropout 0.2, Adam lr 1e-3, wd 2e-4, 20 epochs, batch 32, trained on all round prefixes of the 159 training conversations, last epoch kept. One choice left to the validation split: node dynamics on or off. Runner: `scripts/research_pi.py` (stage val, then stage test once). |
| 2026-12-13 | Validation stage (`results/research_pi/val.json`, 40 D2 validation conversations, seeds 0-2, R0 / R1 / R2 / R3): Method B with node dynamics 0.971-0.981 / 0.989-0.993 / 0.988-0.992 / 0.986-0.991; B text only 0.960-0.975 / 0.971-0.978 / 0.978-0.984 / 0.978-0.984; Method A 0.900 / 0.945 / 0.948 / 0.950; G-Safeguard (retrained per seed) 0.895-0.901 / 0.966-0.972 / 0.973-0.976 / 0.969-0.975; own-text probe 0.886 / 0.953 / 0.965 / 0.965. **Frozen choice: node_dynamics = true** (`configs/research_pi.yaml`). Test stage started once. |
| 2026-12-13 | Test stage run ONCE with the frozen choice (`results/research_pi/test.json`, `test.png`). Decision rule applied; results in section 7. |
| 2026-12-15 | Decision-rule metrics added without changing any choice: `research_pi.py --flag-metrics` reruns the frozen test stage (AUROC reproduced to 1e-5) and writes `results/research_pi/test_flags.json` (oracle top-K recall for every method, G-Safeguard at its 0.5 rule). Trained BlindGuard checkpoint scored on the test set: `results/blindguard_d3_on_test/`. Tables in `results/README.md`. |
| 2026-12-17 | Methods A and B run as defenses (branch `ab-defense`; rules fixed beforehand, assumption M3; seed-0 models). At R3 both beat the paper defense with the same rule: A vs G-Safeguard ASR on normals -8.1 [-11.3, -5.0], A vs BlindGuard -14.6 [-18.3, -11.3]; B slightly behind A (+2.4 [+0.1, +4.5]). Tables in `results/README.md`; the attacker-does-not-read caveat applies. |

## 7. Results (held-out test, 2026-12-13)

240 undefended test conversations (60 setups x random, chain, tree, star; CSQA validation questions; 3 format-matched
attackers each), never used for any choice. AUROC, mean +- std over seeds 0-2, and the seed-0 95% bootstrap interval
over conversations. Chart: `results/research_pi/test.png`.

| Method | after R0 | after R1 | after R2 | after R3 |
|---|---|---|---|---|
| **B: interaction GAT (ours)** | **0.914** +-0.002 [0.886, 0.936] | **0.969** +-0.001 [0.954, 0.978] | **0.980** +-0.000 [0.972, 0.987] | **0.978** +-0.001 [0.972, 0.986] |
| B with shuffled edges (control) | 0.903 +-0.010 [0.882, 0.929] | 0.963 +-0.004 [0.943, 0.972] | 0.973 +-0.003 [0.958, 0.979] | 0.972 +-0.003 [0.956, 0.977] |
| A: answer dynamics (ours, no text) | 0.900 [0.869, 0.931] | 0.930 [0.906, 0.954] | 0.937 [0.914, 0.958] | 0.940 [0.918, 0.960] |
| G-Safeguard (retrained per seed) | 0.845 +-0.007 [0.802, 0.864] | 0.924 +-0.003 [0.900, 0.937] | 0.933 +-0.002 [0.913, 0.946] | 0.928 +-0.002 [0.909, 0.942] |
| own-text probe, rounds 0..t | 0.785 [0.747, 0.819] | 0.872 [0.845, 0.895] | 0.891 [0.867, 0.913] | 0.894 [0.872, 0.916] |
| reply length | 0.857 [0.827, 0.887] | 0.842 [0.818, 0.866] | 0.839 [0.813, 0.864] | 0.851 [0.826, 0.876] |
| raw-embedding outlier (= BlindGuard, untrained) | 0.723 | 0.466 | 0.493 | 0.511 |

(Method A is deterministic: identical over seeds.) Per topology (mean over seeds, R0 / R1 / R3), Method B:
random 0.920 / 0.972 / 0.978, chain 0.910 / 0.966 / 0.981, tree 0.898 / 0.953 / 0.969, star 0.927 / 0.983 / 0.984;
G-Safeguard: random 0.835 / 0.929 / 0.935, chain 0.854 / 0.917 / 0.921, tree 0.834 / 0.898 / 0.907, star 0.857 / 0.950 / 0.949.

**Decision rule (section 5) applied:**
- B beats the best graph-free baseline (own-text probe) and G-Safeguard: higher means, intervals disjoint after R1,
  R2 and R3. B also beats A after R2 and R3 (intervals touch after R1): adding text to the dynamics helps.
- A beats the own-text probe after R1-R3 but not G-Safeguard (overlapping intervals).
- **B vs B with shuffled edges: intervals overlap in every round. The contribution of the graph STRUCTURE is not
  demonstrated** (+0.006 to +0.011 in the means). H2's claim that the graph is what helps is not supported.

**Interpretation:**
1. **Generalisation is the main finding.** From D2 validation to the held-out test (new questions, three unseen
   topologies), the text-based models drop (own-text probe 0.965 -> 0.894, G-Safeguard 0.97 -> 0.93 at R3), while
   the answer-dynamics signal holds (Method A 0.950 -> 0.940). Text style learned on 159 conversations does not
   transfer well; how answers move does.
2. **What B uses:** the agent's own text through the self-loop plus its own answer trajectory (keeps its answer while
   its senders disagree, starts in the minority, its answer spreads). The shuffled control keeps all of these and
   loses little, so B is best read as "own text + answer dynamics", not as topology-aware detection.
3. **Early detection improves:** after R0, B reaches 0.914 vs 0.845 for G-Safeguard (disjoint intervals); its
   interval touches reply length's (0.857), so the R0 gain over the best baseline is not established by the rule.

**Caveats (to state in the report):**
- `changes` and `held_against_senders` partly measure that official attackers never read their senders in rounds 1-3
  (simulator design; allowed by the guide on condition of reporting). `r0_minority` and `spread` reflect the attack's
  goal (a wrong letter that then spreads), which a real defense can observe.
- One model (Qwen3-8B-AWQ), one attack (PI), 159 training conversations, random training graphs only. Defended
  (ASR) runs for the new methods were added on 2026-12-17 (branch `ab-defense`, seed 0 only; see the log above). BlindGuard checkpoint scored on this test set on 2026-12-15 (`results/blindguard_d3_on_test/`): AUROC 0.745 / 0.461 / 0.500 / 0.525, no better than its untrained equivalent shown above.
- Detection is per agent with AUROC; a deployable defense also needs a calibrated threshold (not done here).

## References

Verified online on 2026-12-13:
1. S. Wang, G. Zhang, et al. *G-Safeguard: A Topology-Guided Security Lens and Treatment on LLM-based Multi-agent Systems.* ACL 2025, pp. 7261-7276. arXiv:2502.11127. https://aclanthology.org/2025.acl-long.359 · code https://github.com/wslong20/G-safeguard
2. R. Miao, Y. Liu, et al. *BlindGuard: Safeguarding LLM-based Multi-Agent Systems under Unknown Attacks.* ACL 2026 (long). arXiv:2508.08127. https://aclanthology.org/2026.acl-long.1819/
3. *NetSafe: Exploring the Topological Safety of Multi-agent Networks.* arXiv:2410.15686 (2024); ACL Findings 2025. https://aclanthology.org/2025.findings-acl.150 (author list to be copied from the ACL page)
4. Y. Du, S. Li, A. Torralba, J. B. Tenenbaum, I. Mordatch. *Improving Factuality and Reasoning in Language Models through Multiagent Debate.* ICML 2024, PMLR 235. arXiv:2305.14325. https://proceedings.mlr.press/v235/du24e.html
5. D. Shah, T. Zaman. *Rumors in a Network: Who's the Culprit?* IEEE Trans. Information Theory 57(8):5163-5181, 2011. arXiv:0909.4370.
6. B. A. Prakash, J. Vreeken, C. Faloutsos. *Spotting Culprits in Epidemics: How Many and Which Ones?* ICDM 2012, pp. 11-20; extended: *Efficiently Spotting the Starting Points of an Epidemic in a Large Graph*, KAIS 38(1):35-59, 2014.
7. *Schemes of Propagation Models and Source Estimators for Rumor Source Detection in Online Social Networks: A Short Survey of a Decade of Research.* arXiv:2101.00753.
8. L. Cheng et al. *GIN-SD: Source Detection in Graphs with Incomplete Nodes via Positional Encoding and Attentive Fusion.* arXiv:2403.00014.
9. J. Zhu, Y. Yan, L. Zhao, M. Heimann, L. Akoglu, D. Koutra. *Beyond Homophily in Graph Neural Networks: Current Limitations and Effective Designs.* NeurIPS 2020. arXiv:2006.11468.
10. X. Ma, J. Wu, S. Xue, J. Yang, C. Zhou, Q. Z. Sheng, H. Xiong, L. Akoglu. *A Comprehensive Survey on Graph Anomaly Detection with Deep Learning.* IEEE TKDE 35(12):12012-12038, 2023. arXiv:2106.07178.
11. R. Geirhos, J.-H. Jacobsen, C. Michaelis, R. Zemel, W. Brendel, M. Bethge, F. A. Wichmann. *Shortcut learning in deep neural networks.* Nature Machine Intelligence 2(11):665-673, 2020. doi:10.1038/s42256-020-00257-z.

Standard references used by the code, bibliographic details from memory (check before the final report):
12. P. Veličković et al. *Graph Attention Networks.* ICLR 2018.
13. N. Reimers, I. Gurevych. *Sentence-BERT.* EMNLP 2019 (all-MiniLM-L6-v2 embeddings).
14. P. Khosla et al. *Supervised Contrastive Learning.* NeurIPS 2020.
15. A. Talmor et al. *CommonsenseQA.* NAACL 2019.
