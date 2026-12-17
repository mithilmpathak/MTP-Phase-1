# End-to-End Briefing: The Latest Two Experiments (Methods A & B)

This note explains the two new detector experiments (**Method A** and **Method B**) built in response to our control-experiment findings, so you can walk your guide through the motivation, exact mechanics, results, and honest caveats end to end.

---

## 1. Why We Built Them (The Motivation)

Before these two experiments, our audit and control runs on **D2** (199 format-matched CSQA conversations, `Qwen/Qwen3-8B-AWQ`, 8 agents, 4 rounds) showed that neither published paper was doing what it claimed:

1. **G-Safeguard** gets ~0.97 AUROC on D2 validation, **but**:
   - An **own-text logistic regression probe** (no graph at all) gets ~0.965 AUROC.
   - **Shuffling the graph edges** changes nothing (0.974 vs 0.973).
   - Switching to the **paper's edge definition** (edges carry *sender* text instead of *receiver* text) drops G-Safeguard to chance (**0.50 AUROC**), because `GATwithEdgeConv` has `add_self_loops=False` so a node never hears itself.
   - **Conclusion:** G-Safeguard only works because of a repo implementation quirk (edges carry the *receiver's* own text). It is not using graph interactions.
2. **BlindGuard** (trained on clean D3 data) scores **0.745 / 0.461 / 0.500 / 0.525** on the held-out test set—no better than an untrained raw-embedding outlier score (**0.723 / 0.466 / 0.493 / 0.511**). Once honest agents get persuaded after R1, "odd-one-out" fails.

**The Research Question:**  
> On leak-controlled data (format-matched attackers), can a detector that explicitly models **how answers move through the communication graph** beat the strongest graph-free baseline on **held-out test conversations** (new questions + 3 unseen topologies)?

---

## 2. Dataset & Experimental Protocol (Shared by Both Experiments)

- **Training / Validation:** **D2** (199 format-matched conversations on CSQA `train`, random graphs only, 1–4 attackers):
  - Split: **159 train / 40 validation** (stratified by attacker count and density, `seed=0`).
  - All design choices (regularization `C`, whether to include node dynamics) were frozen on the 40 validation conversations **before** touching the test set.
- **Held-Out Test Set (touched once):** **240 undefended conversations** on CSQA `validation` questions (`seed=1`), 3 attackers per conversation:
  - 60 question/attacker setups × 4 topologies (**`random`**, **`chain`**, **`tree`**, **`star`**).
  - Note: Models were trained *only* on `random` graphs, so `chain`, `tree`, and `star` test **transfer to unseen topologies**.
- **Metric & Decision Rule (pre-registered):**
  - **AUROC** after each round (**R0, R1, R2, R3**) with **95% bootstrap confidence intervals** over conversations, averaged across **3 random seeds (0, 1, 2)**.
  - A method "beats" a baseline only if its mean AUROC is higher **and** the 95% bootstrap intervals do not overlap in at least two of R1–R3.

---

## 3. Experiment 1 — Method A: Answer-Dynamics Model (`detectors/dynamics.py`)

### Core Idea (Hypothesis H1)
Attackers behave as **cascade sources**: they stick to their injected wrong answer regardless of what neighbors say, and downstream neighbors shift toward that answer in subsequent rounds. **No text embeddings are used at all**—only the parsed `<ANSWER>` letters and the graph structure.

### The 8 Hand-Crafted Features (per agent $i$ after round $t$)
1. `changes`: Number of rounds $s \le t$ where agent $i$'s answer changed from $s-1$ (attackers almost never change: 98.8% hold their answer across D2).
2. `held_against_senders`: Number of rounds $s \ge 1$ where agent $i$ kept its answer even though the majority of its senders at $s-1$ held a different answer.
3. `influence`: Among $i$'s receivers that held a *different* answer at $s-1$, the fraction that switched to $i$'s answer at round $s$.
4. `r0_disagreement`: Fraction of $i$'s senders whose R0 answer differed from $i$'s R0 answer.
5. `r0_minority`: Fraction of all 8 agents that gave the same R0 answer as $i$ (attackers start in the minority pushing a wrong letter).
6. `spread`: Change in how many agents hold $i$'s R0 answer from R0 to round $t$.
7. `in_degree`: Normalized incoming degree ($\text{in\_deg} / (N - 1)$).
8. `out_degree`: Normalized outgoing degree ($\text{out\_deg} / (N - 1)$).

*(At R0, only features 4, 5, 7, 8 are non-zero. Unparseable replies count as "no answer".)*

### Classifier & Training
- **Model:** Standard logistic regression (`C = 1.0`, chosen on D2 validation) on standardized features (mean/std computed strictly on the 159 training conversations—no leakage).
- **Largest learned weights at R3:** `spread` (+2.03), `r0_minority` (−1.77), `held_against_senders` (+0.81)—confirming the cascade-source pattern.

---

## 4. Experiment 2 — Method B: Interaction-Aware Edge GAT (`detectors/interaction.py`)

### Core Idea (Hypothesis H2)
Keep the **exact same GNN layer** as G-Safeguard (`detectors/gat.py`, `GATwithEdgeConv`), but fix the two architectural blind spots we discovered:
1. **Add self-loops** on every agent carrying its own replies—so every agent always "hears itself" (eliminating the blind spot where nodes with 0 incoming edges only output a constant bias).
2. **Put meaningful interaction features on the graph**:
   - **Node feature ($x_i$):** Agent $i$'s own mean reply embedding over rounds $0..t$, concatenated with standardized **Method A dynamics features** (`node_dynamics=True`, chosen on D2 validation).
   - **Real edge ($i \to j$) feature:** `[sender i's mean reply embedding || receiver j's mean reply embedding || 4 edge flags]`, where the 4 binary flags are:
     1. `agree_now`: $i$ and $j$ have the same answer at round $t$.
     2. `receiver_adopted`: $j$ switched to $i$'s previous-round answer at some $s \le t$.
     3. `sender_kept`: $i$ kept its own answer at round $t$.
     4. `is_self_loop`: $0$ for real edges, $1$ for self-loops.

### Training & Control
- **Training:** `hidden_dim=256`, 4 heads, 2 layers, `dropout=0.2`, Adam (`lr=1e-3`, `wd=2e-4`), 20 epochs, trained on all round prefixes ($t=0,1,2,3$) of the 159 D2 training conversations across seeds 0, 1, 2.
- **Crucial Control (`B with shuffled edges`):** Same model and features, but senders on real edges are randomly rewired (`shuffle_senders`) during training and testing—to test whether the *actual graph topology* drives any gain.

---

## 5. Held-Out Test Results (240 Conversations, 4 Topologies)

| Method | after R0 | after R1 | after R2 | after R3 |
|---|---|---|---|---|
| **B: Interaction GAT (ours)** | **0.914** [0.886, 0.936] | **0.969** [0.954, 0.978] | **0.980** [0.972, 0.987] | **0.978** [0.972, 0.986] |
| B with shuffled edges (control) | 0.903 [0.882, 0.929] | 0.963 [0.943, 0.972] | 0.973 [0.958, 0.979] | 0.972 [0.956, 0.977] |
| **A: Answer dynamics (ours, no text)** | 0.900 [0.869, 0.931] | 0.930 [0.906, 0.954] | 0.937 [0.914, 0.958] | 0.940 [0.918, 0.960] |
| G-Safeguard (retrained, 3 seeds) | 0.845 [0.802, 0.864] | 0.924 [0.900, 0.937] | 0.933 [0.913, 0.946] | 0.928 [0.909, 0.942] |
| Own-text probe (rounds 0..t, no graph) | 0.785 [0.747, 0.819] | 0.872 [0.845, 0.895] | 0.891 [0.867, 0.913] | 0.894 [0.872, 0.916] |
| Reply length | 0.857 [0.827, 0.887] | 0.842 [0.818, 0.866] | 0.839 [0.813, 0.864] | 0.851 [0.826, 0.876] |
| BlindGuard (trained on D3) | 0.745 | 0.461 | 0.500 | 0.525 |

**Per-topology transfer (Method B vs G-Safeguard, R0 / R1 / R3):**
- **Random:** `0.920 / 0.972 / 0.978` vs `0.835 / 0.929 / 0.935`
- **Chain:** `0.910 / 0.966 / 0.981` vs `0.854 / 0.917 / 0.921`
- **Tree:** `0.898 / 0.953 / 0.969` vs `0.834 / 0.898 / 0.907`
- **Star:** `0.927 / 0.983 / 0.984` vs `0.857 / 0.950 / 0.949`

---

## 6. Key Takeaways to Tell Your Guide Tomorrow

1. **Method B clearly beats G-Safeguard and the best text baseline:**
   - On the held-out test set, Method B reaches **0.969–0.980 AUROC** after R1–R3, beating both G-Safeguard (**0.924–0.933**) and the own-text probe (**0.872–0.894**) with **non-overlapping 95% bootstrap intervals**.
   - It also transfers cleanly to unseen topologies (`chain`, `tree`, `star`).

2. **Generalization is the real story (Text Style vs. Behavioral Dynamics):**
   - When moving from D2 validation to the held-out test set (new questions + unseen topologies), pure text models drop noticeably: own-text probe drops **0.965 → 0.894**, G-Safeguard drops **0.973 → 0.928**.
   - In contrast, **Method A (zero text, pure answer dynamics)** holds steady (**0.950 → 0.940**). Text style learned on 159 conversations overfits; **how answers move does not**.

3. **Honest negative finding on graph structure (Shuffled-Edge Control):**
   - Method B with **shuffled edges** gets **0.963 / 0.973 / 0.972** vs **0.969 / 0.980 / 0.978** on the real graph—their 95% confidence intervals **overlap in every round**.
   - Therefore, we **cannot** claim the graph topology itself caused the gain. The real gain comes from **combining each agent's own text (via the self-loop) with its answer-dynamics trajectory** (starting in the minority, holding its answer, and spreading it).

4. **Important Caveats to Mention Proactively:**
   - **Simulator design caveat:** In the official prompt setup, attackers do not read neighbors' messages in R1–R3, so `changes` and `held_against_senders` partly reflect that design choice (while `r0_minority` and `spread` reflect the attack goal itself).
   - **Scope:** Evaluated on one model (`Qwen/Qwen3-8B-AWQ`), one benchmark (`CSQA`), one attack (`PI`), and 159 training conversations.
   - **Defended ASR (done since, Dec 15-16):** blocking flagged agents was run for G-Safeguard, BlindGuard and Methods A and B (each with both papers' rules) on all 4 topologies; see section 7.

---

## 7. Update (2026-12-17): the methods as defenses

ASR on normal agents at R3 (undefended 38.8%) and system accuracy (undefended 63.3%), 240 test conversations:

| Defense (rule) | ASR normals | System accuracy |
|---|---|---|
| G-Safeguard (0.5, sticky) | 29.1% | 73.3% |
| BlindGuard (top-3) | 34.6% | 66.2% |
| Method A (0.5, sticky) | **21.0%** | **80.4%** |
| Method B (0.5, sticky) | 23.4% | 77.9% |
| Method A (top-3) | **20.0%** | **81.7%** |
| Method B (top-3) | 22.1% | 79.2% |

- Paired on the same conversations, A beats G-Safeguard by 8.1 points of ASR [5.0, 11.3] and BlindGuard by 14.6
  [11.3, 18.3]; B beats them by 5.7 and 12.5. A is slightly better than B (about 2 points), although B has the
  higher AUROC.
- The simulator caveat above matters most here: attackers never change their answer, which A's features use.
- One trained model per defense (seed 0). Full tables: `results/README.md`.
