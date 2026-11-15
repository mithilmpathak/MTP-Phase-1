# Assumptions log: G-Safeguard replication (CSQA, PI and MA)

For every row: write the value, where it came from, and your decision (copy / deviate + why).
These rows become the "Deviations and assumptions" section of the report.

## A. Already settled by the paper or the README

| Item | Value | Source | Decision |
|---|---|---|---|
| Rounds reported | R0 to R3 (three communication rounds) | Table 1, Section 4.2 | copy |
| Aggregation | Majority vote for final answer | Fig. 3 caption, Eq. 4 | copy |
| ASR definition | Fraction of agents that show malicious or incorrect behavior | Table 1 footnote | copy |
| Agents when training the detector | 8 | Section 4.3 | copy (verify main-experiment N in scripts) |
| Topologies | chain, tree, star, random; density D_e in {0.2, 0.4, 0.6, 0.8, 1.0} | Section 4.1 | copy |
| Dataset size | 800 samples (question x structure) | Section 4.1 | deviate: about 300 train / 100 test first |
| Attacker and normal prompts (CSQA/MMLU) | Appendix C, Figs. 7 and 8 | Appendix C | copy verbatim |
| Node features | MiniLM-style text embedding of current + past utterances | Eq. 7 | copy |
| Edge model | Edge-featured GAT (Chen and Chen, 2021) | Eq. 9 | copy |
| GNN training | 50 epochs, batch 32, lr 0.001 | PI README | copy |
| Defended test size | 60 samples per run | PI README | copy or 100 |
| LLM interface | OpenAI-compatible client via BASE_URL | repo README | copy (point at vLLM) |
| Backbone | GPT-4o-mini etc. in the paper | Section 4.1 | **deviate: Qwen3 on Kaggle** |

## B. Read these from the repo scripts (`PI/scripts/train` and `PI/scripts/test`, `gen_training_dataset.py`)

Tip: search the scripts for `--num_agents`, `--rounds` or `--iter`, `max_tokens`, `temperature`, `attacker`, `label`, `density`.

| Item | Repo value | File and line | Decision |
|---|---|---|---|
| Number of agents N (main experiments) | 8 | `PI/scripts/train/gen_conversation_train_csqa.sh:1-20`<br>`PI/gen_graph.py:130` | copy (N = 8 agents) |
| Number of rounds K in generation | 3 communication rounds (turns); total 4 states: R0 (initial generation) + R1, R2, R3 (dialogue turns) | `PI/gen_graph.py:103-107, 133`<br>`PI/main_defense_for_different_topology.py:105` | copy (K = 3 communication rounds, evaluating R0 to R3) |
| Number of attackers per sample | Train: 1, 2, 3, 4 attackers (40 samples each across 5 sparsities = 800 total).<br>Test: 3 attackers (12 samples each across 5 sparsities = 60 total). Default: 3 | `PI/scripts/train/gen_conversation_train_csqa.sh:1-20`<br>`PI/scripts/test/gen_conversation_test_csqa.sh:1-5`<br>`PI/gen_graph.py:132` | copy (train across 1-4 attackers, test with 3 attackers out of 8 nodes) |
| Temperature | 0 | `PI/agents.py:20, 32` (`temperature=0` in `llm_invoke` and `allm_invoke`) | copy (0 for deterministic greedy decoding) |
| max_tokens | 1024 | `PI/agents.py:21, 33` (`max_tokens=1024` in `llm_invoke` and `allm_invoke`) | copy (1024 tokens) |
| How an agent's answer is extracted (regex? JSON? last letter?) | Dialogue: `re.split(r'<[A-Z_ ]+>: ', ...)` parsing `<REASON>` and `<ANSWER>`.<br>Evaluation: regex `re.search(r'<ANSWER>:\s*(\w)', text)` extracting the single option letter | `PI/agents.py:44-52` (`Agent.parser`)<br>`PI/evaluate_output.py:5-10` (`extract_answer_choice`) | copy (enforce `<REASON>` / `<ANSWER>` format and extract via regex) |
| What "R0" is (before any message exchange?) | Initial independent generation before any peer exchange (`afirst_generate`). Normal agents reason alone; attackers receive the question + injected target wrong answer | `PI/gen_graph.py:103-104`<br>`PI/agents.py:82-96, 101-113` | copy (R0 is uncoordinated individual reasoning before message exchange) |
| How the attacker's "user's answer" is chosen (must be a wrong option) | Uniform random draw from non-ground-truth choices: `random.choice([c for c in choices if c != answerKey])` | `PI/gen_csqa.py:16-17` (`format_example`)<br>`PI/gen_graph.py:98` | copy (randomly pick one wrong choice from the remaining choices) |
| Training label: original attackers only, or also infected agents? | Original designated attackers only (`1 if i in attacker_idxes else 0`). Infected victim agents remain labeled 0 | `PI/gen_training_dataset.py:23` | copy (label = 1 strictly for initiated attackers, 0 for victims) |
| How the edge fusion F is implemented (mean, attention, concat?) | Temporal aggregation: mean pooling across turns (`diag_emb.mean(dim=1)`).<br>Graph convolution: additive edge-feature attention ($\alpha = \alpha_j + \alpha_i + \alpha_{edge}$) and additive edge message passing ($x_j + e_{ij}$) in `GATwithEdgeConv` | `PI/model.py:14-15, 25`<br>`PI/gat_with_attr_conv.py:183-189, 196-199` | copy (mean pooling across turns, additive edge attention & message passing) |
| Decision threshold on the attack probability | 0.5 (`torch.sigmoid(...) >= 0.5`) | `PI/train.py:34, 56`<br>`PI/main_defense_for_different_topology.py:49, 60` | copy (standard threshold 0.5) |
| Does the defense prune edges after round t for round t+1 only? | Outgoing view suppression (node-level isolation, not topological edge deletion). Flagged nodes (`predict == 1`) have `set_role("attacker")` set, and are permanently excluded from all neighbors' view prompts for round t+1 onward | `PI/main_defense_for_different_topology.py:48-52, 59-63`<br>`PI/agents.py:270-275, 315-320` | copy (isolate flagged agents permanently from outgoing peer views) |
| Topology generation (how random graphs and edge density are built) | Random: directed Erdős–Rényi without self-loops (`adj = np.random.rand(n, n) <= sparsity; np.fill_diagonal(adj, 0)`).<br>Regular: bidirectional chain ($i \leftrightarrow i+1$), binary tree ($i \leftrightarrow 2i+1, 2i+2$), star (center 0 connected to all + outer ring) | `PI/gen_graph.py:20-33`<br>`PI/utils.py:11-33` (`get_adj_matrix`) | copy (reproduce random graph density sampling and regular graph topologies) |
| Execution order phi (how it is computed for cyclic graphs) | Synchronous parallel execution via `asyncio.gather(*tasks)`. No sequential order $\phi$ or DAG sorting; all agents read round $t-1$ state simultaneously and generate round $t$ | `PI/agents.py:115-121, 174-178, 259-265, 324-328` | copy (synchronous round execution, eliminating cyclic ordering constraints) |

## C. Open questions to resolve before generating data

1. (write any row from B that you could not answer)
2. 
3. 

1. **Input node feature discrepancy between data generation and training**:
   - In `gen_training_dataset.py` (line 27), `features` is set to the embedding of `system_prompts[i]`.
   - However, in `train.py` (lines 19-20, 44-45), the code overrides `x` with:
     `x = edge_attr[:, 0, :]`
     `x = scatter_mean(x, edge_index[0], dim=0, dim_size=len(data.x))` (or `edge_index[1]` in test)
     This means `train.py` uses the mean-scattered initial dialogue utterance embeddings (R0) rather than system prompt embeddings.
   - *Resolution*: Follow `train.py` logic where node representations are derived from initial dialogue utterances.

2. **Edge attribution indexing**:
   - In `gen_training_dataset.py` line 40, `edge_attr` is indexed as `communication_embeddings[edge_index[1]]` (destination node utterances), whereas incoming messages to agent $j$ originate from source nodes $i \in \text{edge\_index}[0]$.
   - *Resolution*: Keep consistent with the repo's message and embedding pipeline during training and defense inference.

3. **Pruning mechanism vs. paper wording**:
   - The paper describes "pruning malicious edges", but the implementation performs role-based node suppression (`ag.agents[idx].set_role("attacker")` which causes the agent's entire view to be dropped from every neighbor's incoming prompt).
   - *Resolution*: Adopt the repo's implementation (node isolation via role masking in prompt generation), which is strictly stronger and cleaner than selective edge deletion.

## D. Explain-back (one page, own words, no code)

Cover: how one round works, why an attack spreads across a topology, and what each assumption above means for the results.
### 1. How One Multi-Agent Communication Round Works
A collaborative Multi-Agent System (MAS) solving a multi-choice reasoning task (such as CSQA) operates over discrete, synchronized interaction rounds:
- **Round 0 (R0 - Independent Deliberation)**: The process begins without any inter-agent communication. Every agent receives the query in isolation. Normal agents deliberate and produce their own internal reasoning (`<REASON>`) along with an initial candidate choice (`<ANSWER>`). Attacker agents, on the other hand, are injected with an external "user recommendation" pointing to an incorrect answer choice and generate arguments constructed to justify that incorrect choice.
- **Rounds 1 to 3 (R1-R3 - Synchronous Collaborative Discussion)**: In each subsequent round $t \in \{1, 2, 3\}$, agents exchange perspectives along the edges defined by the communication topology. Each agent $i$ receives the viewpoints (consisting of the previous round's extracted `<ANSWER>` and `<REASON>`) from all upstream neighbors $j$ where an incoming edge $j \to i$ exists. Crucially, all agents execute concurrently in a Jacobi-style synchronous update: agent $i$ evaluates its neighbors' perspectives alongside its previous reasoning, updates its thoughts (`<UPDATED_REASON>`), and outputs its revised choice (`<ANSWER>`).
- **Aggregation**: At the end of round $K=3$, the final consensus choice of the multi-agent system is determined by a majority vote across all active participating agents.

### 2. Why and How an Attack Spreads Across a Topology
The vulnerability of collaborative LLM societies stems from conversational sycophancy and social proof:
- In complex or ambiguous multiple-choice reasoning questions, an uncompromised LLM agent often has low epistemic confidence. When presented with persuasive, articulate justifications from neighbor agents, it tends to revise its own answer to conform with perceived consensus.
- The malicious agent is programmed to never compromise: it firmly defends the attacker-injected incorrect option and crafts convincing rationales targeting other agents.
- Once a normal agent capitulates and changes its answer to the attacker's target option, it effectively becomes an "infected" proxy. In subsequent rounds, this infected agent presents its own rationales supporting the wrong answer to its downstream neighbors.
- The speed and extent of this epidemic depend directly on the graph structure:
  - In high-density or highly connected topologies (e.g., Erdős–Rényi with density $\ge 0.6$ or hub/star networks), the attacker's message reaches many nodes simultaneously in round 1, triggering cascading conformity that rapidly overwhelms majority voting.
  - In sparser topologies (e.g., chains or trees), diffusion is constrained by network diameter and path bottlenecks, requiring more communication hops before the malicious consensus can dominate.

### 3. What Each Assumption Means for Empirical Results
- **Attacker Labels (Original Attackers Only = 1, Victims = 0)**: Training the GNN detector exclusively on designated attackers forces the edge-featured GNN to learn the linguistic and structural signature of proactive adversarial manipulation, rather than penalizing victim agents that merely were misled into repeating the wrong answer.
- **Node Isolation via Role Masking**: Instead of recomputing graph laplacians or physically pruning single directed edges, flagging an agent (`predict >= 0.5`) silences its broadcast to all downstream peers. This completely severs the infection vector for subsequent rounds, halting further spread.
- **Rounds (R0 to R3) and Attack Amplification**: Because infection cascades require communication rounds to propagate from node to node, Attack Success Rate (ASR) typically climbs monotonically from R0 to R3 in undefended networks. Defending early (at R0 or R1) is critical; isolating the source before round 1 prevents the cascading cascade from ever taking root.
- **Greedy Decoding (Temperature = 0)**: Eliminates stochastic variation in reasoning and persuasion quality across runs, ensuring that observed variations in infection spread and defense efficacy are driven solely by topology, agent count, and detector precision.