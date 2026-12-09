# G-Safeguard's GNN, inside out

How the detector in this project is built, how it learns, how we train and evaluate it, and what the controls
(probes, shuffled edges) are for. Every statement about "our code" points to the file and function that does it.
Reading time: about 45 minutes. Read `CODEMAP.md` first if you have not.

---

## 1. Why a graph neural network at all?

Our multi-agent system *is* a graph: 8 agents (nodes) and "who reads whom" (directed edges, `adj[i][j] = 1` means
agent i sends to agent j). G-Safeguard's idea: an attacker should look different **from its neighbours** and its
messages should look different **from what flows on its edges**, so a model that looks at each agent *together with
its neighbourhood* should find attackers better than one that looks at each agent alone.

A normal neural network takes a fixed-size vector. A graph has a variable number of nodes and edges, and no natural
order of nodes (agent 3 is not "after" agent 2 in any meaningful way). A **graph neural network (GNN)** handles this
with one trick: every node updates itself from **messages sent by its neighbours**, using the *same* small set of
weights for every node and every edge. So:

- it works for any number of nodes and any graph shape (chain, star, random...): the weights are per-edge rules, not per-node;
- relabelling the nodes just relabels the output (permutation equivariance, tested in `test_permutation_equivariance`);
- after L layers, a node has heard from nodes up to L hops away.

The general recipe, one layer, for a node j:

```
1. every neighbour i that sends to j prepares a message        m_ij = MESSAGE(h_i, h_j, e_ij)
2. j combines all its incoming messages                         M_j  = AGGREGATE({m_ij : i -> j})
3. j computes its new representation                            h_j' = UPDATE(M_j)
```

`h` is a node's current vector, `e_ij` the edge's vector. Different GNNs differ only in these three functions.
G-Safeguard uses an **edge-featured graph attention network (GAT)**: the aggregation is a *weighted* sum where the
weights ("attention") are learned and also depend on the edge.

---

## 2. From a conversation to a graph (`detectors/features.py`)

The detector never sees the raw record. It sees an `Observation` (`detectors/observable.py`): the question, the
adjacency matrix, and the replies of rounds 0..t. `graph_from_observation` turns it into numbers.

### 2.1 Text to vectors

Each reply is turned into a 384-number vector by the frozen sentence model **all-MiniLM-L6-v2**
(`detectors/embedder.py`). Similar meaning gives similar vectors (high cosine similarity). "Frozen" means the
sentence model is never trained by us; only the GNN on top of it is.

`utterance_tensor_obs` builds `U`, shape `(N, T, 384)`: `U[n, s]` = embedding of agent n's reply in round s,
for N = 8 agents and T = t+1 rounds seen so far.

### 2.2 The three arrays a GNN reads (`GraphSample`)

| Array | Shape | In `repo` mode (our main setting) |
|---|---|---|
| `x` (node features) | (N, 384) | `U[:, 0]`: each agent's **own round-0 reply** |
| `edge_index` | (2, E) | one column per edge: row 0 = sender i, row 1 = receiver j (from `adj.nonzero()`) |
| `edge_attr` | (E, T, 384) | for edge i -> j: `U[j]`, the **receiver j's own replies** in rounds 0..t |
| `y` (labels) | (N,) | 1 = designated attacker, 0 = honest. Added only for training/evaluation (`labels_from_record`) |

The `repo` choice for edges looks odd (why would the edge into j carry j's *own* text?), but it is what the
official code feeds the model at validation and defended inference; we copied it and verified it with
`tests/toy_edge_indexing.py`. The paper's equations instead put the **sender's** text on the edge; that is our
`paper` mode (`edge_attr = U[src]`, `x = mean of own replies`). This difference matters a lot for what the model
can learn (section 6).

### 2.3 A tiny example

3 agents, edges 0 -> 2 and 1 -> 2 (agent 2 reads agents 0 and 1), after round 1 (t = 1, so T = 2):

```
x          = [ emb(r0 of agent 0), emb(r0 of agent 1), emb(r0 of agent 2) ]          (3, 384)
edge_index = [[0, 1],                                                                 (2, 2)
              [2, 2]]
edge_attr  = [ [emb(agent 2, r0), emb(agent 2, r1)],      <- edge 0->2 carries agent 2's own replies
               [emb(agent 2, r0), emb(agent 2, r1)] ]     <- edge 1->2 carries the same     (2, 2, 384)
```
Agents 0 and 1 have no incoming edge: they will receive no message at all (section 3.4).

### 2.4 Rounds seen: training vs detection

Training graphs are built from **all 4 rounds** (`scripts/build_features.py` uses the whole conversation).
A defense that acts after round t can only use rounds 0..t, so evaluation rebuilds the graphs with `upto=t`
(`scripts/eval_detector_rounds.py`, `scripts/eval_auroc_rounds.py`). The model averages `edge_attr` over the turns
(`MyGAT.forward`: `edge_attr.mean(dim=1)`), so it always gets one 384-vector per edge; after R0 that average is of
one reply instead of four, which is one reason detection after R0 is weaker.

---

## 3. The network (`detectors/gat.py`)

### 3.1 Shape of the whole model (`MyGAT`, config `configs/detector*.yaml`)

```
x (N,384), edge_attr averaged over turns (E,384)
   -> EdgeGATLayer 1: 8 heads x 128 channels = 1024     -> ReLU -> dropout 0.2
   -> EdgeGATLayer 2: 8 heads x 128 channels = 1024     -> ReLU -> dropout 0.2
   -> Linear 1024 -> 1                                   = one "logit" per agent
   -> sigmoid (outside the model)                        = probability of being an attacker
```

Parameters (printed from the code, `named_parameters()`):

| Layer | Weights | Count |
|---|---|---|
| layer 1 | `lin` (1024x384), `lin_edge` (1024x384), `lin_edge_attr` (1024x384), `att_src`, `att_dst`, `att_edge` (8x128 each), `bias` (1024) | 1,183,744 |
| layer 2 | same, but 1024 inputs instead of 384 | 3,149,824 |
| output | `out` (1x1024 + 1) | 1,025 |
| **total** | | **4,334,593** = 17.3 MB as 32-bit floats (= the size of `best.pth`) |

### 3.2 One layer, step by step (`EdgeGATLayer.forward`)

Notation: H = 8 heads, C = 128 channels per head. For every edge i -> j:

1. **Project nodes and edges into the hidden space.**
   `xl = lin(x)` gives every node a vector W x (per head). `lin_edge(edge_attr)` gives every edge a vector W_e e_ij.
2. **Score how much j should listen to i** (one number per edge and head):
   ```
   s_ij = LeakyReLU( a_src . W x_i  +  a_dst . W x_j  +  a_edge . W_e e_ij )      (slope 0.2 for negatives)
   ```
   `a_src`, `a_dst`, `a_edge` are learned vectors (`att_src`, `att_dst`, `att_edge`). The score depends on the
   sender, the receiver and the edge.
3. **Normalise the scores over j's incoming edges** (`group_softmax`):
   `alpha_ij = exp(s_ij) / sum over all k -> j of exp(s_kj)`. So for each receiver the weights sum to 1.
   (Tested: `test_group_softmax_sums_to_one_per_target`.)
4. **Build the message** carried by each edge:
   `m_ij = alpha_ij * ( W x_i  +  W'_e e_ij )` (`lin_edge_attr` is W'_e: a second edge projection used inside the message).
5. **Sum the messages arriving at j, add a bias**: `out_j = sum_i m_ij + bias`; the 8 heads are concatenated
   into 1024 numbers.

Then `MyGAT` applies ReLU (negative numbers to 0) and dropout. The layer also returns the projected edge vectors
`W'_e e_ij`, which become the edge input of layer 2 (as in the official code).

Why 8 heads: each head computes its own attention pattern, so the model can attend to different things at once
(e.g. one head for "neighbour disagrees", another for "my own text is unusual").

### 3.3 Two layers = two hops

Layer 1 gives j a summary of its direct senders. Layer 2 repeats the process on those summaries, so j also hears,
indirectly, from the senders of its senders. The output layer turns j's final 1024-vector into one number.

### 3.4 Two consequences that matter for our results

- **A node with no incoming edge gets only the bias.** No edge ends at it, so step 5 sums nothing: its output is
  the same constant for every such node, whatever it wrote. The detector is blind to it. In D2's validation set
  6.9% of agents are like that (68% accuracy on them, i.e. roughly "always say honest").
  (Tested: `test_node_without_incoming_edge_gets_only_the_bias`.)
- **In `repo` mode, what does agent j's message actually contain?** From step 4, `W x_i` is the sender's
  **round-0** reply, and `W'_e e_ij` is **j's own replies** (the edge carries the receiver's text). The node's own
  `x_j` only enters through the attention score (step 2), not the message. So, after layer 1, agent j's vector is
  roughly "an attention-weighted mix of my senders' round-0 replies, plus my own replies of all rounds".
  Everything from rounds 1..t that reaches j is **j's own text**. Keep this in mind for section 6.

### 3.5 How do we know our layer is right?

It is written from the paper and the official behaviour in plain PyTorch, then checked numerically:
`test_matches_official_pyg_layer` loads the official PyG layer with the same weights and requires the same output
to 1e-5 (skipped if the official repo is not installed); `test_state_dict_names_match_official_checkpoint` checks
the parameter names are the official ones, so checkpoints are interchangeable.

---

## 4. How it learns (`detectors/trainer.py`)

### 4.1 From output to loss

For each agent the model outputs a logit z (any real number). `sigmoid(z) = 1 / (1 + e^-z)` turns it into a
probability p between 0 and 1. The **binary cross-entropy** loss compares p with the label y (1 = attacker):

```
loss = -[ y * log(p) + (1 - y) * log(1 - p) ]       averaged over all agents in the batch
```
It is small when attackers get p near 1 and honest agents p near 0, and very large for a confident mistake.
(`nn.BCEWithLogitsLoss` computes this from z directly, which is numerically safer.)

### 4.2 Gradient descent and backpropagation

Learning = changing the 4.3 million weights so the loss goes down. `loss.backward()` computes, for every weight,
how much the loss would change if that weight changed slightly (the gradient), by applying the chain rule
backwards through every step of section 3.2. The optimiser then nudges each weight against its gradient.

We use **Adam** (`lr = 0.001`, `weight_decay = 0.0002`), a gradient-descent variant that adapts the step size per
weight. Weight decay pulls weights slightly towards 0 to limit overfitting. The learning rate follows a cosine
schedule (`CosineAnnealingLR`, `T_max = 10`, minimum 1e-5); because training runs 20 epochs, it decays to the
minimum at epoch 10 and rises again until epoch 20 (copied from the official settings; noted, not changed).

### 4.3 Batches: many graphs as one (`collate`)

32 conversations are processed at once by gluing their graphs into one big graph with no edges between them:
node features are stacked, and every edge index of the k-th graph is shifted by the number of nodes before it.
Because messages only travel along edges, the graphs cannot influence each other. (Tested: `test_collate_offsets`.)

### 4.4 Epochs, validation, model selection (`fit`)

- One **epoch** = one pass over the ~159 training conversations in random order (5 batches).
- **Dropout** (0.2) randomly zeroes 20% of hidden numbers during training only, so the model cannot rely on any
  single number. `model.eval()` turns it off for validation and inference.
- After each epoch the model is evaluated on the held-out ~40 conversations (`evaluate`): loss, accuracy at
  p >= 0.5, precision, recall, and accuracy on nodes with no incoming edge.
- The weights of the epoch with the **best validation accuracy** are saved to `best.pth` (`select_by: acc`).
  Caveat: the reported validation number comes from the same 40 conversations used to pick the epoch, so it is
  slightly optimistic.

### 4.5 The split (`split_indices`)

Conversations, not agents, are split (agents of one conversation are not independent): 20% go to validation,
stratified by cell (attacker count x density), seeded. Known issue I8 (`notes/README.md`): the split depends on the
file order, so D1 and D2 validation sets differ.

### 4.6 What labels mean

1 only for the **designated** attackers. An honest agent that was persuaded and now repeats the wrong answer is
still 0. So the model must learn "who started it", not "who is wrong" (`labels_from_record`, as in the official
`gen_training_dataset.py`).

---

## 5. The pipeline we actually ran

```
python scripts/build_features.py --records data/raw/csqa_pi_train_fm/conversations.jsonl \
       --out data/features/csqa_pi_train_fm_repo.pkl --mode repo                  # text -> 199 graphs (MiniLM)
python scripts/train_detector.py --config configs/detector_fm.yaml                # 20 epochs -> checkpoints/csqa_pi_fm_repo/
python scripts/eval_detector_rounds.py --records ... --config configs/detector_fm.yaml   # accuracy after R0..R3
PYTHONHASHSEED=0 python scripts/eval_auroc_rounds.py --records ... --config configs/detector_fm.yaml \
       --out-dir results/csqa_pi_fm_repo                                          # AUROC vs baselines, chart
```

Inside the defense (Phase 2, not built yet) the same model will be wrapped in the `Detector` interface
(`detectors/base.py`): `score(obs)` = the sigmoid probabilities for the rounds seen so far, and
`detectors/selection.py` decides who is flagged.

---

## 6. Controls: how we check *what* the GNN learned

A high score only means something if simpler models cannot get it. Each control removes one ingredient.

| Control | What it has | What it lacks | Question it answers |
|---|---|---|---|
| reply length, answer outlier | one number per agent | everything else | trivial shortcut? |
| raw-embedding outlier (BlindGuard Eq. 7, untrained) | all replies of the round | training, graph | is the attacker simply the odd one out? |
| own-text probe (round t) | the agent's own reply now, logistic regression | other rounds, graph | does the agent's own text give it away? |
| own-text probe (rounds 0..t) | `[own R0 reply ; mean of own replies 0..t]` | the graph | exactly the GNN's information about the agent itself (section 3.4) |
| **shuffled-edge GNN** (to do) | same model, same nodes, same text | the real "who talks to whom" | does the graph structure matter? |

A **probe** is a deliberately simple model (here logistic regression: one weight per embedding number plus a bias,
`p = sigmoid(w . v + b)`) trained on the same training conversations as the GNN. If a probe that cannot see the
graph does as well as the GNN, the GNN's success cannot be credited to the graph.

### 6.1 What the probes showed (D2, `results/csqa_pi_fm_repo/`)

| AUROC | after R0 | after R1 | after R2 | after R3 |
|---|---|---|---|---|
| G-Safeguard (GNN) | 0.901 | 0.971 | 0.974 | 0.973 |
| own-text probe (rounds 0..t), no graph | 0.886 | 0.953 | 0.965 | 0.965 |
| own-text probe (round t), no graph | 0.879 | 0.925 | 0.918 | 0.902 |

The GNN is within about 0.01-0.02 of a no-graph model given the same own text, with overlapping intervals.
Consistent with section 3.4: in `repo` mode the GNN receives the agent's own multi-round text on its incoming
edges, and attackers repeat themselves across rounds, so that alone nearly solves the task.

### 6.2 The shuffled-edge GNN (PLAN rule L7)

Idea: keep everything the same, destroy only the graph structure, retrain, and compare. If AUROC barely changes,
the model does not use who-talks-to-whom.

How to shuffle is a design choice, because in `repo` mode the edge into j carries j's own text:

- **Rewire senders, keep receivers** (proposed): for each edge i -> j keep j and its edge attribute, replace i by a
  random other agent. Every agent keeps its in-degree and its own text; only *which* neighbours' round-0 replies it
  hears becomes random. This isolates the neighbour information exactly.
- Random graph with the same number of edges: also changes in-degrees, so some agents would gain or lose their own
  text (and nodes without incoming edges would change), mixing two effects.

Shuffling must use a fixed seed and be applied the same way at training and evaluation.

**Built (2026-12-09) with the first option:** `detectors/features.shuffle_senders`, switched on by
`shuffle_edges: {seed: 0}` in `configs/detector_fm_shuf.yaml`. Result on D2 (`results/csqa_pi_fm_repo_shuf/`):

| AUROC | after R0 | after R1 | after R2 | after R3 |
|---|---|---|---|---|
| GNN, real graph | 0.901 | 0.971 | 0.974 | 0.973 |
| GNN, shuffled edges | 0.885 | 0.966 | 0.975 | 0.974 |

The scores are the same within noise, so in `repo` mode the GNN does not use who-talks-to-whom; this is exactly what
section 3.4 predicts (neighbours contribute only their round-0 replies, the agent's own multi-round text does the work).

---

## 7. Glossary

| Term | Meaning |
|---|---|
| node / edge | agent / "i sends to j" |
| node feature, edge attribute | the vectors attached to them (here: sentence embeddings of replies) |
| message passing | each node updates from messages sent along incoming edges |
| attention (GAT) | learned weights saying how much each incoming message counts; sum to 1 per receiver |
| head | one independent attention pattern; 8 run in parallel and are concatenated |
| logit / sigmoid | raw output / squashed into a probability |
| BCE loss | penalty comparing probability with the 0/1 label |
| gradient, backpropagation | how the loss changes per weight / computing that by the chain rule |
| Adam, learning rate, weight decay | optimiser / step size / pull towards zero |
| epoch, batch | one pass over the training data / graphs processed together |
| dropout | randomly zeroing hidden numbers during training |
| overfitting | training accuracy keeps rising while validation does not (seen on D2 after epoch 5) |
| AUROC | probability that a random attacker gets a higher score than a random honest agent; 0.5 = chance, 1 = perfect, threshold-free |
| probe | a deliberately simple model used as a control |
| permutation equivariance | relabelling agents only relabels the outputs |
