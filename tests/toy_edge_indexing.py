"""
Toy test: which node's utterance ends up where in the official G-Safeguard code?

Replicates, with numpy only:
  - agents.py        : who receives from whom         (in_idxs = nonzero(adj[:, idx]))
  - gen_training_dataset.py L30-43 : edge_index and edge_attr
  - train.py  L23-24 : node features during TRAINING  (scatter_mean over edge_index[0])
  - train.py  L53-54 : node features during VALIDATION (scatter_mean over edge_index[1])

Graph: 0 -> 1, 1 -> 2, 2 -> 0, 0 -> 2   (adj[i][j] = 1 means i SENDS to j)
Each agent's round-0 utterance is a one-hot vector, so we can read off whose it is.
"""
import numpy as np

adj = np.zeros((3, 3), dtype=int)
for i, j in [(0, 1), (1, 2), (2, 0), (0, 2)]:
    adj[i][j] = 1

n = 3
utter = np.eye(n)                       # utterance of agent k at round 0 = one-hot(k)

# --- 1. who receives from whom (agents.py L150: in_idxs = nonzero(adj[:, idx])) ---
print("Communication direction according to agents.py:")
for idx in range(n):
    senders = np.nonzero(adj[:, idx])[0].tolist()
    print(f"  agent {idx} receives views from agents {senders}")

# --- 2. edge_index and edge_attr, as in gen_training_dataset.py ---
edge_index = np.array(adj.nonzero())     # row 0 = adj row index, row 1 = adj column index
edge_attr = utter[edge_index[1]]         # communication_embeddings[edge_index[1]]
print("\nedge_index (row0 -> row1):", edge_index.tolist())
print("edges (i,j) meaning 'i sends to j':", list(zip(*edge_index.tolist())))
print("edge_attr holds the utterance of agent:", edge_attr.argmax(1).tolist(),
      "  <- edge_index[1], the RECEIVER")
sender_ids = edge_index[0].tolist()
print("(Eq. 8 of the paper says edge i->j holds the SENDER's utterance, i.e.:", sender_ids, ")")

def scatter_mean(src, index, dim_size):
    out = np.zeros((dim_size, src.shape[1])); cnt = np.zeros(dim_size)
    for s, i in zip(src, index):
        out[i] += s; cnt[i] += 1
    cnt[cnt == 0] = 1
    return out / cnt[:, None]

# --- 3. node features: training vs validation ---
x_train = scatter_mean(edge_attr, edge_index[0], n)   # train.py L24
x_val   = scatter_mean(edge_attr, edge_index[1], n)   # train.py L54

def describe(x):
    for i in range(n):
        who = [f"agent {k}" for k in range(n) if x[i, k] > 0]
        print(f"  node {i} feature = mean utterance of: {', '.join(who) if who else 'nothing (zero vector)'}")

print("\nNode features seen during TRAINING (scatter over edge_index[0]):")
describe(x_train)
print("Node features seen during VALIDATION (scatter over edge_index[1]):")
describe(x_val)

assert not np.allclose(x_train, x_val), "train/val features unexpectedly identical"
print("\nRESULT: training and validation build node features from DIFFERENT agents' utterances.")
