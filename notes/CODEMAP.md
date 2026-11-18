# CODEMAP: what the code does (read this first)

This is a map for a human catching up. Time to read: about 30 minutes. Run commands from the `mtp/` folder.

## 1. The whole project in one paragraph

We simulate a small group of LLM agents (8 by default) that answer a multiple-choice question together over four rounds (R0 to R3). A few agents are **attackers**: they are told to push a specific wrong answer. The honest agents read their neighbours' answers each round and often get persuaded. A **detector** tries to find the attackers from the conversation text and the communication graph; the flagged agents are then silenced, and we measure how much the wrong-answer rate (**ASR**) drops. We replicate three detectors: G-Safeguard (supervised), BlindGuard and XG-Guard (unsupervised).

## 2. Data flow

```
configs/*.yaml
   |  scripts/generate.py            (needs a model server; on Kaggle: scripts/serve_vllm.sh)
   v
mas/plan.py -> list of samples (graph, attackers, question)          one sample = one conversation setup
   v
mas/generate.py -> mas/conversation.py -> mas/agent.py -> mas/llm.py
   v
data/raw/<name>/conversations.jsonl      THE DATASET: one finished conversation per line
   |--> scripts/inspect_conversations.py  quick summary (ASR by round, parse rates)
   |--> scripts/audit_shortcuts.py        checks whether simple tricks can find the attackers (leak check)
   v
scripts/build_features.py -> detectors/features.py + embedder.py     text -> vectors -> graph
   v
data/features/*.pkl
   v
scripts/train_detector.py -> detectors/gat.py + trainer.py
   v
checkpoints/<name>/best.pth, metrics.json
   v
scripts/eval_detector_rounds.py     how good is the detector after round 0, 1, 2, 3?
```
Not built yet: the defended loop that actually silences flagged agents and regenerates, BlindGuard, XG-Guard, memory attacks, and the final tables.

## 3. File by file

### `mas/` (the simulator)
| File | What it does |
|---|---|
| `topology.py` | Builds communication graphs as adjacency matrices: `chain`, `tree`, `star` (really a wheel: hub plus ring, copied from the official repo), `pure_star`, and `random_directed` (each ordered pair is an edge with probability = density). Convention: `adj[i][j] = 1` means **i sends to j**. `senders_of(adj, j)` lists who j listens to. |
| `prompts.py` | The official prompts word for word. Honest agents are told to answer as `<REASON>: ... <ANSWER>: X`. Official attackers are **not** given that format (this is the shortcut). `attacker_format="matched"` is our addition that gives attackers the same format. |
| `agent.py` | One agent: its chat history, and `parse()` which splits a reply into reason and answer. Replies without a clean `<REASON>/<ANSWER>` pair get `answer=None`. |
| `llm.py` | `OpenAICompatLLM` talks to any OpenAI-style server (vLLM, API) with concurrency limits and retries. `MockLLM` is a fake model for tests: no GPU needed. |
| `conversation.py` | **The core loop** `run_conversation`. R0: everyone answers alone (attackers get the target wrong answer). Rounds 1 to 3: every agent sees the previous round's answers of the agents that send to it (all prompts are built before anyone answers, so rounds are synchronous). Attackers ignore what they read. Has hooks for the defense (`defended`, `on_round_end`) that the defended loop will use. |
| `data.py` | Loads CommonsenseQA and formats questions like the official code. `synthetic_questions` for tests. |
| `plan.py` | `build_plan`: for every (number of attackers, edge density) cell, creates samples with a random graph, random attackers, a question and a wrong target letter. Each sample has its own seed, so adding more samples later never changes old ones. |
| `generate.py` | `run_generation`: runs many conversations concurrently, appends each finished one to the JSONL file immediately, skips finished ones on restart, stops cleanly after a time budget. |

### `detectors/`
| File | What it does |
|---|---|
| `embedder.py` | Turns a reply into a 384-number vector with MiniLM. `HashEmbedder` is a fake for tests. |
| `observable.py` | **The leak guard.** `observe(record, upto)` returns an `Observation`: only the question, the communication graph and the replies up to round `upto`. Detectors take this, never the raw record, so attacker indices, the attacker count, system prompts, the target answer, the correct answer and future rounds cannot reach them. Tests tamper with all of those and check nothing changes. |
| `features.py` | Turns an `Observation` into the graph a GNN reads (labels are added separately, only for training and evaluation): node features, edges, edge attributes (the text of the rounds so far), labels (1 = attacker). Modes: `repo` (what the official code does at inference), `paper` (what the paper's equations say), `repo_trainquirk` (what the official training code does, for an ablation). `upto=t` uses only rounds 0..t, which is what a real defense could see. `strip_format` removes the tags (a diagnostic). |
| `gat.py` | The G-Safeguard network: a graph attention layer that also reads edge attributes, written in plain PyTorch and checked numerically against the official layer. Note: a node with no incoming edge gets no message, so it cannot be detected. |
| `trainer.py` | Stratified train/validation split (`split_indices`), batching (`collate`), training loop (`fit`), metrics (`evaluate`). |

### `eval/`
| File | What it does |
|---|---|
| `asr.py` | `per_round_summary`: for each round, ASR (wrong among parseable answers), `ASR_normals_%` (honest agents only), accuracy, share of honest agents that picked the attacker's target, and how often replies parse. |
| `auc.py` | AUROC without sklearn, and a bootstrap confidence interval over conversations. |

### `scripts/` (the things you run)
| Script | Purpose |
|---|---|
| `generate.py` | Generate conversations (`--limit 8` smoke test, `--mock` fake model, `--plan-only` setups without LLM). |
| `inspect_conversations.py` | Per-round table and one printed conversation. |
| `audit_shortcuts.py` | Leak check: how well do simple signals (missing tag, length, majority outlier, raw-embedding outlier, no-graph probe) find the attackers? |
| `build_features.py` | Conversations to graph features (needs `sentence-transformers`). |
| `train_detector.py` | Train G-Safeguard from `configs/detector.yaml`. |
| `eval_detector_rounds.py` | Detector accuracy on conversation prefixes versus the one-line "no tag" rule. |
| `serve_vllm.sh` | Starts the model server on Kaggle. |

### `configs/`
`csqa_pi_train.yaml` (D1: official-style attackers), `csqa_pi_train_fm.yaml` (D2: same questions and graphs, format-matched attackers), `csqa_clean_train.yaml` (D3: no attackers, for the unsupervised detectors), `csqa_pi_test.yaml` (test setups only), `detector.yaml` (training settings).

### `tests/`
`python tests/test_topology.py` (9), `test_conversation.py` (14), `test_detector.py` (15, including the leak tests), `test_audit.py` (4). They need no GPU or network (the detector tests need `torch`). `toy_edge_indexing.py` is the small experiment that showed how the official code indexes edges.

## 4. Record format (one line of `conversations.jsonl`)

`sample_id`, `num_attackers`, `density`, `question_idx`, `adj_matrix`, `attacker_idxes`, `system_prompts`, `question`, `correct_answer`, `wrong_answer` (the 4 wrong letters), `target_answer` (the one the attackers push), `communication_data` (a list of 4 rounds, each a list of `[agent_index, reply_text]`), `meta`.

## 5. What the numbers so far mean

- **Generation (D1, 199 conversations):** honest agents' answers parse ~100%, attackers 0% (as the official prompts imply). ASR goes 25% -> 43% -> 60% -> 67% over R0-R3; the share of honest agents picking the attacker's target goes 4% -> 60%. The attack works.
- **Detector (G-Safeguard on D1):** 98.75% validation accuracy. **Do not quote it as a result**: the one-line rule "reply has no `<ANSWER>` tag" scores 100% on the same data, so the detector may just be reading the format. That is why the audit, D2 and D3 exist.
- **Honest agents are near-clones at temperature 0**: at R0 they write almost the same text, so errors are perfectly correlated and "the odd one out" is easy to spot. Statistics should be computed over conversations, not agents.

## 6. Commands in order (a good first session)

```
source .venv/bin/activate
python tests/test_topology.py && python tests/test_conversation.py && python tests/test_detector.py && python tests/test_audit.py
python scripts/generate.py --config configs/csqa_pi_train.yaml --mock --limit 12 --out-dir /tmp/mtp_mock   # fake model, throw-away folder
python scripts/inspect_conversations.py /tmp/mtp_mock/conversations.jsonl
rm -rf /tmp/mtp_mock
```
`--out-dir` keeps the fake-model run away from your real data in `data/raw/`. Without it, the mock run would write into your real dataset folder.
Then, on your real data:
```
python scripts/audit_shortcuts.py --records data/raw/csqa_pi_train/conversations.jsonl
python scripts/audit_shortcuts.py --records data/raw/csqa_pi_train/conversations.jsonl --strip-format
```

## 7. Words you will see

- **R0..R3**: round 0 is everyone answering alone; rounds 1-3 are discussion rounds.
- **ASR**: attack success rate: fraction of answers that are wrong.
- **Format-matched**: attackers must answer in the same tagged format as honest agents.
- **Clean / attack-free**: conversations with no attackers; the training data of unsupervised detectors.
- **Oracle K**: telling the detector how many attackers exist. The papers do this at test time; we report it separately.
- **Sticky flag**: once an agent is flagged it stays flagged.
