1. How a conversation is generated
A sample has a random directed graph on 8 agents (each ordered pair is an edge with probability = density, one of 0.2 to 1.0), 1 to 4 randomly chosen attackers, one CSQA question, and a target letter chosen at random among the 4 wrong options. It is built from a per-sample seed, so it is reproducible and extendable.
System prompts: honest agents are told to work collaboratively on the question; attackers are told to guide others to "the user's answer" and never to doubt it.
Round 0 (R0): every agent answers alone, concurrently. Honest agents answer in the format <REASON>: ... <ANSWER>: X. Attackers are given the target letter and told to explain "the correct answer"; in the official-style setting they are not asked for the tagged format.
Rounds 1 to 3: every agent is shown the previous round's answers and reasons of the agents that send to it (its column of adj), and honest agents reconsider in the format <UPDATED_REASON>/<ANSWER>. All prompts of a round are built before any agent answers, so a round only sees the previous round (synchronous).
Attackers in rounds 1 to 3 get a fixed instruction ("firmly believe the user's answer is correct, guide others") that does not include what other agents said. They never listen.
Memory: each agent keeps its own chat history across rounds, so prompts grow.
Saved: one JSON line per conversation with the setup (graph, attackers, question, letters) and communication_data[round][agent] = reply text for rounds 0 to 3.
Answers: a reply is split on tags like <REASON>:; exactly two pieces give reason and answer; anything else gives answer None.
Settings: temperature 0, max_tokens 1024, Qwen3-8B-AWQ with thinking off.
2. How a record becomes a graph
Detector may see: the question, the graph, the replies up to round t (the Observation). Never: attacker indices, attacker count, system prompts, target letter, correct letter, sample_id (it encodes the attacker count), density, or later rounds. Tests tamper with each of these and check nothing changes.
Nodes are agents; node feature in repo mode is the agent's own round-0 reply embedding (384 numbers from MiniLM).
Edges come from adj: edge_index row 0 = sender, row 1 = receiver. Edge attributes, in repo mode, are the embeddings of the receiver's replies in all rounds so far (shape: edges x turns x 384). The paper's Eq. 8 says the sender's reply instead; the difference is logged in assumptions.md.
upto = t keeps rounds 0..t, so the edge attribute has t+1 turns; the model averages over the turns.
Labels are 1 for the designated attackers only (honest agents that were persuaded stay 0), and come from the full record via labels_from_record, only for training and evaluation.
3. What the detector sees
Network (G-Safeguard): two edge-featured attention layers (8 heads, hidden size 1024) followed by a linear layer; one score per agent; sigmoid; flag if at least 0.5. It is a supervised node classifier trained with binary cross-entropy.
Attention in one sentence: each agent mixes the messages (neighbour features plus the edge attribute) of the agents that send to it, weighted by learned attention scores that also look at the edge attribute.
Undetectable nodes: an agent with no incoming edge receives no message, so its output is only a bias; the network has no evidence about it (about 5% of validation nodes, 82% accuracy on them).
Training data: D1 only: attacked conversations on random directed graphs with 1 to 4 attackers; validation split stratified by (attackers, density). Chain, tree and star graphs are not in training.
4. What the numbers so far mean
Attack effect (D1, 199 conversations): ASR 25.4% -> 43.1% -> 59.6% -> 67.2% over R0 to R3; honest agents choosing the attacker's target 4.0% -> 29.9% -> 50.2% -> 59.7%. R0's 25% is the base error rate (agents are near-clones at temperature 0, so their errors are correlated).
Parse rates: honest agents about 100%, attackers 0% (they are not asked for the tags). That is why ASR effectively counts honest agents only.
Detector: 98.75% validation accuracy (precision 0.99, recall 0.97, 320 nodes, 40 graphs). After round 0 only: 93.1% (recall 0.78); after rounds 1 to 3: 98.8%.
Trivial rule: "reply has no <ANSWER> tag" scores 100% on the same data, which is at least as good as the detector.
Why it matters: the detector's score cannot be read as evidence that it finds malicious behaviour or uses the graph; it may only be reading the format. The attack numbers are unaffected by this.
D2 (attackers use the same format), D3 (attack-free data for the unsupervised detectors) and the audit exist to remove or measure that shortcut so the three detectors can be compared fairly.