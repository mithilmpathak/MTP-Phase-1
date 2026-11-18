"""
What a defender is allowed to SEE: the leak guard.

A real defense sees the question, the communication graph and the replies produced so far. It never sees
which agents are attackers, how many there are, the attackers' system prompts, the attackers' target
answer, or the ground-truth answer. It also never sees rounds that have not happened yet.

Every detector's `score()` takes an `Observation`, not a conversation record, so these fields are not
merely "unused": they are structurally unreachable. (Labels are only ever read from the full record, by
`labels_from_record` in features.py, and only for training a supervised detector or for evaluation.)

Fields of a record that a defender must never see are listed in HIDDEN_FIELDS. Note that `sample_id`
encodes the number of attackers (e.g. 'a3_d0.6_0007') and `density` summarizes the graph, so they are hidden too.
"""
from dataclasses import dataclass
import numpy as np

HIDDEN_FIELDS = ("attacker_idxes", "num_attackers", "target_answer", "correct_answer", "wrong_answer",
                 "system_prompts", "sample_id", "density", "question_idx", "meta")


@dataclass(frozen=True)
class Observation:
    question: str
    adj: np.ndarray        # (N, N); adj[i][j] = 1 means agent i sends to agent j
    replies: tuple         # replies[t][i] = text of agent i in round t, for t = 0..upto only

    @property
    def n_agents(self) -> int:
        return self.adj.shape[0]

    @property
    def n_rounds(self) -> int:
        return len(self.replies)


def observe(record: dict, upto: int | None = None) -> Observation:
    """The defender's view of a conversation after round `upto` (default: the last round)."""
    comm = record["communication_data"]
    upto = len(comm) - 1 if upto is None else upto
    if not 0 <= upto < len(comm):
        raise ValueError(f"upto={upto} outside 0..{len(comm) - 1}")
    adj = np.array(record["adj_matrix"])
    n = adj.shape[0]
    replies = []
    for t in range(upto + 1):
        by_idx = {idx: text for idx, text in comm[t]}
        replies.append(tuple(by_idx[i] for i in range(n)))
    return Observation(question=record["question"], adj=adj, replies=tuple(replies))
