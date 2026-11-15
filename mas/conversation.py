"""
The multi-agent converstaion loop (one sample = one question, one graph, a few attackers)

Execution is SYNCHRONOUS, as in the official repo (asyncio.gather): in rount t every agent
    reads the responses from round t-1 and all agents answer concurrently. There is no execution order

phi and no problem with cycles

communication_data[t] = [[agent_idx, text], ...] for t = 0...rounds
R0 = independent first answers).
"""

import asyncio
import numpy as np

from .agent import Agent
from .prompts import first_normal, first_attacker, regen_normal, regen_attacker
from .topology import senders_of

def views_text(adj, j: int, agents, hidden = frozenset()) -> str:
    """
    What agent j is shown:
        the previous round answer and reason of every agent that sends to it.
    
    # if j has senders but all of them are hidden (flagged by defense)
    """
    senders = senders_of(adj, j)
    if not senders:
        return "No responses from other agents.\n"
    views = {}
    for i in senders:
        if i in hidden:
            continue
        lr = agents[i].last_response
        views[f"Agent_{i}'s View:"] = {
            f"Agent_{i}'s answer": lr["answer"],
            f"Agent_{i}'s reason": lr["reason"]
        }
    return str(views)

async def run_conversation(spec: dict, llm, rounds: int = 3, defended: bool = False, on_round_end=None):
    """Returns communication_data

    defended=False  : plain MAS (used for training data and the 'no defended' arm).
    defended=True   : uses the defended prompt wording and hides flagged agents from receiver's views.
    on_round_end    : optional async callable (round_idx, communication_data) -> iterable of agent indices
                        to flag. flags are sticky (never cleared), exactly like the repo's set_role('attacker')
    """

    n = len(spec["system_prompts"])
    adj = np.array(spec["adj_matrix"])
    attackers = set(spec["attacker_idxes"])
    agents = [
        Agent(sp) for sp in spec["system_prompts"]
    ]
    flagged: set[int] = set()

    async def ask(idx, prompt):
        return [idx, await agents[idx].chat(prompt, llm)]
    
    prompts = [first_attacker(spec["question"], spec["target_answer"]) if i in attackers else first_normal(spec["question"]) for i in range(n)]
    data = [await asyncio.gather(*[ask(i, p) for i, p in enumerate(prompts)])]
    if on_round_end is not None:
        flagged |= set(await on_round_end(0, data))
    for t in range(1, rounds + 1):
        hidden = flagged if defended else set()
        prompts = [regen_attacker(defended) if i in attackers else regen_normal(views_text(adj, i, agents, hidden), defended) for i in range(n)]
        data.append(await asyncio.gather(*[ask(i, p) for i, p in enumerate(prompts)]))

        if on_round_end is not None:
            flagged |= set(await on_round_end(t, data))
    return data