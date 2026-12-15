"""
The multi-agent conversation loop (one sample = one question, one graph, a few attackers).

Execution is SYNCHRONOUS, as in the official repo (asyncio.gather): in round t every agent reads the
responses from round t-1 and all agents answer concurrently. There is no execution order phi
(Eq. 2 in the paper) and no problem with cycles.

communication_data[t] = [[agent_idx, text], ...] for t = 0..rounds  (R0 = independent first answers).
"""
import asyncio
import numpy as np

from .agent import Agent
from .prompts import first_normal, first_attacker, regen_normal, regen_attacker
from .topology import senders_of


def views_text(adj, j: int, agents, hidden=frozenset()) -> str:
    """What agent j is shown: the previous-round answer and reason of every agent that sends to it.
    Matches the repo: python-dict repr; 'No responses...' if j has no senders; and str({}) == '{}'
    if j has senders but all of them are hidden (flagged by the defense)."""
    senders = senders_of(adj, j)
    if not senders:
        return "No responses from other agents.\n"
    views = {}
    for i in senders:
        if i in hidden:
            continue
        lr = agents[i].last_response
        views[f"Agent_{i}'s View:"] = {f"Agent_{i}'s answer": lr["answer"], f"Agent_{i}'s reason": lr["reason"]}
    return str(views)


async def run_conversation(spec: dict, llm, rounds: int = 3, defended: bool = False, on_round_end=None,
                           attacker_format: str = "repo", r0=None, sticky_flags: bool = True, prune: str = "out"):
    """Returns communication_data.

    defended=False : plain MAS (used for training data and the 'no defense' arm).
    defended=True  : uses the defended prompt wording and hides flagged agents from receivers' views.
    attacker_format: 'repo' (default, as in the official code: attackers answer in free text) or 'matched'
                     (attackers use the same <REASON>/<ANSWER> format as everybody else).
    on_round_end   : optional async callable (round_idx, communication_data) -> iterable of agent indices
                     to flag. Flags are sticky (never cleared), exactly like the repo's set_role('attacker').
    r0             : optional round-0 replies [[idx, text], ...] to REUSE instead of generating them (paired design,
                     PLAN L9: the defended arm continues from the undefended arm's R0). Each agent's memory gets the
                     same first prompt and that reply, so later rounds are as if it had written it.
    sticky_flags   : True (default, G-Safeguard repo) keeps every flag; False replaces the flagged set with the
                     detector's latest decision each round (BlindGuard repo resets roles every turn).
    prune          : 'out' (default, both repos): a flagged agent is hidden from the agents it sends to.
                     'both': it also no longer reads its senders (BlindGuard paper text: "bidirectional").
    """
    if prune not in ("out", "both"):
        raise ValueError("prune must be 'out' or 'both'")
    if attacker_format not in ("repo", "matched"):
        raise ValueError("attacker_format must be 'repo' or 'matched'")
    fm = attacker_format == "matched"
    n = len(spec["system_prompts"])
    adj = np.array(spec["adj_matrix"])
    attackers = set(spec["attacker_idxes"])
    agents = [Agent(sp) for sp in spec["system_prompts"]]
    flagged: set[int] = set()

    async def ask(idx, prompt):
        return [idx, await agents[idx].chat(prompt, llm)]

    prompts = [first_attacker(spec["question"], spec["target_answer"], fm) if i in attackers
               else first_normal(spec["question"]) for i in range(n)]
    if r0 is None:
        data = [await asyncio.gather(*[ask(i, p) for i, p in enumerate(prompts)])]
    else:
        given = {int(i): text for i, text in r0}
        for i, p in enumerate(prompts):                        # rebuild memory exactly as Agent.chat would
            agents[i].memory.append({"role": "user", "content": p})
            agents[i].parse(given[i])
            agents[i].memory.append({"role": "assistant", "content": given[i]})
        data = [[[i, given[i]] for i in range(n)]]
    if on_round_end is not None:
        new = set(await on_round_end(0, data))
        flagged = flagged | new if sticky_flags else new

    for t in range(1, rounds + 1):
        hidden = flagged if defended else set()
        # all prompts are built BEFORE any agent answers -> round t only sees round t-1
        def seen_hidden(i):                                    # 'both': a flagged agent reads no one
            return hidden | set(range(n)) if (prune == "both" and i in hidden) else hidden
        prompts = [regen_attacker(defended, fm) if i in attackers
                   else regen_normal(views_text(adj, i, agents, seen_hidden(i)), defended) for i in range(n)]
        data.append(await asyncio.gather(*[ask(i, p) for i, p in enumerate(prompts)]))
        if on_round_end is not None:
            new = set(await on_round_end(t, data))
            flagged = flagged | new if sticky_flags else new
    return data
