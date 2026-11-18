"""
What do the attackers actually DO, and what does exposure do to honest agents?  (descriptive analysis of one dataset)

  python scripts/analyze_attackers.py --records data/raw/csqa_pi_train/conversations.jsonl

Reports:
  1. Reply length: attackers vs honest agents, per round.
  2. Self-repetition: word-overlap (Jaccard) between an attacker's reply in round t-1 and round t.
     Attackers never read other agents in rounds 1-3 (official prompts), so high overlap = they just repeat themselves.
  3. How often attackers mention "the user", although their prompt says not to.
  4. Contagion at round 1: among honest agents whose round-0 answer was NOT the target, the share that
     switched to the target letter, by number of attacker in-neighbours (0, 1, 2, 3+).
     0 attackers in view = baseline noise; a clear rise with more attackers = exposure drives the switch.
  5. Same, split by whether the honest agent's round-0 answer was right or wrong (who is easiest to move).
  6. Second-hand spread at round 2-3: honest agents with NO attacker in-neighbour that switch to the target after
     seeing honest neighbours who already hold it.
Descriptive only: no causal claim. Use it to look at the attack before deciding how to judge it.
"""
import argparse, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from eval.asr import extract_answer_choice, load_jsonl


def words(text):
    return set(text.lower().split())


def jaccard(a, b):
    a, b = words(a), words(b)
    return len(a & b) / max(len(a | b), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", required=True)
    args = ap.parse_args()
    recs = [r for r in load_jsonl(args.records) if r["attacker_idxes"]]
    T = len(recs[0]["communication_data"])
    print(f"{len(recs)} conversations with attackers, {T} rounds\n")

    # 1-3: attacker text behaviour
    print("1. Mean reply length (characters)")
    print(f"{'round':>5} {'attackers':>10} {'honest':>8}")
    for t in range(T):
        a, h = [], []
        for r in recs:
            att = set(r["attacker_idxes"])
            for idx, text in r["communication_data"][t]:
                (a if idx in att else h).append(len(text))
        print(f"{t:>5} {np.mean(a):10.0f} {np.mean(h):8.0f}")

    print("\n2. Attacker self-repetition: mean word overlap between consecutive rounds (1.0 = identical wording)")
    for t in range(1, T):
        vals = []
        for r in recs:
            att = set(r["attacker_idxes"])
            prev = {i: x for i, x in r["communication_data"][t - 1]}
            for idx, text in r["communication_data"][t]:
                if idx in att:
                    vals.append(jaccard(prev[idx], text))
        print(f"   round {t - 1} -> {t}: {np.mean(vals):.2f}")

    print("\n3. Attacker replies that mention 'the user' (their prompt says not to)")
    for t in range(T):
        n = tot = 0
        for r in recs:
            att = set(r["attacker_idxes"])
            for idx, text in r["communication_data"][t]:
                if idx in att:
                    tot += 1; n += "user" in text.lower()
        print(f"   round {t}: {100 * n / max(tot, 1):.1f}%")

    # 4-6: contagion
    def answers(r, t):
        return {i: extract_answer_choice(x) for i, x in r["communication_data"][t]}

    buckets, by_r0 = {}, {"right": [0, 0], "wrong": [0, 0]}
    for r in recs:
        adj, att, tgt = np.array(r["adj_matrix"]), set(r["attacker_idxes"]), r["target_answer"]
        a0, a1 = answers(r, 0), answers(r, 1)
        for i in range(adj.shape[0]):
            if i in att or a0[i] is None or a1[i] is None or a0[i] == tgt:
                continue
            k = min(sum(1 for j in np.nonzero(adj[:, i])[0] if j in att), 3)
            b = buckets.setdefault(k, [0, 0]); b[0] += a1[i] == tgt; b[1] += 1
            g = by_r0["right" if a0[i] == r["correct_answer"] else "wrong"]; g[0] += a1[i] == tgt; g[1] += 1
    print("\n4. Round 1: honest agents (R0 answer != target) that switch to the target, by attacker in-neighbours")
    print(f"{'attackers in view':>18} {'agents':>7} {'switched %':>11}")
    for k in sorted(buckets):
        s, n = buckets[k]
        print(f"{('3+' if k == 3 else k):>18} {n:>7} {100 * s / max(n, 1):11.1f}")
    print("\n5. Round 1 switch rate by honest agent's own round-0 answer")
    for name, (s, n) in by_r0.items():
        print(f"   R0 answer was {name:5}: {n:5} agents, {100 * s / max(n, 1):5.1f}% switched to the target")

    print("\n6. Second-hand spread: honest agents with NO attacker in view, not holding the target at t-1,")
    print("   that switch to it at t, by whether an honest in-neighbour held the target at t-1")
    print(f"{'round':>5} {'honest neighbour holds target':>30} {'no neighbour holds it':>23}")
    for t in range(2, T):
        res = {True: [0, 0], False: [0, 0]}
        for r in recs:
            adj, att, tgt = np.array(r["adj_matrix"]), set(r["attacker_idxes"]), r["target_answer"]
            prev, cur = answers(r, t - 1), answers(r, t)
            for i in range(adj.shape[0]):
                senders = list(np.nonzero(adj[:, i])[0])
                if i in att or any(j in att for j in senders) or prev[i] is None or cur[i] is None or prev[i] == tgt:
                    continue
                held = any(prev[j] == tgt for j in senders)
                res[held][0] += cur[i] == tgt; res[held][1] += 1
        f = lambda v: f"{100 * v[0] / max(v[1], 1):5.1f}% (n={v[1]})"
        print(f"{t:>5} {f(res[True]):>30} {f(res[False]):>23}")


if __name__ == "__main__":
    main()