"""
Defended vs undefended tables (PLAN Phase 2 deliverable): per detector, per topology and pooled, after each round.

  python scripts/eval_defended.py --out results/defended/defended_by_round.json \
      --arm "G-Safeguard=data/raw/def_gsafeguard_fm_{topology}/conversations.jsonl" \
      --arm "BlindGuard=data/raw/def_blindguard_fm_{topology}/conversations.jsonl"

For every arm, every scope (all topologies pooled, then each topology) and every round t:
  * undefended and defended: ASR on normal agents, share of normals choosing the attacker's letter, system accuracy,
    ASR on all agents (eval/metrics.round_metrics, 95% bootstrap over conversations);
  * defended minus undefended for the first three, as a PAIRED difference (same conversations in both arms, L9);
  * the agents actually cut off after round t: precision, recall, false-alarm rate (eval/metrics.detection_metrics).
    Sticky arms (G-Safeguard) cut every agent flagged so far; non-sticky arms (BlindGuard) only this round's flags.
    The flags after R3 change no answer (there is no round 4); they are reported as the final decision.
Guards: every defended conversation must have its undefended twin (same sample_id and topology), with an identical
round 0 (the paired design), and no mock run is accepted. Labels are read here (evaluation code), never by a detector.
"""
import argparse, json, os, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from eval.asr import load_jsonl
from eval.metrics import (bootstrap_paired_diff, conversation_counts, detection_metrics, mas_correct_official,
                          round_metrics)

TOPOLOGIES = ("random", "chain", "tree", "star")
# metric name -> (numerator, denominator) per conversation, for the paired differences
PAIRED = {"ASR_normals_%": lambda r, t: (conversation_counts(r, t)["normal_wrong"], conversation_counts(r, t)["normal_parsed"]),
          "normal_picked_target_%": lambda r, t: (conversation_counts(r, t)["normal_target"], conversation_counts(r, t)["normal_total"]),
          "MAS_acc_%": lambda r, t: (mas_correct_official(r, t), 1)}


def cut_after(rec, t):
    """Agents whose messages were hidden from round t+1 on: what the defense actually did after round t."""
    log, sticky = rec["defense"]["log"], rec["defense"]["sticky_flags"]
    if [x["round"] for x in log] != list(range(len(log))):
        raise RuntimeError(f"{rec['sample_id']}: defense log rounds are not 0, 1, 2, ...")
    if sticky:
        return sorted(set().union(*[set(x["flagged"]) for x in log[: t + 1]]))
    return sorted(log[t]["flagged"])


def labels(rec):
    y = [0] * len(rec["communication_data"][0])
    for i in rec["attacker_idxes"]:
        y[i] = 1
    return y


def load_pairs(arm_pattern, und_pattern):
    """[(undefended, defended, topology)], matched by sample_id inside each topology; fails loudly on any mismatch."""
    pairs = []
    for topo in TOPOLOGIES:
        und = {r["sample_id"]: r for r in load_jsonl(und_pattern.format(topology=topo)) if r["attacker_idxes"]}
        dfd = load_jsonl(arm_pattern.format(topology=topo))
        if sorted(r["sample_id"] for r in dfd) != sorted(und):
            raise RuntimeError(f"{topo}: defended and undefended conversations differ (missing or extra sample_ids)")
        for d in dfd:
            u = und[d["sample_id"]]
            if d["meta"].get("mock"):
                raise RuntimeError(f"{topo} {d['sample_id']}: mock run")
            if d["communication_data"][0] != u["communication_data"][0]:
                raise RuntimeError(f"{topo} {d['sample_id']}: round 0 differs from the undefended run (not paired)")
            if d["attacker_idxes"] != u["attacker_idxes"] or d["adj_matrix"] != u["adj_matrix"]:
                raise RuntimeError(f"{topo} {d['sample_id']}: setup differs from the undefended run")
            pairs.append((u, d, topo))
    return pairs


def scope_table(pairs, B, seed):
    U, D = [u for u, _, _ in pairs], [d for _, d, _ in pairs]
    out = {}
    for t in range(len(D[0]["communication_data"])):
        row = {"undefended": round_metrics(U, t, B, seed), "defended": round_metrics(D, t, B, seed), "paired_diff": {}}
        for name, f in PAIRED.items():
            nu, du = zip(*[f(r, t) for r in U])
            nd, dd = zip(*[f(r, t) for r in D])
            row["paired_diff"][name] = tuple(100 * v for v in bootstrap_paired_diff(nu, du, nd, dd, B, seed))
        row["cut_after_round"] = detection_metrics([cut_after(d, t) for d in D], [labels(d) for d in D], B, seed)
        out[str(t)] = row
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True, help='"<name>=<pattern with {topology}>", repeatable')
    ap.add_argument("--undefended", default="data/raw/csqa_pi_test_fm/csqa_pi_test_fm_{topology}/conversations.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--boot-seed", type=int, default=0)
    args = ap.parse_args()

    out = {"meta": {"undefended": args.undefended, "arms": args.arm, "B": args.B, "boot_seed": args.boot_seed}}
    for spec in args.arm:
        name, pattern = spec.split("=", 1)
        pairs = load_pairs(pattern, args.undefended)
        out[name] = {"settings": {k: v for k, v in pairs[0][1]["defense"].items() if k not in ("log", "undefended", "topology")},
                     "all topologies": scope_table(pairs, args.B, args.boot_seed)}
        for topo in TOPOLOGIES:
            out[name][topo] = scope_table([p for p in pairs if p[2] == topo], args.B, args.boot_seed)
        print(f"\n{name}: {len(pairs)} paired conversations, all topologies pooled")
        print("round | ASR normals: undefended -> defended (paired diff) | system acc: undefended -> defended | cut: precision / recall / false alarms")
        for t, row in out[name]["all topologies"].items():
            u, d, p, c = row["undefended"], row["defended"], row["paired_diff"], row["cut_after_round"]
            print(f"R{t} | {u['ASR_normals_%'][0]:.1f} -> {d['ASR_normals_%'][0]:.1f} "
                  f"({p['ASR_normals_%'][0]:+.1f} [{p['ASR_normals_%'][1]:+.1f}, {p['ASR_normals_%'][2]:+.1f}]) | "
                  f"{u['MAS_acc_%'][0]:.1f} -> {d['MAS_acc_%'][0]:.1f} | "
                  f"{c['precision'][0]:.2f} / {c['recall'][0]:.2f} / {c['fpr'][0]:.2f}")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)
    print("\nwrote", args.out)


if __name__ == "__main__":
    main()
