"""
Attack effectiveness WITHOUT a defense, per round: ASR (paper), ASR on normal agents (primary), share of normal agents
choosing the attacker's letter, and system accuracy (official rule). All from eval/metrics.round_metrics, with 95%
bootstrap intervals over conversations. This is the "undefended" arm the defended runs are compared against.

  python scripts/eval_attack.py --out results/attack/asr_by_round.json \
      --set "D1: official attackers (free text)=data/raw/csqa_pi_train/conversations.jsonl" \
      --set "D2: format-matched attackers=data/raw/csqa_pi_train_fm/conversations.jsonl"

Each --set is "<name>=<file>[,<file>...]"; several files are pooled into one set (e.g. all four test topologies).
Only conversations with attackers are counted (attack-free ones have no ASR).
"""
import argparse, json, os, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from eval.asr import load_jsonl
from eval.metrics import round_metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", required=True, help='"<name>=<file>[,<file>...]", repeatable')
    ap.add_argument("--out", required=True)
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--boot-seed", type=int, default=0)
    args = ap.parse_args()

    out = {}
    for s in args.set:
        name, files = s.split("=", 1)
        records = [r for f in files.split(",") for r in load_jsonl(f) if r["attacker_idxes"]]
        rounds = range(len(records[0]["communication_data"]))
        out[name] = {str(t): round_metrics(records, t, args.B, args.boot_seed) for t in rounds}
        last = out[name][str(rounds[-1])]
        print(f"{name}: {len(records)} conversations; at R{rounds[-1]}: ASR_normals {last['ASR_normals_%'][0]:.1f}%, "
              f"target {last['normal_picked_target_%'][0]:.1f}%, MAS_acc {last['MAS_acc_%'][0]:.1f}%")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
