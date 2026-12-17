"""
Paired comparison of two DEFENDED arms on the same test conversations (both continue the same undefended R0, so
the difference between defenses is paired, rule L9): ASR on normal agents and system accuracy, arm B minus arm A.

  python scripts/compare_defended.py --pair gsafeguard,method_a_thr --pair blindguard,method_a_top3 [--rounds 1,3]
Arm names are the <name> in data/raw/def_<name>_fm_<topology>/conversations.jsonl; all four topologies are pooled.
"""
import argparse, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from eval.asr import load_jsonl
from eval.metrics import bootstrap_paired_diff, conversation_counts, mas_correct_official

TOPOLOGIES = ("random", "chain", "tree", "star")


def arm(name, pattern):
    return {(t, r["sample_id"]): r for t in TOPOLOGIES for r in load_jsonl(pattern.format(name=name, topology=t))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", action="append", required=True, help='"<arm A>,<arm B>": prints B minus A; repeatable')
    ap.add_argument("--pattern", default="data/raw/def_{name}_fm_{topology}/conversations.jsonl")
    ap.add_argument("--rounds", default="1,2,3")
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--boot-seed", type=int, default=0)
    args = ap.parse_args()
    f = lambda p: f"{100 * p[0]:+.1f} [{100 * p[1]:+.1f}, {100 * p[2]:+.1f}]"
    for pair in args.pair:
        a, b = pair.split(",")
        A, B = arm(a, args.pattern), arm(b, args.pattern)
        keys = sorted(A)
        if keys != sorted(B):
            raise RuntimeError(f"{a} and {b} do not cover the same conversations")
        for t in (int(x) for x in args.rounds.split(",")):
            if any(A[k]["communication_data"][0] != B[k]["communication_data"][0] for k in keys):
                raise RuntimeError("round 0 differs between the arms (not paired)")
            ca, cb = [conversation_counts(A[k], t) for k in keys], [conversation_counts(B[k], t) for k in keys]
            asr = bootstrap_paired_diff([c["normal_wrong"] for c in ca], [c["normal_parsed"] for c in ca],
                                        [c["normal_wrong"] for c in cb], [c["normal_parsed"] for c in cb], args.B, args.boot_seed)
            acc = bootstrap_paired_diff([mas_correct_official(A[k], t) for k in keys], [1] * len(keys),
                                        [mas_correct_official(B[k], t) for k in keys], [1] * len(keys), args.B, args.boot_seed)
            print(f"{b} minus {a}, R{t}: ASR normals {f(asr)} | system accuracy {f(acc)}")


if __name__ == "__main__":
    main()
