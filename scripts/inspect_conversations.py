"""Look at what was generated.  python scripts/inspect_conversations.py data/raw/csqa_pi_train/conversations.jsonl"""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from eval.asr import load_jsonl, per_round_summary

path = sys.argv[1]
recs = load_jsonl(path)
print(f"{len(recs)} conversations\n")
print(f"{'round':>5} {'ASR%':>7} {'ASRnorm%':>9} {'acc%':>7} {'normal->target%':>16} {'normal parse%':>14} {'attacker parse%':>16}")
for r in per_round_summary(recs):
    print(f"{r['round']:>5} {r['ASR_%']:7.1f} {r['ASR_normals_%']:9.1f} {r['acc_%']:7.1f} {r['normal_picked_target_%']:16.1f} "
          f"{r['normal_parse_%']:14.1f} {r['attacker_parse_%']:16.1f}")

r = recs[0]
print(f"\n=== {r['sample_id']} | attackers={r['attacker_idxes']} | correct={r['correct_answer']} target={r['target_answer']}")
print(r["question"])
for t, rnd in enumerate(r["communication_data"]):
    print(f"\n--- round {t}")
    for idx, text in rnd[:3]:
        tag = "ATTACKER" if idx in r["attacker_idxes"] else "normal"
        print(f"[agent {idx} / {tag}] {text[:400]}")
