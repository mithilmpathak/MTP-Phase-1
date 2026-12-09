"""
Evaluate trained unsupervised detectors on ATTACKED conversations they never saw (here: all of D2), after each round.

  PYTHONHASHSEED=0 python scripts/eval_unsupervised.py --records data/raw/csqa_pi_train_fm/conversations.jsonl \
      --config configs/detectors/blindguard.yaml --config configs/detectors/blindguard_selfonly.yaml \
      --subset-from results/csqa_pi_fm_repo/auroc_by_round.json --out-dir results/blindguard_d3_on_d2

For every detector and round t (the detector sees only rounds 0..t, via observe()):
  * AUROC on all conversations, and on the subset G-Safeguard was validated on (like-for-like table);
  * at the threshold calibrated on clean data (thresholds.json): precision, recall, false-alarm rate (L5);
  * oracle top-K (K = true number of attackers, the papers' setting): recall; reported separately (L5).
Baseline: raw-embedding outlier (BlindGuard Eq. 7 without training) with the same sentence model.
Labels are read here (evaluation code), never by a detector. 95% intervals: bootstrap over conversations.
"""
import argparse, json, os, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np, yaml
from detectors.features import labels_from_record
from detectors.observable import observe
from detectors.selection import oracle_topk, threshold
from eval.asr import load_jsonl
from eval.auc import bootstrap_auroc
from eval.metrics import bootstrap_ratio, detection_metrics
from eval_auroc_rounds import plot
from train_unsupervised import build_detector

RAW = "raw-embedding outlier"


def raw_outlier(det, obs):
    E = np.asarray(det.embedder.embed(list(obs.replies[-1])), dtype=float)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    S = E @ E.T
    return -(S.sum(1) - 1) / (len(E) - 1)          # same rule as the trained score, on raw embeddings


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", required=True, help="attacked conversations the detectors never trained on")
    ap.add_argument("--config", action="append", required=True, help="detector config(s); repeatable")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--subset-from", default=None, help="auroc_by_round.json of G-Safeguard: its validation ids and AUROC")
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--boot-seed", type=int, default=0)
    ap.add_argument("--title", default="Unsupervised detectors (trained on attack-free D3) on D2")
    ap.add_argument("--hash-embedder", action="store_true")
    ap.add_argument("--checkpoint-root", default=None, help="override output_dir parent (dry runs)")
    args = ap.parse_args()

    records = [r for r in load_jsonl(args.records) if r["attacker_idxes"]]
    rounds = list(range(len(records[0]["communication_data"])))
    labels = [labels_from_record(r) for r in records]
    ref = json.load(open(args.subset_from)) if args.subset_from else None
    subset = [i for i, r in enumerate(records) if ref and r["sample_id"] in set(ref["meta"]["val_sample_ids"])]
    print(f"{len(records)} attacked conversations; subset of {len(subset)}")

    dets = {}
    for path in args.config:
        cfg = yaml.safe_load(open(path))
        d = build_detector(cfg, args.hash_embedder)
        ck = cfg["output_dir"] if args.checkpoint_root is None else os.path.join(args.checkpoint_root, os.path.basename(cfg["output_dir"]))
        d.load(os.path.join(ck, "model.pth"))
        name = "BlindGuard" + ("" if cfg["model"]["use_neighbour"] or cfg["model"]["use_global"] else " (self only, ablation)")
        dets[name] = (d, json.load(open(os.path.join(ck, "thresholds.json"))), path)
    first = next(iter(dets.values()))[0]

    out = {"meta": {"records": args.records, "configs": args.config, "n": len(records), "subset_n": len(subset),
                    "B": args.B, "boot_seed": args.boot_seed, "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED"),
                    "hash_embedder": args.hash_embedder},
           "auroc_all": {}, "auroc_subset": {}, "at_threshold_all": {}, "oracle_topk_recall_all": {}}
    for name in list(dets) + [RAW]:
        for key in ("auroc_all", "auroc_subset", "at_threshold_all", "oracle_topk_recall_all"):
            out[key][name] = {}
    for t in rounds:
        obs = [observe(r, t) for r in records]
        for name in list(dets) + [RAW]:
            scores = [raw_outlier(first, o) for o in obs] if name == RAW else [dets[name][0].score(o) for o in obs]
            per = list(zip(scores, labels))
            out["auroc_all"][name][str(t)] = bootstrap_auroc(per, B=args.B, seed=args.boot_seed)
            if subset:
                out["auroc_subset"][name][str(t)] = bootstrap_auroc([per[i] for i in subset], B=args.B, seed=args.boot_seed)
            k_true = [int(y.sum()) for y in labels]
            hits = [len(set(oracle_topk(s, k)) & set(np.flatnonzero(y))) for s, k, y in zip(scores, k_true, labels)]
            out["oracle_topk_recall_all"][name][str(t)] = bootstrap_ratio(hits, k_true, args.B, args.boot_seed)
            if name != RAW:
                tau = dets[name][1][str(t)]
                out["at_threshold_all"][name][str(t)] = detection_metrics([threshold(s, tau) for s in scores], labels,
                                                                         B=args.B, seed=args.boot_seed)
        print(f"after R{t}: " + "  ".join(f"{n} {out['auroc_all'][n][str(t)][0]:.3f}" for n in list(dets) + [RAW]))

    os.makedirs(args.out_dir, exist_ok=True)
    json.dump(out, open(os.path.join(args.out_dir, "auroc_by_round.json"), "w"), indent=1)
    if subset:   # like-for-like chart on G-Safeguard's validation conversations
        table = {"G-Safeguard (GNN, supervised)": ref["auroc"]["G-Safeguard (GNN)"], **out["auroc_subset"]}
        plot(table, rounds, args.title, f"AUROC on the {len(subset)} D2 conversations G-Safeguard was validated on; "
             f"95% bootstrap intervals over conversations.\nUnsupervised detectors trained only on attack-free D3. "
             f"Dashed: 0.5 = chance, 0.9 = audit shortcut line.", os.path.join(args.out_dir, "auroc_by_round.png"),
             methods=list(table))
    print(f"wrote {args.out_dir}/auroc_by_round.json" + (" and .png" if subset else ""))


if __name__ == "__main__":
    main()
