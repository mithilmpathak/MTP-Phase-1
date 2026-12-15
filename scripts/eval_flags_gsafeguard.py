"""
Decision-rule metrics for a trained G-Safeguard checkpoint on its D2 validation conversations, after each round:
the AUROC tables (eval_auroc_rounds.py) rank agents; this asks what happens when agents are actually FLAGGED.

  * threshold rule of the official repo: flag sigmoid >= 0.5 (we use > 0.5, selection.threshold; equal except
    for a score of exactly 0.5): precision, recall, false-alarm rate (eval/metrics.detection_metrics);
  * oracle top-K (K = true number of attackers, the papers' test setting, L5): recall, reported separately.
The AUROC is recomputed too and compared with the stored auroc_by_round.json as a reproducibility check.

  PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 python scripts/eval_flags_gsafeguard.py \
      --records data/raw/csqa_pi_train_fm/conversations.jsonl --config configs/detector_fm.yaml \
      --out-dir results/csqa_pi_fm_repo            # add --mode paper for the paper-feature checkpoint
Writes flags_by_round.json into --out-dir (which must already hold auroc_by_round.json). Same validation split,
features and shuffling as eval_auroc_rounds.py. Labels are read here (evaluation code), never by the detector.
"""
import argparse, json, os, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, torch, yaml
from detectors.features import build_dataset, shuffle_senders
from detectors.gat import MyGAT
from detectors.selection import oracle_topk, threshold
from detectors.trainer import collate, split_indices
from eval.asr import load_jsonl
from eval.auc import bootstrap_auroc
from eval.metrics import bootstrap_ratio, detection_metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", required=True)
    ap.add_argument("--config", required=True, help="the detector config the checkpoint was trained with")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--mode", default="repo")
    ap.add_argument("--tau", type=float, default=0.5, help="official repo threshold on the sigmoid")
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--boot-seed", type=int, default=0)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    stored = json.load(open(os.path.join(args.out_dir, "auroc_by_round.json")))
    records = load_jsonl(args.records)
    _, va_idx = split_indices([{"num_attackers": r.get("num_attackers"), "density": r.get("density")}
                               for r in records], cfg.get("val_frac", 0.2), cfg["seed"])
    va = [records[i] for i in va_idx]
    if [r["sample_id"] for r in va] != stored["meta"]["val_sample_ids"]:
        raise RuntimeError("validation split differs from the one in auroc_by_round.json")

    from detectors.embedder import SentenceTransformerEmbedder
    emb = SentenceTransformerEmbedder()
    probe_g = build_dataset(va[:1], emb, args.mode, upto=0, log=lambda *_: None)[0]
    m = cfg["model"]
    model = MyGAT(probe_g.x.shape[1], m["hidden_dim"], 1, heads=m["heads"], edge_dim=probe_g.edge_attr.shape[-1],
                  num_layers=m["layers"], dropout=m["dropout"])
    model.load_state_dict(torch.load(os.path.join(cfg["output_dir"], "best.pth"), map_location="cpu"))
    model.eval()

    shuffle = cfg.get("shuffle_edges")
    out = {"meta": {"records": args.records, "config": args.config, "mode": args.mode, "tau": args.tau,
                    "n_val_conversations": len(va), "B": args.B, "boot_seed": args.boot_seed},
           "auroc": {}, "at_threshold": {}, "oracle_topk_recall": {}}
    for t in range(len(va[0]["communication_data"])):
        graphs = build_dataset(va, emb, args.mode, upto=t, log=lambda *_: None)
        if shuffle is not None:
            graphs = [shuffle_senders(g, shuffle["seed"]) for g in graphs]
        scores, labels = [], []
        for g in graphs:
            x, y, ei, ea = collate([g])
            with torch.no_grad():
                scores.append(torch.sigmoid(model(x, ei, ea)).view(-1).numpy())
            labels.append(np.asarray(g.y).astype(int))
        out["auroc"][str(t)] = bootstrap_auroc(list(zip(scores, labels)), B=args.B, seed=args.boot_seed)
        ref = stored["auroc"]["G-Safeguard (GNN)"][str(t)][0]
        if abs(out["auroc"][str(t)][0] - ref) > 1e-6:
            raise RuntimeError(f"R{t}: AUROC {out['auroc'][str(t)][0]:.6f} does not reproduce the stored {ref:.6f}")
        out["at_threshold"][str(t)] = detection_metrics([threshold(s, args.tau) for s in scores], labels,
                                                        B=args.B, seed=args.boot_seed)
        k = [int(y.sum()) for y in labels]
        hits = [len(set(oracle_topk(s, kk)) & set(np.flatnonzero(y))) for s, kk, y in zip(scores, k, labels)]
        out["oracle_topk_recall"][str(t)] = bootstrap_ratio(hits, k, args.B, args.boot_seed)
        a = out["at_threshold"][str(t)]
        print(f"after R{t}: AUROC {out['auroc'][str(t)][0]:.3f} (= stored)  precision {a['precision'][0]:.3f}  "
              f"recall {a['recall'][0]:.3f}  FPR {a['fpr'][0]:.3f}  top-K recall {out['oracle_topk_recall'][str(t)][0]:.3f}")
    json.dump(out, open(os.path.join(args.out_dir, "flags_by_round.json"), "w"), indent=1)
    print(f"wrote {args.out_dir}/flags_by_round.json")


if __name__ == "__main__":
    main()
