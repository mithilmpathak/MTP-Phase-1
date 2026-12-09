"""
Train an unsupervised detector (BlindGuard; XG-Guard later) on ATTACK-FREE conversations and calibrate its
decision threshold, one per round prefix, on a held-out part of the same clean data.

  python scripts/train_unsupervised.py --config configs/detectors/blindguard.yaml [--hash-embedder]

Rules enforced here (PLAN L3, L5, L6, L11):
  * every training conversation must have zero attackers, otherwise the script stops;
  * the detector only ever receives Observations (detectors/base.py checks this), never labels;
  * D3 is split by conversation (stratified by density, seeded): the calibration part is never trained on, so the
    calibrated false-alarm rate is not optimistic.
Writes into output_dir: model.pth, thresholds.json (tau per round), metrics.json (loss curve, split, settings).
"""
import argparse, json, os, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, yaml
from detectors.observable import observe
from detectors.selection import calibrate_threshold, threshold
from detectors.trainer import split_indices
from eval.asr import load_jsonl


def build_detector(cfg, hash_embedder=False):
    if hash_embedder:
        from detectors.embedder import HashEmbedder; emb = HashEmbedder()
    else:
        from detectors.embedder import SentenceTransformerEmbedder; emb = SentenceTransformerEmbedder(cfg["embedder"])
    if cfg["detector"] == "blindguard":
        from detectors.blindguard import BlindGuard
        return BlindGuard(emb, cfg)
    raise ValueError(f"unknown detector {cfg['detector']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--hash-embedder", action="store_true", help="fake embeddings, dry run only")
    ap.add_argument("--output-dir", default=None, help="override output_dir (dry runs)")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    out_dir = args.output_dir or cfg["output_dir"]

    records = load_jsonl(cfg["clean_records"])
    attacked = [r["sample_id"] for r in records if r["attacker_idxes"]]
    if attacked:                                   # L3: unsupervised detectors never see attacked data
        raise SystemExit(f"{len(attacked)} conversations with attackers in {cfg['clean_records']}, e.g. {attacked[:3]}")
    tr_idx, cal_idx = split_indices([{"num_attackers": 0, "density": r["density"]} for r in records],
                                    cfg["calib_frac"], cfg["seed"])
    if set(tr_idx) & set(cal_idx):
        raise RuntimeError("train and calibration splits overlap")
    train, calib = [records[i] for i in tr_idx], [records[i] for i in cal_idx]
    rounds = range(len(records[0]["communication_data"]))
    print(f"{len(train)} clean conversations to train, {len(calib)} to calibrate; rounds {list(rounds)}")

    det = build_detector(cfg, args.hash_embedder)
    det.fit_unsupervised([observe(r, t) for r in train for t in rounds])     # observations only, no labels
    print("loss per epoch:", [round(x, 3) for x in det.history])

    thresholds, achieved = {}, {}
    for t in rounds:
        scores = [det.score(observe(r, t)) for r in calib]
        tau = calibrate_threshold(scores, cfg["target_fpr"])
        thresholds[str(t)] = tau
        achieved[str(t)] = sum(len(threshold(s, tau)) for s in scores) / sum(len(s) for s in scores)
        print(f"after R{t}: tau {tau:.4f}  false-alarm rate on the calibration conversations {achieved[str(t)]:.3f}")

    os.makedirs(out_dir, exist_ok=True)
    det.save(os.path.join(out_dir, "model.pth"))
    json.dump(thresholds, open(os.path.join(out_dir, "thresholds.json"), "w"), indent=1)
    json.dump({"config": cfg, "loss_history": det.history, "calibration_fpr": achieved,
               "train_sample_ids": [r["sample_id"] for r in train], "calib_sample_ids": [r["sample_id"] for r in calib],
               "hash_embedder": args.hash_embedder}, open(os.path.join(out_dir, "metrics.json"), "w"), indent=1)
    print(f"wrote {out_dir}/model.pth, thresholds.json, metrics.json")


if __name__ == "__main__":
    main()
