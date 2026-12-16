"""
Train Method A or Method B once (one seed) on the D2 training split and SAVE it, for the defended runs on Kaggle.
scripts/research_pi.py trains the same models in memory for the AUROC tables; this script only adds saving.

  HF_HUB_OFFLINE=1 python scripts/train_ab.py --config configs/detectors/method_a.yaml
  HF_HUB_OFFLINE=1 python scripts/train_ab.py --config configs/detectors/method_b.yaml
Writes <output_dir>/model.json (A) or model.pth (B) plus config.yaml. Training data: every round prefix (R0..R3) of
the 159 D2 training conversations (the split G-Safeguard uses); validation and test conversations are never read.
"""
import argparse, os, pathlib, shutil, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import yaml
from detectors.features import labels_from_record
from detectors.observable import observe
from detectors.trainer import split_indices
from eval.asr import load_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    if os.path.exists(cfg["output_dir"]):
        raise RuntimeError(f"{cfg['output_dir']} exists; never overwrite a checkpoint (CLAUDE.md section 6)")
    R = load_jsonl(cfg["train_records"])
    tr_idx, _ = split_indices([{"num_attackers": r["num_attackers"], "density": r["density"]} for r in R],
                              cfg["val_frac"], 0)
    train = [R[i] for i in tr_idx]
    rounds = range(len(train[0]["communication_data"]))
    obs = [observe(r, t) for r in train for t in rounds]
    y = [labels_from_record(r) for r in train for t in rounds]
    print(f"{cfg['detector']}: {len(train)} training conversations, {len(obs)} observations")
    os.makedirs(cfg["output_dir"])
    if cfg["detector"] == "method_a":
        from detectors.dynamics import AnswerDynamics
        det = AnswerDynamics({"seed": cfg["seed"], "C": cfg["C"]})
        det.fit_supervised(obs, y)
        det.save(os.path.join(cfg["output_dir"], "model.json"))
    elif cfg["detector"] == "method_b":
        from detectors.embedder import SentenceTransformerEmbedder
        from detectors.interaction import InteractionGAT
        det = InteractionGAT(SentenceTransformerEmbedder(cfg["embedder"]),
                             {k: cfg[k] for k in ("seed", "node_dynamics", "model", "train")})
        det.fit_supervised(obs, y)
        det.save(os.path.join(cfg["output_dir"], "model.pth"))
    else:
        raise ValueError(f"unknown detector {cfg['detector']}")
    shutil.copy(args.config, os.path.join(cfg["output_dir"], "config.yaml"))
    print("saved to", cfg["output_dir"])


if __name__ == "__main__":
    main()
