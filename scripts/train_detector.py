"""
Train the detector.
  python scripts/train_detector.py --config configs/detector.yaml
"""
import argparse, json, os, pathlib, pickle, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import torch, yaml
from detectors.features import shuffle_senders
from detectors.gat import MyGAT
from detectors.trainer import fit, split_samples, evaluate

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
cfg = yaml.safe_load(open(ap.parse_args().config))

torch.manual_seed(cfg["seed"])
samples = pickle.load(open(cfg["features"], "rb"))
shuffle = cfg.get("shuffle_edges")      # control (PLAN L7): {seed: k} rewires senders; absent = the real graph
if shuffle is not None:
    samples = [shuffle_senders(s, shuffle["seed"]) for s in samples]
    print(f"shuffled-edge control: senders rewired with seed {shuffle['seed']}")
train_set, val_set = split_samples(samples, cfg.get("val_frac", 0.2), cfg["seed"])
print(f"{len(train_set)} train graphs, {len(val_set)} validation graphs")

m = cfg["model"]
model = MyGAT(in_channels=samples[0].x.shape[1], hidden_channels=m["hidden_dim"], out_channels=1,
              heads=m["heads"], edge_dim=samples[0].edge_attr.shape[-1], num_layers=m["layers"], dropout=m["dropout"])
device = "cuda" if torch.cuda.is_available() else "cpu"
out_dir = cfg["output_dir"]; os.makedirs(out_dir, exist_ok=True)
ckpt = os.path.join(out_dir, "best.pth")
t = cfg["train"]
history = fit(model, train_set, val_set, epochs=t["epochs"], lr=t["lr"], weight_decay=t["weight_decay"],
              batch_size=t["batch_size"], device=device, seed=cfg["seed"], ckpt_path=ckpt,
              select_by=t.get("select_by", "acc"))
model.load_state_dict(torch.load(ckpt, map_location=device))
final = evaluate(model, val_set, device)
json.dump({"history": history, "best_val": final, "config": cfg}, open(os.path.join(out_dir, "metrics.json"), "w"), indent=1)
print("best checkpoint on validation:", {k: round(v, 3) for k, v in final.items()})
