"""
How good is the detector at the moment the defense would actually use it?

The defense runs the detector after round 0, 1, 2 and 3, each time on ONLY the rounds so far (the edge
attribute then averages 1, 2, 3 or 4 turns), whereas training always used all 4 turns. This script scores the
trained detector on the held-out validation graphs for every such prefix, next to a trivial baseline that
uses no learning at all: "an agent whose reply has no <ANSWER> tag is the attacker".

  python scripts/eval_detector_rounds.py --records data/raw/csqa_pi_train/conversations.jsonl \
         --config configs/detector.yaml --mode repo [--split val|all]
Uncertainty: 95% bootstrap interval over graphs (agents in one graph are not independent).
"""
import argparse, os, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, torch, yaml
from detectors.features import build_dataset
from detectors.gat import MyGAT
from detectors.trainer import collate, split_indices
from eval.asr import extract_answer_choice, load_jsonl

ap = argparse.ArgumentParser()
ap.add_argument("--records", required=True)
ap.add_argument("--config", required=True)
ap.add_argument("--mode", default="repo")
ap.add_argument("--split", default="val", choices=["val", "all"])
ap.add_argument("--strip-format", action="store_true", help="must match how the checkpoint was trained")
ap.add_argument("--hash-embedder", action="store_true", help="fake embeddings, dry run only")
args = ap.parse_args()

cfg = yaml.safe_load(open(args.config))
if cfg.get("shuffle_edges") is not None:   # would silently evaluate a shuffled-edge checkpoint on real graphs
    raise SystemExit("shuffled-edge checkpoints: use scripts/eval_auroc_rounds.py, which applies the same rewiring")
records = load_jsonl(args.records)
_, val_idx = split_indices([{"num_attackers": r.get("num_attackers"), "density": r.get("density")} for r in records],
                           cfg.get("val_frac", 0.2), cfg["seed"])
use = list(range(len(records))) if args.split == "all" else val_idx
recs = [records[i] for i in use]
print(f"{len(recs)} graphs ({args.split} split)")

if args.hash_embedder:
    from detectors.embedder import HashEmbedder; emb = HashEmbedder()
else:
    from detectors.embedder import SentenceTransformerEmbedder; emb = SentenceTransformerEmbedder()

n_rounds = len(recs[0]["communication_data"])
probe = build_dataset(recs[:1], emb, args.mode, upto=0, log=lambda *_: None, strip_tags=args.strip_format)[0]
m = cfg["model"]
model = MyGAT(probe.x.shape[1], m["hidden_dim"], 1, heads=m["heads"], edge_dim=probe.edge_attr.shape[-1],
              num_layers=m["layers"], dropout=m["dropout"])
model.load_state_dict(torch.load(os.path.join(cfg["output_dir"], "best.pth"), map_location="cpu"))
model.eval()


def counts(pred, y):
    pred, y = np.asarray(pred), np.asarray(y)
    return np.array([((pred == 1) & (y == 1)).sum(), ((pred == 1) & (y == 0)).sum(),
                     ((pred == 0) & (y == 1)).sum(), ((pred == 0) & (y == 0)).sum()])   # tp fp fn tn


def summarise(per_graph):                       # per_graph: (G, 4) array of tp fp fn tn
    tp, fp, fn, tn = per_graph.sum(0)
    acc = (tp + tn) / max(per_graph.sum(), 1)
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return acc, prec, rec


def with_ci(per_graph, rng, B=1000):
    accs = []
    for _ in range(B):
        accs.append(summarise(per_graph[rng.integers(len(per_graph), size=len(per_graph))])[0])
    return np.percentile(accs, [2.5, 97.5])


rng = np.random.default_rng(0)
print(f"\n{'after round':>11} | {'GNN acc%':>9} {'95% CI':>14} {'prec':>5} {'rec':>5} | {'no-tag baseline acc%':>21} {'prec':>5} {'rec':>5}")
for t in range(n_rounds):
    graphs = build_dataset(recs, emb, args.mode, upto=t, log=lambda *_: None, strip_tags=args.strip_format)
    gnn, base = [], []
    for g, r in zip(graphs, recs):
        x, y, ei, ea = collate([g])
        with torch.no_grad():
            pred = (torch.sigmoid(model(x, ei, ea)).view(-1) >= 0.5).int().numpy()
        gnn.append(counts(pred, g.y))
        replies = {idx: text for idx, text in r["communication_data"][t]}
        base.append(counts([int(extract_answer_choice(replies[i]) is None) for i in range(len(g.y))], g.y))
    gnn, base = np.array(gnn), np.array(base)
    (ga, gp, gr), (ba, bp, br) = summarise(gnn), summarise(base)
    lo, hi = with_ci(gnn, rng)
    print(f"{t:>11} | {100*ga:9.1f} [{100*lo:5.1f},{100*hi:5.1f}] {gp:5.2f} {gr:5.2f} | {100*ba:21.1f} {bp:5.2f} {br:5.2f}")
