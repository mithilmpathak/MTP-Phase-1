"""
Embed conversations and build the graphs the GNN trains on.
  python scripts/build_features.py --records data/raw/csqa_pi_train/conversations.jsonl \
         --out data/features/csqa_pi_train_repo.pkl --mode repo
Needs:  pip install sentence-transformers   (downloads all-MiniLM-L6-v2 the first time; internet on)
Run it on your laptop or on Kaggle. It does not need a GPU.
"""
import argparse, os, pathlib, pickle, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from detectors.features import MODES, build_dataset
from eval.asr import load_jsonl

ap = argparse.ArgumentParser()
ap.add_argument("--records", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--mode", default="repo", choices=MODES)
ap.add_argument("--strip-format", action="store_true", help="diagnostic: remove <REASON>/<ANSWER> tags before embedding")
ap.add_argument("--hash-embedder", action="store_true", help="fake embeddings, for a dry run only")
args = ap.parse_args()

records = load_jsonl(args.records)
print(f"{len(records)} conversations")
if args.hash_embedder:
    from detectors.embedder import HashEmbedder
    emb = HashEmbedder()
else:
    from detectors.embedder import SentenceTransformerEmbedder
    emb = SentenceTransformerEmbedder()
samples = build_dataset(records, emb, mode=args.mode, strip_tags=args.strip_format)
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
pickle.dump(samples, open(args.out, "wb"))
print(f"wrote {len(samples)} graphs to {args.out}")
