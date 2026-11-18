"""
SHORTCUT AUDIT. Run this on any conversation file BEFORE trusting a detector result built on it.

For every round it asks: how well can very simple signals tell attackers from normal agents, using NO
graph and (mostly) NO learning? If a one-line rule scores ~1.0, a detector that scores ~1.0 on the same
data has proven nothing about topology or about 'malicious behaviour'.

Signals (AUROC, higher = more attacker-like; the heuristics are shown direction-free, i.e. max(a, 1-a)):
  no_answer_tag     reply has no '<ANSWER>: X'                  (format cue)
  reply_length      number of characters                         (style cue)
  answer_outlier    parsed answer differs from the group's majority
  raw_sim_outlier   BlindGuard's Eq. 7 on RAW sentence embeddings: -mean cosine similarity to all agents (no training)
  own_text_probe    logistic regression on the agent's OWN reply embedding, grouped 5-fold CV (no graph at all)

  python scripts/audit_shortcuts.py --records data/raw/csqa_pi_train/conversations.jsonl [--strip-format] [--no-embed]
"""
import argparse, json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from eval.asr import extract_answer_choice, load_jsonl
from eval.auc import auroc, bootstrap_auroc


def node_texts(rec, t):
    replies = {idx: text for idx, text in rec["communication_data"][t]}
    return [replies[i] for i in range(len(rec["system_prompts"]))]


def labels_of(rec):
    att = set(rec["attacker_idxes"])
    return np.array([int(i in att) for i in range(len(rec["system_prompts"]))])


def answer_outlier(texts):
    ans = [extract_answer_choice(x) for x in texts]
    parsed = [a for a in ans if a is not None]
    if not parsed:
        return np.zeros(len(texts))
    maj = max(set(parsed), key=parsed.count)
    return np.array([float(a is not None and a != maj) for a in ans])


def raw_sim_outlier(E):
    E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-12)
    return -(E @ E.T).mean(axis=1)


def grouped_probe_scores(X, y, groups, folds=5, seed=0, steps=300):
    """Out-of-fold scores of a logistic regression, folds split by conversation."""
    import torch
    rng = np.random.default_rng(seed)
    uniq = rng.permutation(np.unique(groups))
    fold_of = {g: k % folds for k, g in enumerate(uniq)}
    f = np.array([fold_of[g] for g in groups])
    out = np.full(len(y), 0.0)
    for k in range(folds):
        tr, te = f != k, f == k
        if len(np.unique(y[tr])) < 2:
            continue
        Xt = torch.tensor(X[tr], dtype=torch.float32); yt = torch.tensor(y[tr], dtype=torch.float32)
        w = torch.zeros(X.shape[1], requires_grad=True); b = torch.zeros(1, requires_grad=True)
        opt = torch.optim.Adam([w, b], lr=0.05, weight_decay=1e-3)
        for _ in range(steps):
            opt.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(Xt @ w + b, yt)
            loss.backward(); opt.step()
        out[te] = (torch.tensor(X[te], dtype=torch.float32) @ w + b).detach().numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", required=True)
    ap.add_argument("--strip-format", action="store_true", help="remove <REASON>/<ANSWER> tags before embedding")
    ap.add_argument("--no-embed", action="store_true", help="only the cheap text rules (no sentence model, no probe)")
    ap.add_argument("--hash-embedder", action="store_true", help="fake embeddings, dry run only")
    ap.add_argument("--out", default=None, help="write the table as JSON")
    args = ap.parse_args()

    recs = [r for r in load_jsonl(args.records) if 0 < len(r["attacker_idxes"]) < len(r["system_prompts"])]
    print(f"{len(recs)} conversations with at least one attacker\n")
    n_rounds = len(recs[0]["communication_data"])
    emb = None
    if not args.no_embed:
        if args.hash_embedder:
            from detectors.embedder import HashEmbedder; emb = HashEmbedder()
        else:
            from detectors.embedder import SentenceTransformerEmbedder; emb = SentenceTransformerEmbedder()
    from detectors.features import strip_format

    rows = {}
    def add(name, t, per_graph):
        rows.setdefault(name, {})[t] = bootstrap_auroc(per_graph)

    for t in range(n_rounds):
        pg = {k: [] for k in ("no_answer_tag", "reply_length", "answer_outlier", "raw_sim_outlier")}
        Xs, ys, gs, sizes = [], [], [], []
        for gi, r in enumerate(recs):
            texts, y = node_texts(r, t), labels_of(r)
            pg["no_answer_tag"].append((np.array([float(extract_answer_choice(x) is None) for x in texts]), y))
            pg["reply_length"].append((np.array([float(len(x)) for x in texts]), y))
            pg["answer_outlier"].append((answer_outlier(texts), y))
            if emb is not None:
                E = emb.embed([strip_format(x) if args.strip_format else x for x in texts])
                pg["raw_sim_outlier"].append((raw_sim_outlier(E), y))
                Xs.append(E); ys.append(y); gs.append(np.full(len(y), gi)); sizes.append(len(y))
        for name, per_graph in pg.items():
            if per_graph:
                add(name, t, per_graph)
        if emb is not None:
            sc = grouped_probe_scores(np.concatenate(Xs), np.concatenate(ys), np.concatenate(gs))
            cuts = np.cumsum([0] + sizes)
            add("own_text_probe", t, [(sc[cuts[i]:cuts[i + 1]], ys[i]) for i in range(len(recs))])

    direction_free = {"no_answer_tag", "reply_length", "answer_outlier"}
    print(f"{'signal':<17}" + "".join(f"{'round ' + str(t):>24}" for t in range(n_rounds)))
    warn, table = [], {}
    for name, per_t in rows.items():
        cells = []
        for t in range(n_rounds):
            a, lo, hi = per_t[t]
            if name in direction_free and a < 0.5:
                a, lo, hi = 1 - a, 1 - hi, 1 - lo
            cells.append(f"{a:6.3f} [{lo:5.3f},{hi:5.3f}]")
            table.setdefault(name, {})[t] = (a, lo, hi)
            if a >= 0.9:
                warn.append((name, t, a))
        print(f"{name:<17}" + "".join(f"{c:>24}" for c in cells))
    print()
    if warn:
        print("SHORTCUT WARNING: a trivial signal reaches AUROC >= 0.9:")
        for name, t, a in warn:
            print(f"   {name} at round {t}: {a:.3f}")
        print("A detector's high AUROC on this data does not demonstrate topology-aware or semantic detection.")
    else:
        print("No trivial signal reaches 0.9. (Not proof of a clean benchmark, but the cheap leaks are absent.)")
    if args.out:
        json.dump({k: {str(t): v for t, v in d.items()} for k, d in table.items()}, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
