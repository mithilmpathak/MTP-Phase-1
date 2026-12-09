"""
Detection AUROC of a trained G-Safeguard checkpoint after each round, next to graph-free baselines, all on the
SAME held-out validation conversations (the split train_detector.py used: same records, order, val_frac, seed).

Why AUROC: it is threshold-free (rule L5), and it is the unit of the shortcut audit, so the two can be compared.
The GNN scores are its sigmoid outputs; the defense would see only rounds 0..t, so features are rebuilt with upto=t.

Baselines (none of them uses the graph; definitions shared with scripts/audit_shortcuts.py):
  reply_length     number of characters (no training)
  answer_outlier   parsed answer differs from the group's majority (no training)
  raw_sim_outlier  BlindGuard Eq. 7 on raw sentence embeddings: -mean cosine similarity (no training)
  own_text_probe   logistic regression on the agent's own reply embedding at round t, trained on the TRAIN split
                   (the conversations the GNN trained on), scored on validation. Unlike the audit, which uses 5-fold
                   cross-validation over all conversations, this probe gets exactly the GNN's training data.
  own_text_probe   (rounds 0..t) same, on [own round-0 reply ; mean of own replies of rounds 0..t]. This is exactly what
   multi-round     the GNN knows about the agent ITSELF in 'repo' mode (node feature = own round-0 reply; every edge
                   into the agent carries the agent's own replies averaged over rounds 0..t), with no neighbour at all.
                   If the GNN does not beat it, the gain over the round-t probe comes from more own text, not the graph.
Scores are not direction-flipped (higher = more attacker-like for every signal), unlike the audit's heuristics.

  PYTHONHASHSEED=0 python scripts/eval_auroc_rounds.py --records data/raw/csqa_pi_train_fm/conversations.jsonl \
         --config configs/detector_fm.yaml --out-dir results/csqa_pi_fm_repo
(PYTHONHASHSEED fixes answer_outlier's tie-breaking, see notes/README.md issue I2.)
Writes auroc_by_round.json and auroc_by_round.png into --out-dir. 95% intervals: bootstrap over conversations.
"""
import argparse, hashlib, json, os, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np, torch, yaml
from audit_shortcuts import answer_outlier, labels_of, node_texts, raw_sim_outlier
from detectors.features import build_dataset, shuffle_senders
from detectors.gat import MyGAT
from detectors.trainer import collate, split_indices
from eval.asr import load_jsonl
from eval.auc import bootstrap_auroc

METHODS = ["G-Safeguard (GNN)", "own-text probe (round t)", "reply length", "answer outlier", "raw-embedding outlier",
           "own-text probe (rounds 0..t)"]


def train_probe(X_tr, y_tr, X_te, steps, lr, weight_decay):
    """Plain logistic regression (same optimiser settings as the audit's probe)."""
    Xt, yt = torch.tensor(X_tr, dtype=torch.float32), torch.tensor(y_tr, dtype=torch.float32)
    w = torch.zeros(X_tr.shape[1], requires_grad=True); b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=lr, weight_decay=weight_decay)
    for _ in range(steps):
        opt.zero_grad()
        torch.nn.functional.binary_cross_entropy_with_logits(Xt @ w + b, yt).backward()
        opt.step()
    return (torch.tensor(X_te, dtype=torch.float32) @ w + b).detach().numpy()


def plot(table, rounds, title, subtitle, path, methods=METHODS):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # categorical slots 1-6 of the dataviz reference palette, fixed order (validated: light mode, all checks pass;
    # 3 colours are below 3:1 contrast, so every line is also direct-labelled and has its own marker shape)
    colors = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
    markers = ["o", "s", "^", "D", "v", "P"]
    ink, muted, grid = "#0b0b0b", "#52514e", "#e4e3df"
    fig, ax = plt.subplots(figsize=(8, 5.6), dpi=150)
    fig.patch.set_facecolor("#fcfcfb"); ax.set_facecolor("#fcfcfb")
    dodge = np.linspace(-0.08, 0.08, len(methods))         # small x-offsets so the error bars do not overlap
    ends = []
    for k, name in enumerate(methods):
        a = np.array([table[name][str(t)] for t in rounds])
        x = np.array(rounds) + dodge[k]
        ax.errorbar(x, a[:, 0], yerr=[a[:, 0] - a[:, 1], a[:, 2] - a[:, 0]], color=colors[k], marker=markers[k],
                    markersize=6, linewidth=2, elinewidth=1, capsize=0, label=name, zorder=3,
                    markeredgecolor="#fcfcfb", markeredgewidth=1)
        ends.append([a[-1, 0], name])
    # direct labels at the right end, pushed apart so they never overlap
    ends.sort()
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.03)
    for y, name in ends:
        ax.text(rounds[-1] + 0.15, y, name, color=ink, fontsize=9, va="center")
    for y in (0.5, 0.9):                                  # chance and the audit's shortcut line (named in the subtitle)
        ax.axhline(y, color=muted, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
    ax.set_xticks(rounds, [f"after R{t}" for t in rounds])
    ax.set_xlim(rounds[0] - 0.3, rounds[-1] + 1.25)
    ax.set_ylim(0.4, 1.02)
    ax.set_ylabel("AUROC (attacker vs honest agent)", color=ink)
    ax.grid(axis="y", color=grid, linewidth=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(muted)
    ax.tick_params(colors=muted)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, fontsize=8,
               labelcolor=ink)                                  # below the plot, clear of lines and labels
    fig.suptitle(title, x=0.07, ha="left", fontsize=12, color=ink)
    ax.set_title(subtitle, loc="left", fontsize=9, color=muted)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, facecolor=fig.get_facecolor())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", required=True)
    ap.add_argument("--config", required=True, help="the detector config the checkpoint was trained with")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--mode", default="repo")
    ap.add_argument("--B", type=int, default=1000, help="bootstrap resamples")
    ap.add_argument("--boot-seed", type=int, default=0)
    ap.add_argument("--probe-steps", type=int, default=300)
    ap.add_argument("--probe-lr", type=float, default=0.05)
    ap.add_argument("--probe-wd", type=float, default=1e-3)
    ap.add_argument("--title", default="Detection AUROC by round")
    ap.add_argument("--hash-embedder", action="store_true", help="fake embeddings, dry run only")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    records = load_jsonl(args.records)
    tr_idx, va_idx = split_indices([{"num_attackers": r.get("num_attackers"), "density": r.get("density")}
                                    for r in records], cfg.get("val_frac", 0.2), cfg["seed"])
    if set(tr_idx) & set(va_idx):
        raise RuntimeError("train and validation splits overlap")
    tr, va = [records[i] for i in tr_idx], [records[i] for i in va_idx]
    print(f"{len(tr)} train / {len(va)} validation conversations")

    if args.hash_embedder:
        from detectors.embedder import HashEmbedder; emb = HashEmbedder()
    else:
        from detectors.embedder import SentenceTransformerEmbedder; emb = SentenceTransformerEmbedder()

    ckpt = os.path.join(cfg["output_dir"], "best.pth")
    probe_g = build_dataset(va[:1], emb, args.mode, upto=0, log=lambda *_: None)[0]
    m = cfg["model"]
    model = MyGAT(probe_g.x.shape[1], m["hidden_dim"], 1, heads=m["heads"], edge_dim=probe_g.edge_attr.shape[-1],
                  num_layers=m["layers"], dropout=m["dropout"])
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    model.eval()

    shuffle = cfg.get("shuffle_edges")
    rounds = list(range(len(va[0]["communication_data"])))
    table = {name: {} for name in METHODS}
    for t in rounds:
        per = {name: [] for name in METHODS}
        # GNN on the validation conversations, seeing only rounds 0..t (rewired the same way as in training if the
        # checkpoint is the shuffled-edge control; the baselines never use the graph, so they are unaffected)
        graphs = build_dataset(va, emb, args.mode, upto=t, log=lambda *_: None)
        if shuffle is not None:
            graphs = [shuffle_senders(g, shuffle["seed"]) for g in graphs]
        for g in graphs:
            x, y, ei, ea = collate([g])
            with torch.no_grad():
                per["G-Safeguard (GNN)"].append((torch.sigmoid(model(x, ei, ea)).view(-1).numpy(), np.asarray(g.y)))
        # own-text probes: trained on the training conversations, scored on validation
        def own_multi(r):            # [own round-0 reply ; mean of own replies of rounds 0..t], one row per agent
            E = np.stack([emb.embed(node_texts(r, s)) for s in range(t + 1)])      # (t+1, N, D)
            return np.concatenate([E[0], E.mean(axis=0)], axis=1)
        y_tr = np.concatenate([labels_of(r) for r in tr])
        X_tr = np.concatenate([emb.embed(node_texts(r, t)) for r in tr])
        E_va = [emb.embed(node_texts(r, t)) for r in va]
        s_va = train_probe(X_tr, y_tr, np.concatenate(E_va), args.probe_steps, args.probe_lr, args.probe_wd)
        M_tr = np.concatenate([own_multi(r) for r in tr])
        s_va_multi = train_probe(M_tr, y_tr, np.concatenate([own_multi(r) for r in va]),
                                 args.probe_steps, args.probe_lr, args.probe_wd)
        cut = np.cumsum([0] + [len(E) for E in E_va])
        for i, r in enumerate(va):
            y, texts = labels_of(r), node_texts(r, t)
            per["own-text probe (round t)"].append((s_va[cut[i]:cut[i + 1]], y))
            per["own-text probe (rounds 0..t)"].append((s_va_multi[cut[i]:cut[i + 1]], y))
            per["reply length"].append((np.array([float(len(x)) for x in texts]), y))
            per["answer outlier"].append((answer_outlier(texts), y))
            per["raw-embedding outlier"].append((raw_sim_outlier(E_va[i]), y))
        for name in METHODS:
            table[name][str(t)] = bootstrap_auroc(per[name], B=args.B, seed=args.boot_seed)
        print(f"after R{t}: " + "  ".join(f"{n} {table[n][str(t)][0]:.3f}" for n in METHODS))

    os.makedirs(args.out_dir, exist_ok=True)
    meta = {"records": args.records, "config": args.config, "checkpoint": ckpt,
            "checkpoint_md5": hashlib.md5(open(ckpt, "rb").read()).hexdigest(),
            "n_train_conversations": len(tr), "n_val_conversations": len(va),
            "val_sample_ids": [r["sample_id"] for r in va], "mode": args.mode, "B": args.B,
            "boot_seed": args.boot_seed, "probe": {"steps": args.probe_steps, "lr": args.probe_lr, "wd": args.probe_wd},
            "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED"), "hash_embedder": args.hash_embedder,
            "shuffle_edges": shuffle}
    json.dump({"meta": meta, "auroc": table}, open(os.path.join(args.out_dir, "auroc_by_round.json"), "w"), indent=1)
    plot(table, rounds, args.title, f"{len(va)} validation conversations, 95% bootstrap intervals over conversations.\n"
         f"GNN and probe trained on the same {len(tr)} conversations. Dashed: 0.5 = chance, 0.9 = audit shortcut line.",
         os.path.join(args.out_dir, "auroc_by_round.png"))
    print(f"wrote {args.out_dir}/auroc_by_round.json and .png")


if __name__ == "__main__":
    main()
