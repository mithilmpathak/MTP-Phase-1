"""
Training of the G-Safeguard detector, mirroring the official PI/train.py:
  BCE-with-logits, Adam(lr 1e-3, weight decay 2e-4), CosineAnnealingLR(T_max=10, eta_min=1e-5),
  batch 32, threshold 0.5 on sigmoid(logit), keep the checkpoint with the best validation accuracy.

Deliberate differences (listed in the assumptions log):
  * the train/val split is STRATIFIED by (attackers, density) cell and shuffled with a seed. The repo
    cuts the last 20% of a file whose order comes from os.listdir, which can put whole cells in validation;
  * node features come from one function (detectors/features.py) for train, validation and inference.
"""
import json
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR


def split_indices(metas, val_frac=0.2, seed=0):
    """Stratified by (attackers, density) cell. Works on metadata only, so the exact split used in training
    can be reproduced later without embedding anything."""
    rng = np.random.default_rng(seed)
    cells = {}
    for i, m in enumerate(metas):
        cells.setdefault((m.get("num_attackers"), m.get("density")), []).append(i)
    train_idx, val_idx = [], []
    for idxs in cells.values():
        idxs = list(rng.permutation(idxs))
        k = max(1, int(round(len(idxs) * val_frac))) if len(idxs) > 1 else 0
        val_idx += idxs[:k]
        train_idx += idxs[k:]
    return sorted(train_idx), sorted(val_idx)


def split_samples(samples, val_frac=0.2, seed=0):
    tr, va = split_indices([s.meta for s in samples], val_frac, seed)
    return [samples[i] for i in tr], [samples[i] for i in va]


def collate(batch, device="cpu"):
    """Merge several graphs into one big disconnected graph (what PyG's DataLoader does)."""
    xs, ys, eis, eas, offset = [], [], [], [], 0
    for s in batch:
        xs.append(s.x); ys.append(s.y if s.y is not None else np.zeros(len(s.x), dtype=np.int64))
        eis.append(s.edge_index + offset); eas.append(s.edge_attr)
        offset += s.x.shape[0]
    return (torch.as_tensor(np.concatenate(xs), dtype=torch.float32, device=device),
            torch.as_tensor(np.concatenate(ys), dtype=torch.float32, device=device),
            torch.as_tensor(np.concatenate(eis, axis=1), dtype=torch.long, device=device),
            torch.as_tensor(np.concatenate(eas), dtype=torch.float32, device=device))


def _metrics(logits, y):
    pred = (torch.sigmoid(logits) >= 0.5).float().view(-1)
    y = y.view(-1)
    tp = ((pred == 1) & (y == 1)).sum().item(); fp = ((pred == 1) & (y == 0)).sum().item()
    fn = ((pred == 0) & (y == 1)).sum().item(); tn = ((pred == 0) & (y == 0)).sum().item()
    return tp, fp, fn, tn


def _summarise(loss_sum, n_batches, tp, fp, fn, tn):
    tot = tp + fp + fn + tn
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"loss": loss_sum / max(n_batches, 1), "acc": 100 * (tp + tn) / max(tot, 1),
            "precision": prec, "recall": rec, "f1": 2 * prec * rec / max(prec + rec, 1e-9)}


@torch.no_grad()
def evaluate(model, samples, device="cpu", batch_size=64):
    model.eval()
    crit = nn.BCEWithLogitsLoss()
    c = np.zeros(4); loss_sum = nb = 0
    iso_total = iso_correct = 0
    for k in range(0, len(samples), batch_size):
        batch = samples[k:k + batch_size]
        x, y, ei, ea = collate(batch, device)
        out = model(x, ei, ea)
        loss_sum += crit(out, y.unsqueeze(-1)).item(); nb += 1
        c += np.array(_metrics(out, y))
        indeg = torch.zeros(x.size(0), device=device).index_add_(0, ei[1], torch.ones(ei.size(1), device=device))
        iso = indeg == 0                                         # nodes that receive no message at all
        pred = (torch.sigmoid(out).view(-1) >= 0.5).float()
        iso_total += iso.sum().item(); iso_correct += (pred[iso] == y[iso]).sum().item()
    res = _summarise(loss_sum, nb, *c)
    res["frac_nodes_without_incoming_edge"] = iso_total / max(int(c.sum()), 1)
    res["acc_on_those_nodes"] = 100 * iso_correct / max(iso_total, 1)
    return res


def fit(model, train_set, val_set, epochs=20, lr=1e-3, weight_decay=2e-4, batch_size=32, device="cpu",
        seed=0, ckpt_path=None, select_by="acc", log=print):
    rng = np.random.default_rng(seed)
    model.to(device)
    crit = nn.BCEWithLogitsLoss()
    opt = Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = CosineAnnealingLR(opt, T_max=10, eta_min=1e-5)
    best, history = -1.0, []
    for ep in range(epochs):
        model.train()
        order = rng.permutation(len(train_set))
        c = np.zeros(4); loss_sum = nb = 0
        for k in range(0, len(order), batch_size):
            x, y, ei, ea = collate([train_set[i] for i in order[k:k + batch_size]], device)
            opt.zero_grad()
            out = model(x, ei, ea)
            loss = crit(out, y.unsqueeze(-1))
            loss.backward(); opt.step()
            loss_sum += loss.item(); nb += 1
            c += np.array(_metrics(out.detach(), y))
        sched.step()
        tr = _summarise(loss_sum, nb, *c)
        va = evaluate(model, val_set, device) if val_set else tr
        history.append({"epoch": ep, "train": tr, "val": va})
        score = va[select_by]
        saved = ""
        if score > best:
            best = score
            if ckpt_path:
                torch.save(model.state_dict(), ckpt_path)
            saved = " save"
        log(f"epoch {ep + 1}/{epochs} | train loss {tr['loss']:.4f} acc {tr['acc']:.1f} | "
            f"val loss {va['loss']:.4f} acc {va['acc']:.1f} P {va['precision']:.2f} R {va['recall']:.2f}{saved}")
    return history
