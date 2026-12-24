"""Train/validation loop for the shared-ResNet multi-task baseline."""
from __future__ import annotations

import argparse, json, random
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

from dataset import CourseDataset, collate_fn
from model import SharedResNetMultiTask, multitask_loss


def make_dense_targets(det, batch_size, classes, side, image_size, device):
    cls = torch.zeros(batch_size, classes, side, side, device=device)
    boxes = torch.zeros(batch_size, side, side, 4, device=device)
    positive = torch.zeros(batch_size, side, side, dtype=torch.bool, device=device)
    for bi, target in enumerate(det):
        for box, category in zip(target["boxes"], target["labels"]):
            x, y, w, h = box.tolist()
            gx, gy = min(side - 1, max(0, int((x + w / 2) / image_size * side))), min(side - 1, max(0, int((y + h / 2) / image_size * side)))
            cx, cy = (x + w / 2) / image_size * side, (y + h / 2) / image_size * side
            candidate = torch.tensor([min(1., max(0., cx - gx)), min(1., max(0., cy - gy)), w / image_size, h / image_size], device=device)
            if positive[bi, gy, gx]:
                old_area = boxes[bi, gy, gx, 2] * boxes[bi, gy, gx, 3]
                if candidate[2] * candidate[3] >= old_area: continue
            positive[bi, gy, gx] = True
            boxes[bi, gy, gx] = candidate
            cls[bi, :, gy, gx] = 0
            cls[bi, int(category), gy, gx] = 1
    return {"classes": cls, "boxes": boxes, "positive": positive}


def run_epoch(model, loader, optimizer, device, weights):
    training = optimizer is not None
    model.train(training)
    sums = {k: 0.0 for k in ("total", "classification", "detection", "segmentation")}
    for images, labels, det, masks, _ in loader:
        images, labels, masks = images.to(device), labels.to(device), masks.to(device)
        if training: optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            out = model(images)
            targets = make_dense_targets(det, len(images), model.num_classes, out["det_logits"].shape[-1], images.shape[-1], device)
            loss, parts = multitask_loss(out, labels, targets, masks, *weights)
            if training: loss.backward(); optimizer.step()
        sums["total"] += float(loss.detach())
        for k, v in parts.items(): sums[k] += float(v)
    return {k: v / max(1, len(loader)) for k, v in sums.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True, help="Path to extracted computer_vision_dataset directory")
    p.add_argument("--epochs", type=int, default=30); p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--image-size", type=int, default=512); p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--val-ratio", type=float, default=.2); p.add_argument("--seed", type=int, default=42)
    p.add_argument("--pretrained", choices=("true", "false"), default="true")
    p.add_argument("--alpha", type=float, default=1.0); p.add_argument("--beta", type=float, default=1.0); p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--workers", type=int, default=0)
    args = p.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)
    all_data = CourseDataset(args.data_root, image_size=args.image_size)
    ids = all_data.ids.copy(); random.Random(args.seed).shuffle(ids)
    nv = max(1, round(len(ids) * args.val_ratio)); val_ids, train_ids = ids[:nv], ids[nv:]
    train_data = CourseDataset(args.data_root, train_ids, args.image_size, augment=True)
    val_data = CourseDataset(args.data_root, val_ids, args.image_size, augment=False)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, collate_fn=collate_fn)
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, collate_fn=collate_fn)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SharedResNetMultiTask(all_data.num_classes, args.pretrained == "true").to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    weights = (args.alpha, args.beta, args.gamma)
    ckpt = Path("checkpoints"); outdir = Path("outputs"); ckpt.mkdir(exist_ok=True); outdir.mkdir(exist_ok=True)
    history, best = {"train": [], "val": []}, float("inf")
    def class_counts(subset_ids):
        counts = Counter(c for image_id in subset_ids for c in all_data.labels.get(image_id, []))
        return {str(c): counts[c] for c in range(1, all_data.num_classes + 1)}
    split = {"seed": args.seed, "train_ids": train_ids, "val_ids": val_ids,
             "train_count": len(train_ids), "val_count": len(val_ids),
             "train_class_counts": class_counts(train_ids), "val_class_counts": class_counts(val_ids)}
    (outdir / "split.json").write_text(json.dumps(split, indent=2), encoding="utf-8")
    for epoch in range(1, args.epochs + 1):
        tr = run_epoch(model, train_loader, optimizer, device, weights)
        va = run_epoch(model, val_loader, None, device, weights)
        history["train"].append(tr); history["val"].append(va)
        print(f"epoch {epoch}/{args.epochs} train={tr['total']:.4f} val={va['total']:.4f} "
              f"(cls {va['classification']:.3f}, det {va['detection']:.3f}, seg {va['segmentation']:.3f})")
        state = {"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(), "args": vars(args), "history": history}
        torch.save(state, ckpt / "last.pt")
        if va["total"] < best: best = va["total"]; torch.save(state, ckpt / "best.pt")
        with (outdir / "loss_history.json").open("w", encoding="utf-8") as f: json.dump(history, f, indent=2)
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for ax, key in zip(axes, ("total", "classification", "detection", "segmentation")):
        for split in ("train", "val"): ax.plot([x[key] for x in history[split]], label=split)
        ax.set_title(key); ax.set_xlabel("epoch"); ax.grid(alpha=.2)
    axes[0].legend(); fig.tight_layout(); fig.savefig(outdir / "loss_curves.png", dpi=160); plt.close(fig)

if __name__ == "__main__": main()
