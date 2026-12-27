"""Train and validate the three heads with one shared ResNet-50."""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import CourseDataset, collate_fn
from model import SharedResNetMultiTask, multitask_loss


def make_dense_targets(targets, classes, grid_size, image_size, device):
    """Assign each object to the grid cell containing its center."""
    batch = len(targets)
    class_targets = torch.zeros(batch, classes, grid_size, grid_size, device=device)
    box_targets = torch.zeros(batch, grid_size, grid_size, 4, device=device)
    positive = torch.zeros(batch, grid_size, grid_size, dtype=torch.bool, device=device)

    for batch_index, target in enumerate(targets):
        for box, label in zip(target["boxes"], target["labels"]):
            x, y, width, height = box.tolist()
            center_x = (x + width / 2) / image_size * grid_size
            center_y = (y + height / 2) / image_size * grid_size
            grid_x = min(grid_size - 1, max(0, int(center_x)))
            grid_y = min(grid_size - 1, max(0, int(center_y)))
            new_box = torch.tensor(
                [center_x - grid_x, center_y - grid_y, width / image_size, height / image_size],
                device=device,
            )

            # Keep the smaller object if two centers fall in the same cell.
            if positive[batch_index, grid_y, grid_x]:
                old_box = box_targets[batch_index, grid_y, grid_x]
                if new_box[2] * new_box[3] >= old_box[2] * old_box[3]:
                    continue
            positive[batch_index, grid_y, grid_x] = True
            box_targets[batch_index, grid_y, grid_x] = new_box
            class_targets[batch_index, :, grid_y, grid_x] = 0
            class_targets[batch_index, int(label), grid_y, grid_x] = 1

    return {"classes": class_targets, "boxes": box_targets, "positive": positive}


def run_epoch(model, loader, device, weights, optimizer=None):
    training = optimizer is not None
    model.train(training)
    totals = {name: 0.0 for name in ("total", "classification", "detection", "segmentation")}
    image_count = 0

    for images, labels, boxes, masks, _ in loader:
        images = images.to(device)
        labels = labels.to(device)
        masks = masks.to(device)
        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):
            outputs = model(images)
            grid_size = outputs["det_logits"].shape[-1]
            targets = make_dense_targets(boxes, model.num_classes, grid_size, images.shape[-1], device)
            loss, parts = multitask_loss(outputs, labels, targets, masks, *weights)
            if training:
                loss.backward()
                optimizer.step()

        count = len(images)
        image_count += count
        totals["total"] += loss.item() * count
        for name, value in parts.items():
            totals[name] += value.item() * count

    return {name: value / image_count for name, value in totals.items()}


def save_curves(history, output_path):
    figure, axes = plt.subplots(1, 4, figsize=(16, 4))
    for axis, name in zip(axes, ("total", "classification", "detection", "segmentation")):
        for split in ("train", "val"):
            axis.plot([epoch[name] for epoch in history[split]], label=split)
        axis.set_title(name)
        axis.set_xlabel("Epoch")
        axis.grid(alpha=0.2)
    axes[0].legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pretrained", choices=("true", "false"), default="true")
    parser.add_argument("--resume", default=None, help="Resume from a checkpoint in the same run directory")
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    if not 0 < args.val_ratio < 1 or args.epochs < 1 or args.batch_size < 1:
        parser.error("Use a validation ratio between 0 and 1 and positive epochs and batch size.")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    all_data = CourseDataset(args.data_root, image_size=args.image_size)
    ids = all_data.ids.copy()
    random.Random(args.seed).shuffle(ids)
    val_count = max(1, round(len(ids) * args.val_ratio))
    val_ids, train_ids = ids[:val_count], ids[val_count:]
    train_data = CourseDataset(args.data_root, train_ids, args.image_size, augment=True)
    val_data = CourseDataset(args.data_root, val_ids, args.image_size, augment=False)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, collate_fn=collate_fn)
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, collate_fn=collate_fn)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device, flush=True)
    model = SharedResNetMultiTask(all_data.num_classes, args.pretrained == "true").to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    weights = (args.alpha, args.beta, args.gamma)
    checkpoint_dir = Path("checkpoints")
    output_dir = Path("outputs")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    def class_counts(subset_ids):
        counts = Counter(c for image_id in subset_ids for c in all_data.labels.get(image_id, []))
        return {str(c): counts[c] for c in range(1, all_data.num_classes + 1)}

    split = {"seed": args.seed, "train_ids": train_ids, "val_ids": val_ids,
             "train_count": len(train_ids), "val_count": len(val_ids),
             "train_class_counts": class_counts(train_ids), "val_class_counts": class_counts(val_ids)}
    (output_dir / "split.json").write_text(json.dumps(split, indent=2), encoding="utf-8")

    history = {"train": [], "val": []}
    best_loss = float("inf")
    start_epoch = 1
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        for setting in ("image_size", "seed", "val_ratio"):
            if checkpoint["args"].get(setting) != getattr(args, setting):
                raise ValueError(f"Resume setting differs: {setting}")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        history = checkpoint["history"]
        start_epoch = checkpoint["epoch"] + 1
        best_loss = min(item["total"] for item in history["val"])

    for epoch in range(start_epoch, args.epochs + 1):
        train_losses = run_epoch(model, train_loader, device, weights, optimizer)
        val_losses = run_epoch(model, val_loader, device, weights)
        history["train"].append(train_losses)
        history["val"].append(val_losses)
        print(f"Epoch {epoch}/{args.epochs} train={train_losses['total']:.4f} "
              f"val={val_losses['total']:.4f}", flush=True)

        state = {"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "args": vars(args), "history": history}
        torch.save(state, checkpoint_dir / "last.pt")
        if val_losses["total"] < best_loss:
            best_loss = val_losses["total"]
            torch.save(state, checkpoint_dir / "best.pt")
        (output_dir / "loss_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        save_curves(history, output_dir / "loss_curves.png")


if __name__ == "__main__":
    main()
