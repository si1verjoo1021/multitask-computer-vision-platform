"""Train and validate the three heads with one shared ResNet-50."""
import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import CourseDataset, collate_fn
from evaluate import evaluate
from model import SharedResNetMultiTask, balancer, multitask_loss, reset_balancer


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


def run_epoch(model, loader, device, weights, optimizer=None, metrics=None):
    training = optimizer is not None
    model.train(training)
    totals = {name: 0.0 for name in ("total", "classification", "detection", "segmentation")}
    image_count = 0

    def record_loss(outputs, labels, boxes, masks):
        nonlocal image_count
        grid_size = outputs["det_logits"].shape[-1]
        targets = make_dense_targets(boxes, model.num_classes, grid_size, masks.shape[-1], device)
        loss, parts = multitask_loss(outputs, labels, targets, masks, *weights)
        count = len(labels)
        image_count += count
        totals["total"] += loss.item() * count
        for name, value in parts.items():
            totals[name] += value.item() * count
        return loss

    if training:
        for step, (images, labels, boxes, masks, _) in enumerate(loader, 1):
            optimizer.zero_grad()
            outputs = model(images.to(device))
            loss = record_loss(outputs, labels.to(device), boxes, masks.to(device))
            loss.backward()
            optimizer.step()
            if step % 30 == 0 or step == len(loader):
                print(f"  batch {step}/{len(loader)} loss={totals['total']/image_count:.4f}", flush=True)
    else:
        result = evaluate(model, loader, device, model.num_classes, loader.dataset.image_size, record_loss)
        if metrics is not None:
            metrics.update(result)

    return {name: value / image_count for name, value in totals.items()}


def save_curves(history, output_path):
    figure, axes = plt.subplots(1, 4, figsize=(16, 4))
    for axis, name in zip(axes, ("total", "classification", "detection", "segmentation")):
        for split in ("train", "val"):
            axis.plot(range(1, len(history[split]) + 1), [epoch[name] for epoch in history[split]],
                      marker="o", label=split)
        axis.set_title(name)
        axis.set_xlabel("Epoch")
        axis.grid(alpha=0.2)
    axes[0].legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def save_metric_curves(rows, output_path):
    figure, axes = plt.subplots(1, 3, figsize=(13, 4))
    names = ("classification_mAP", "detection_mAP50", "foreground_mIoU")
    for axis, name, color in zip(axes, names, ("#2463a2", "#ba501c", "#00796b")):
        epochs = [row["epoch"] for row in rows]
        axis.plot(epochs, [row[name] for row in rows], marker="o", color=color)
        axis.set(title=name.replace("_", " "), xlabel="Epoch", xticks=epochs, ylim=(0, 1))
        axis.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--head-lr", type=float, help="Learning rate for the three prediction heads")
    parser.add_argument("--decay-epochs", type=int, nargs="+", default=[],
                        help="Halve both learning rates at the start of these epochs")
    parser.add_argument("--run-dir", type=Path, default=Path("."))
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
    if args.decay_epochs != sorted(set(args.decay_epochs)) or any(e < 1 for e in args.decay_epochs):
        parser.error("Decay epochs must be positive and in strictly increasing order.")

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
    reset_balancer()
    model = SharedResNetMultiTask(all_data.num_classes, args.pretrained == "true" and not args.resume).to(device)
    if device.type == "cpu":
        model.to(memory_format=torch.channels_last)
    if args.head_lr is None:
        params = model.parameters()
    else:
        heads = list(model.classifier.parameters()) + list(model.detector.parameters()) + list(model.segmenter.parameters())
        head_ids = {id(p) for p in heads}
        shared = [p for p in model.parameters() if id(p) not in head_ids]
        params = [{"params": shared}, {"params": heads, "lr": args.head_lr}]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    weights = (args.alpha, args.beta, args.gamma)
    checkpoint_dir = args.run_dir / "checkpoints"
    output_dir = args.run_dir / "outputs"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    def class_counts(subset_ids):
        counts = Counter(c for image_id in subset_ids for c in all_data.labels.get(image_id, []))
        return {str(c): counts[c] for c in range(1, all_data.num_classes + 1)}

    split = {"seed": args.seed, "train_ids": train_ids, "val_ids": val_ids,
             "train_count": len(train_ids), "val_count": len(val_ids),
             "train_class_counts": class_counts(train_ids), "val_class_counts": class_counts(val_ids)}
    history = {"train": [], "val": []}
    rows = []
    best_score = -1.0
    start_epoch = 1
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        if "optimizer" not in checkpoint:
            raise ValueError("Use the full last.pt from training to resume, not inference weights.")
        past = [e for e in args.decay_epochs if e <= checkpoint["epoch"]]
        if past != [e for e in checkpoint["args"].get("decay_epochs", []) if e <= checkpoint["epoch"]]:
            raise ValueError("The learning rate schedule must match previously trained epochs.")
        for setting in ("image_size", "seed", "val_ratio", "head_lr", "lr", "alpha", "beta", "gamma"):
            if checkpoint["args"].get(setting) != getattr(args, setting):
                raise ValueError(f"Resume setting differs: {setting}")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        history = checkpoint["history"]
        start_epoch = checkpoint["epoch"] + 1
        rows = checkpoint.get("metrics_history", [])
        best_score = max((row["score"] for row in rows), default=-1.0)
        balancer.update(checkpoint.get("balancer", {}))
        if "torch_rng" in checkpoint:
            torch.set_rng_state(checkpoint["torch_rng"].cpu())
            random.setstate(checkpoint["python_rng"])
        del checkpoint

    (output_dir / "split.json").write_text(json.dumps(split, indent=2), encoding="utf-8")
    settings = {**vars(args), "run_dir": str(args.run_dir)}
    settings.update(optimizer="AdamW", weight_decay=1e-4, device=str(device), torch=str(torch.__version__),
                    ema_momentum=balancer["momentum"], scheduler="step" if args.decay_epochs else "constant",
                    decay_factor=0.5, dice_weight=0.5)
    (output_dir / "hyperparameters.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")

    for epoch in range(start_epoch, args.epochs + 1):
        start = time.monotonic()
        if epoch in args.decay_epochs:
            for group in optimizer.param_groups:
                group["lr"] *= settings["decay_factor"]
        rates = [group["lr"] for group in optimizer.param_groups]
        print(f"Epoch {epoch}/{args.epochs} lr={rates}", flush=True)
        train_losses = run_epoch(model, train_loader, device, weights, optimizer)
        metrics = {}
        val_losses = run_epoch(model, val_loader, device, weights, metrics=metrics)
        history["train"].append(train_losses)
        history["val"].append(val_losses)
        values = {"classification_mAP": metrics["classification"]["mAP"],
                  "detection_mAP50": metrics["detection"]["mAP_50"],
                  "foreground_mIoU": metrics["segmentation"]["foreground_mIoU"]}
        if any(value is None or not np.isfinite(value) for value in values.values()):
            raise ValueError("Validation needs a finite metric for all three tasks.")
        score = sum(values.values()) / 3
        rows.append({"epoch": epoch, **values, "score": score, "lr": rates[0], "head_lr": rates[-1]})
        metrics.update(checkpoint_epoch=epoch, validation_images=len(val_data))
        print(f"Epoch {epoch} ({time.monotonic()-start:.1f}s) {rows[-1]}", flush=True)

        state = {"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "args": settings, "history": history, "metrics_history": rows, "balancer": balancer,
                 "torch_rng": torch.get_rng_state(), "python_rng": random.getstate()}
        if score > best_score:
            best_score = score
            torch.save(state, checkpoint_dir / "best.tmp")
            (checkpoint_dir / "best.tmp").replace(checkpoint_dir / "best.pt")
            (output_dir / "validation_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        torch.save(state, checkpoint_dir / "last.tmp")
        (checkpoint_dir / "last.tmp").replace(checkpoint_dir / "last.pt")
        (output_dir / "metrics_history.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
        (output_dir / "loss_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        save_curves(history, output_dir / "loss_curves.png")
        save_metric_curves(rows, output_dir / "metrics_curves.png")


if __name__ == "__main__":
    main()
