"""Pick one classification threshold per class, then report macro F1.

At epoch 8 storage_tank and harbor had AP 0.647 / 0.888 but F1 = 0 at 0.5.
Check the maximum class scores and the effect of per-class thresholds.

The thresholds are tuned on the TRAIN split and then applied to the VALIDATION
split, so the reported number stays honest (tuning on the same split you report
would overfit the 117 images).

Put this file next to dataset.py / model.py and run:

    python tune_thresholds.py --data-root "D:/datasets/computer_vision_dataset" \
        --checkpoint results/resnet50/best.pt --split results/resnet50/split.json \
        --output results/resnet50/thresholds.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import CourseDataset, collate_fn
from model import SharedResNetMultiTask

GRID = np.round(np.arange(0.05, 0.96, 0.05), 2)


@torch.no_grad()
def collect(model, loader, device):
    """Return class scores (N, C) and binary targets (N, C)."""
    scores, truths = [], []
    for images, labels, _, _, _ in loader:
        scores.append(model(images.to(device))["classification"].sigmoid().cpu().numpy())
        truths.append(labels.numpy())
    return np.concatenate(scores), np.concatenate(truths) > 0.5


def f1(truth, predicted):
    tp = np.sum(predicted & truth)
    fp = np.sum(predicted & ~truth)
    fn = np.sum(~predicted & truth)
    denominator = 2 * tp + fp + fn
    return float(2 * tp / denominator) if denominator else float("nan")


def macro_f1(truth, scores, thresholds):
    values = [f1(truth[:, c], scores[:, c] >= thresholds[c]) for c in range(truth.shape[1])]
    present = [v for v in values if not np.isnan(v)]
    return float(np.mean(present)) if present else float("nan"), values


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--checkpoint", default="results/resnet50/best.pt")
    parser.add_argument("--split", default="results/resnet50/split.json")
    parser.add_argument("--output", default="outputs/thresholds.json")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--tune-on", choices=("train", "val"), default="train",
                        help="Split used to choose the thresholds (train is the honest choice)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    size = checkpoint["args"]["image_size"]
    split = json.loads(Path(args.split).read_text(encoding="utf-8"))
    if set(split["train_ids"]) & set(split["val_ids"]):
        raise ValueError("Training and validation IDs overlap.")

    # Class count straight from the weights, so the checkpoint is the only source of truth.
    num_classes = checkpoint["model"]["classifier.2.weight"].shape[0]
    model = SharedResNetMultiTask(num_classes, pretrained=False).to(device)
    model.load_state_dict(checkpoint["model"])
    if device.type == "cpu":
        model.to(memory_format=torch.channels_last)
    model.eval()

    def loader_for(ids):
        data = CourseDataset(args.data_root, ids, image_size=size)
        return DataLoader(data, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    tune_ids = split["train_ids"] if args.tune_on == "train" else split["val_ids"]
    report_ids = split["val_ids"] if args.tune_on == "train" else split["train_ids"]
    tune_scores, tune_truth = collect(model, loader_for(tune_ids), device)
    report_scores, report_truth = collect(model, loader_for(report_ids), device)

    # One threshold per class: the one maximising F1 on the tuning split.
    thresholds = []
    for c in range(num_classes):
        scores = [f1(tune_truth[:, c], tune_scores[:, c] >= t) for t in GRID]
        scores = [(-1.0 if np.isnan(v) else v) for v in scores]
        thresholds.append(float(GRID[int(np.argmax(scores))]) if tune_truth[:, c].any() else 0.5)

    baseline_macro, baseline_per_class = macro_f1(report_truth, report_scores, [0.5] * num_classes)
    tuned_macro, tuned_per_class = macro_f1(report_truth, report_scores, thresholds)
    positive_count = [int(report_truth[:, c].sum()) for c in range(num_classes)]

    print(f"tuned on {args.tune_on} ({len(tune_ids)} images), reported on the other split ({len(report_ids)} images)")
    print(f"macro F1 @ threshold 0.5      : {baseline_macro:.4f}")
    print(f"macro F1 @ per-class threshold: {tuned_macro:.4f}")
    print(f"{'class':>5} {'threshold':>9} {'positives':>9} {'F1@0.5':>7} {'F1@tuned':>8}")
    for c in range(num_classes):
        print(f"{c + 1:>5} {thresholds[c]:>9.2f} {positive_count[c]:>9} "
              f"{baseline_per_class[c]:>7.3f} {tuned_per_class[c]:>8.3f}")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({
        "checkpoint_epoch": checkpoint["epoch"],
        "tuned_on": args.tune_on,
        "reported_on": "val" if args.tune_on == "train" else "train",
        "tune_count": len(tune_ids),
        "report_count": len(report_ids),
        "category_ids": list(range(1, num_classes + 1)),
        "max_score_per_class": report_scores.max(axis=0).tolist(),
        "predicted_positives_at_0.5": (report_scores >= 0.5).sum(axis=0).tolist(),
        "grid": GRID.tolist(),
        "macro_F1_at_0.5": baseline_macro,
        "macro_F1_per_class_threshold": tuned_macro,
        "thresholds": thresholds,
        "F1_per_class_at_0.5": [v if np.isfinite(v) else None for v in baseline_per_class],
        "F1_per_class_tuned": [v if np.isfinite(v) else None for v in tuned_per_class],
        "positives_in_reported_split": positive_count,
    }, indent=2), encoding="utf-8")
    print("saved", output)


if __name__ == "__main__":
    main()
