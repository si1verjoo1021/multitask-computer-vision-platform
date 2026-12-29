"""Evaluate the shared model on the held-out validation images."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader

from dataset import CourseDataset, collate_fn
from inference import postprocess
from model import SharedResNetMultiTask


def average_precision(labels, scores):
    """Average precision from scores sorted from highest to lowest."""
    labels = np.asarray(labels, dtype=bool)
    if not labels.any():
        return None
    order = np.argsort(-np.asarray(scores), kind="stable")
    ranked = labels[order]
    precision = np.cumsum(ranked) / np.arange(1, len(ranked) + 1)
    return float(precision[ranked].mean())


def box_iou(box, other):
    x1, y1 = max(box[0], other[0]), max(box[1], other[1])
    x2 = min(box[0] + box[2], other[0] + other[2])
    y2 = min(box[1] + box[3], other[1] + other[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    union = box[2] * box[3] + other[2] * other[3] - intersection
    return intersection / union if union > 0 else 0.0


def detection_ap(ground_truth, predictions):
    """Match each prediction to at most one ground-truth box at IoU >= 0.5."""
    total = sum(len(boxes) for boxes in ground_truth.values())
    if total == 0:
        return None
    matched = {image_id: set() for image_id in ground_truth}
    correct = []
    for score, image_id, box in sorted(predictions, key=lambda row: -row[0]):
        candidates = [(box_iou(box, gt), j) for j, gt in enumerate(ground_truth.get(image_id, []))
                      if j not in matched.get(image_id, set())]
        overlap, index = max(candidates, default=(0, -1))
        hit = overlap >= 0.5
        correct.append(hit)
        if hit:
            matched[image_id].add(index)
    if not correct:
        return 0.0
    correct = np.asarray(correct, dtype=bool)
    precision = np.cumsum(correct) / np.arange(1, len(correct) + 1)
    return float(precision[correct].sum() / total)


def mean_present(values):
    present = [v for v in values if v is not None]
    return float(np.mean(present)) if present else None


def original_mask(dataset, image_id, width, height):
    """Draw the course polygons at the original image resolution."""
    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)
    for category, polygons in dataset.polygons.get(image_id, []):
        for polygon in polygons:
            points = list(zip(polygon[0::2], polygon[1::2]))
            if len(points) >= 3:
                draw.polygon(points, fill=int(category))
    return torch.from_numpy(np.asarray(mask, dtype=np.uint8).copy()).long()


@torch.no_grad()
def evaluate(model, loader, device, num_classes, image_size, record_loss=None):
    model.eval()
    labels_all, scores_all = [], []
    gt_boxes = [dict() for _ in range(num_classes)]
    pred_boxes = [[] for _ in range(num_classes)]
    confusion = torch.zeros(num_classes + 1, num_classes + 1, dtype=torch.int64)
    dataset = loader.dataset
    for images, labels, targets, masks, ids in loader:
        outputs = model(images.to(device))
        if record_loss is not None:
            record_loss(outputs, labels.to(device), targets, masks.to(device))
        sizes = [(dataset.images[i]["width"], dataset.images[i]["height"]) for i in ids]
        results = postprocess(outputs, sizes, score_threshold=0.05)
        labels_all.extend(labels.numpy())
        scores_all.extend(outputs["classification"].sigmoid().cpu().numpy())
        for i, image_id in enumerate(ids):
            width, height = sizes[i]
            for box, category in zip(targets[i]["boxes"].tolist(), targets[i]["labels"].tolist()):
                x, y, w, h = box
                original_box = [x * width / image_size, y * height / image_size,
                                w * width / image_size, h * height / image_size]
                gt_boxes[category].setdefault(image_id, []).append(original_box)
            for box, category, score in zip(results[i]["boxes"].tolist(), results[i]["labels"].tolist(), results[i]["scores"].tolist()):
                pred_boxes[category - 1].append((score, image_id, box))
            truth_mask = original_mask(dataset, image_id, width, height)
            encoded = truth_mask.reshape(-1) * (num_classes + 1) + results[i]["mask"].reshape(-1)
            confusion += torch.bincount(encoded, minlength=(num_classes + 1) ** 2).reshape(num_classes + 1, -1)

    truth, scores = np.asarray(labels_all, dtype=bool), np.asarray(scores_all)
    binary = scores >= 0.5
    cls_ap, cls_f1 = [], []
    for c in range(num_classes):
        cls_ap.append(average_precision(truth[:, c], scores[:, c]))
        tp = np.sum(binary[:, c] & truth[:, c])
        fp = np.sum(binary[:, c] & ~truth[:, c])
        fn = np.sum(~binary[:, c] & truth[:, c])
        cls_f1.append(float(2 * tp / (2 * tp + fp + fn)) if 2 * tp + fp + fn else None)
    det_ap = [detection_ap(gt_boxes[c], pred_boxes[c]) for c in range(num_classes)]
    ious, dices = [], []
    for c in range(1, num_classes + 1):
        tp = int(confusion[c, c])
        fp = int(confusion[:, c].sum()) - tp
        fn = int(confusion[c, :].sum()) - tp
        ious.append(tp / (tp + fp + fn) if tp + fp + fn else None)
        dices.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None)
    return {"classification": {"mAP": mean_present(cls_ap), "accuracy": float((binary == truth).mean()),
                                "macro_F1": mean_present(cls_f1), "AP_per_class": cls_ap, "F1_per_class": cls_f1},
            "detection": {"mAP_50": mean_present(det_ap), "AP50_per_class": det_ap,
                          "gt_count": [sum(map(len, boxes.values())) for boxes in gt_boxes]},
            "segmentation": {"foreground_mIoU": mean_present(ious), "foreground_Dice": mean_present(dices),
                             "IoU_per_class": ious, "Dice_per_class": dices, "confusion_matrix": confusion.tolist()},
            "thresholds": {"classification": 0.5, "detection_score": 0.05, "detection_IoU": 0.5, "NMS_IoU": 0.5}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    parser.add_argument("--split", default="outputs/split.json")
    parser.add_argument("--output", default="outputs/validation_metrics.json")
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    size = checkpoint["args"]["image_size"]
    ids = json.loads(Path(args.split).read_text(encoding="utf-8"))["val_ids"]
    data = CourseDataset(args.data_root, ids, image_size=size)
    loader = DataLoader(data, batch_size=args.batch_size, collate_fn=collate_fn)
    model = SharedResNetMultiTask(data.num_classes, pretrained=False).to(device)
    model.load_state_dict(checkpoint["model"])
    metrics = evaluate(model, loader, device, data.num_classes, size)
    metrics["validation_images"] = len(data)
    metrics["checkpoint_epoch"] = checkpoint["epoch"]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps({k: {m: v for m, v in group.items() if not isinstance(v, list)}
                      for k, group in metrics.items() if isinstance(group, dict)}, indent=2))


if __name__ == "__main__":
    main()
