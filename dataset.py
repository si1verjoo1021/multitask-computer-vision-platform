"""COCO-style course annotations to synchronized image/class/box/mask samples."""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF


class CourseDataset(Dataset):
    def __init__(self, root, image_ids=None, image_size=512, augment=False):
        self.root, self.image_size, self.augment = Path(root), image_size, augment
        base = self.root / "train"
        cls = json.loads((base / "annotations_classification.json").read_text(encoding="utf-8"))
        det = json.loads((base / "annotations_detection.json").read_text(encoding="utf-8"))
        seg = json.loads((base / "annotations_segmentation.json").read_text(encoding="utf-8"))
        self.images = {x["id"]: x for x in cls["images"]}
        self.ids = sorted(self.images) if image_ids is None else list(image_ids)
        self.labels = {x["image_id"]: x["category_ids"] for x in cls["image_labels"]}
        self.boxes, self.polygons = {}, {}
        for ann in det["annotations"]:
            self.boxes.setdefault(ann["image_id"], []).append((ann["category_id"], ann["bbox"]))
        for ann in seg["annotations"]:
            self.polygons.setdefault(ann["image_id"], []).append((ann["category_id"], ann["segmentation"]))
        self.num_classes = len(cls["categories"])

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        image_id = self.ids[index]
        info = self.images[image_id]
        image = Image.open(self.root / "train" / info["file_name"]).convert("RGB")
        w0, h0 = image.size
        S = self.image_size
        sx, sy = S / w0, S / h0
        image = image.resize((S, S), Image.Resampling.BILINEAR)
        mask = Image.new("L", (S, S), 0)
        draw = ImageDraw.Draw(mask)
        # Later polygons overwrite earlier ones where annotations overlap.
        for category, polygons in self.polygons.get(image_id, []):
            for poly in polygons:
                pts = [(float(poly[i]) * sx, float(poly[i + 1]) * sy) for i in range(0, len(poly) - 1, 2)]
                if len(pts) >= 3:
                    draw.polygon(pts, fill=int(category))
        boxes = torch.tensor([[float(b[0]) * sx, float(b[1]) * sy, float(b[2]) * sx, float(b[3]) * sy]
                              for _, b in self.boxes.get(image_id, [])], dtype=torch.float32).reshape(-1, 4)
        box_labels = torch.tensor([int(c) - 1 for c, _ in self.boxes.get(image_id, [])], dtype=torch.long)
        mask_t = torch.from_numpy(np.asarray(mask, dtype=np.uint8).copy()).long()
        labels = torch.zeros(self.num_classes, dtype=torch.float32)
        for category in self.labels.get(image_id, []):
            labels[int(category) - 1] = 1
        if self.augment and random.random() < 0.5:
            image, mask_t = TF.hflip(image), mask_t.flip(-1)
            if boxes.numel():
                boxes[:, 0] = S - boxes[:, 0] - boxes[:, 2]
        if self.augment and random.random() < 0.5:
            image, mask_t = TF.vflip(image), mask_t.flip(-2)
            if boxes.numel():
                boxes[:, 1] = S - boxes[:, 1] - boxes[:, 3]
        x = TF.to_tensor(image)
        x = TF.normalize(x, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        return x, labels, {"boxes": boxes, "labels": box_labels}, mask_t, image_id


def collate_fn(batch):
    images, labels, det, masks, ids = zip(*batch)
    return torch.stack(images), torch.stack(labels), list(det), torch.stack(masks), list(ids)
