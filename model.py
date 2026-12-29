"""One shared ResNet-50 with classification, detection and segmentation heads.
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import ResNet50_Weights, resnet50


def conv_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class DetectionHead(nn.Module):
    """Learn category scores and box coordinates with separate filters."""
    def __init__(self, num_classes):
        super().__init__()
        self.context = conv_block(128, 128)
        self.scores = nn.Sequential(conv_block(128, 64), nn.Conv2d(64, num_classes, 1))
        self.boxes = nn.Sequential(conv_block(128, 64), nn.Conv2d(64, 4, 1))
        # Most grid cells are background. Start near 1% confidence.
        nn.init.constant_(self.scores[-1].bias, -4.595)
        # Start near 8% of image size, between the training set's median width and height.
        nn.init.constant_(self.boxes[-1].bias[2:], -2.44)

    def forward(self, features):
        features = self.context(features)
        return self.scores(features), self.boxes(features).sigmoid()


class SegmentationHead(nn.Module):
    """Combine shared features with edges from the stride-2 ResNet stem."""
    def __init__(self, num_classes):
        super().__init__()
        self.context = conv_block(128, 32)
        self.detail = nn.Conv2d(64, 16, 1)
        self.decode = nn.Sequential(conv_block(48, 32), nn.Conv2d(32, num_classes + 1, 1))

    def forward(self, shared, detail, size):
        context = F.interpolate(self.context(shared), size=detail.shape[-2:], mode="bilinear", align_corners=False)
        logits = self.decode(torch.cat([context, self.detail(detail)], dim=1))
        return F.interpolate(logits, size=size, mode="bilinear", align_corners=False)


class SharedResNetMultiTask(nn.Module):
    def __init__(self, num_classes: int = 10, pretrained: bool = True):
        super().__init__()
        weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        net = resnet50(weights=weights)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu)
        self.pool = net.maxpool
        self.layer1, self.layer2 = net.layer1, net.layer2
        self.layer3, self.layer4 = net.layer3, net.layer4
        channels = (256, 512, 1024, 2048)
        # Convert the four stages to 128 channels, then resize and add them.
        self.laterals = nn.ModuleList([nn.Conv2d(c, 128, 1) for c in channels])
        self.fuse = nn.Sequential(nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True))
        self.classifier = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, num_classes))
        self.detector = DetectionHead(num_classes)
        self.segmenter = SegmentationHead(num_classes)
        self.num_classes = num_classes

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        size = x.shape[-2:]
        detail = self.stem(x)
        c2 = self.layer1(self.pool(detail))
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        features = [c2, c3, c4, c5]
        fused = self.laterals[0](features[0])
        for feat, lateral in zip(features[1:], self.laterals[1:]):
            fused = fused + F.interpolate(lateral(feat), size=c2.shape[-2:], mode="bilinear", align_corners=False)
        shared = self.fuse(fused)
        # Boxes encode cell-relative center offsets and image-relative width and height.
        det_cls, det_box = self.detector(shared)
        seg = self.segmenter(shared, detail, size)
        return {"classification": self.classifier(shared), "det_logits": det_cls, "det_boxes": det_box,
                "segmentation": seg}


def segmentation_loss(logits, targets):
    """Cross entropy plus mean soft Dice loss over present foreground classes."""
    targets = targets.long()
    ce = F.cross_entropy(logits, targets)
    probabilities = logits.softmax(dim=1)[:, 1:]
    truth = F.one_hot(targets, logits.shape[1]).permute(0, 3, 1, 2)[:, 1:].float()
    dims = (0, 2, 3)
    area = truth.sum(dims)
    intersection = (probabilities * truth).sum(dims)
    dice = (2 * intersection + 1e-6) / (probabilities.sum(dims) + area + 1e-6)
    present = area > 0
    dice_loss = ((1 - dice) * present).sum() / present.sum().clamp_min(1)
    return ce + 0.5 * dice_loss


# ---- scale balancing state (module level: train.py is used unchanged) ----
balancer = {"ema": None, "momentum": 0.9, "reference": None}


def reset_balancer(momentum: float = 0.9):
    """Call once per training run to forget the previous run's averages."""
    balancer["ema"] = None
    balancer["momentum"] = momentum
    balancer["reference"] = None


def _balance(losses: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Return losses scaled by their own running average, so each sits around 1.0."""
    state = balancer
    # train.py disables gradients during validation. Keep the training averages fixed.
    if not torch.is_grad_enabled():
        averages = state["ema"]
        if averages is None:
            return losses
        return {name: value / max(averages[name], 1e-6) for name, value in losses.items()}

    values = {name: float(value.detach()) for name, value in losses.items()}
    if state["ema"] is None:
        state["ema"] = dict(values)
        # Remember the first step so the reported numbers are comparable across runs.
        state["reference"] = dict(values)
    scaled = {}
    for name, value in losses.items():
        average = state["ema"][name]
        scaled[name] = value / max(average, 1e-6)
        state["ema"][name] = state["momentum"] * average + (1 - state["momentum"]) * values[name]
    return scaled


def multitask_loss(outputs, class_targets, det_targets, seg_targets,
                   alpha: float = 1.0, beta: float = 1.0, gamma: float = 1.0,
                   balance: bool = True):
    """Total loss = alpha * L_cls + beta * L_det + gamma * L_seg.

    `parts` always reports the raw, unbalanced losses so the training curves keep
    their original meaning. `balance=True` only rescales what goes into the sum.
    """
    cls_loss = F.binary_cross_entropy_with_logits(outputs["classification"], class_targets)
    # Dense grid classification: every grid cell has a multi-label target; box regression is applied only
    # at cells containing an assigned object center.
    logits, target = outputs["det_logits"], det_targets["classes"]
    probability = logits.sigmoid()
    ce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    pt = probability * target + (1 - probability) * (1 - target)
    balance_map = 0.25 * target + 0.75 * (1 - target)
    det_loss = (balance_map * (1 - pt).square() * ce).sum() / target.sum().clamp_min(1)
    positive = det_targets["positive"]
    if positive.any():
        box_loss = F.smooth_l1_loss(outputs["det_boxes"].permute(0, 2, 3, 1)[positive],
                                    det_targets["boxes"][positive], beta=1 / 9)
        det_loss = det_loss + box_loss
    seg_loss = segmentation_loss(outputs["segmentation"], seg_targets)

    raw = {"classification": cls_loss, "detection": det_loss, "segmentation": seg_loss}
    weighted = _balance(raw) if balance else raw
    total = (alpha * weighted["classification"]
             + beta * weighted["detection"]
             + gamma * weighted["segmentation"])
    return total, {name: value.detach() for name, value in raw.items()}
