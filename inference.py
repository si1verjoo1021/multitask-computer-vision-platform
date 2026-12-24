"""Postprocess a shared model's outputs for visualization and evaluation."""
import torch
import torch.nn.functional as F
from torchvision.ops import batched_nms


@torch.no_grad()
def postprocess(outputs, original_sizes, score_threshold=0.1, nms_threshold=0.5, max_detections=300):
    """Return scores, xywh boxes and class masks. Sizes are (width, height)."""
    class_scores = outputs["classification"].sigmoid()
    det_scores = outputs["det_logits"].sigmoid()
    det_boxes = outputs["det_boxes"].permute(0, 2, 3, 1)
    results = []
    for i, (width, height) in enumerate(original_sizes):
        _, rows, cols = det_scores[i].shape
        scores, indices = det_scores[i].flatten().topk(min(max_detections * 5, det_scores[i].numel()))
        keep = scores >= score_threshold
        scores, indices = scores[keep], indices[keep]
        labels = indices // (rows * cols)
        ys, xs = (indices // cols) % rows, indices % cols
        b = det_boxes[i, ys, xs]
        cx, cy = (xs + b[:, 0]) / cols * width, (ys + b[:, 1]) / rows * height
        bw, bh = b[:, 2] * width, b[:, 3] * height
        xyxy = torch.stack(((cx - bw / 2).clamp(0, width), (cy - bh / 2).clamp(0, height),
                            (cx + bw / 2).clamp(0, width), (cy + bh / 2).clamp(0, height)), dim=1)
        valid = (xyxy[:, 2] > xyxy[:, 0]) & (xyxy[:, 3] > xyxy[:, 1])
        xyxy, scores, labels = xyxy[valid], scores[valid], labels[valid]
        selected = batched_nms(xyxy, scores, labels, nms_threshold)[:max_detections]
        xyxy, scores, labels = xyxy[selected], scores[selected], labels[selected]
        xywh = xyxy.clone()
        xywh[:, 2:] -= xywh[:, :2]
        mask = F.interpolate(outputs["segmentation"][i:i+1], size=(height, width), mode="bilinear", align_corners=False).argmax(1)[0]
        results.append({"classification": class_scores[i].cpu(), "boxes": xywh.cpu(),
                        "labels": (labels + 1).cpu(), "scores": scores.cpu(), "mask": mask.cpu()})
    return results
