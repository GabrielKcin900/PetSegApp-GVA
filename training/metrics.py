"""Metricas de segmentacao com torchmetrics."""

from __future__ import annotations

import torch
from torchmetrics.classification import MulticlassAccuracy, MulticlassJaccardIndex

from dataset import NUM_CLASSES


class SegmentationMetrics:
    """IoU (Jaccard) e acuracia pixel-wise para segmentacao multiclasse."""

    def __init__(self, num_classes: int = NUM_CLASSES, device: torch.device | str = "cpu") -> None:
        self.device = device
        self.accuracy = MulticlassAccuracy(num_classes=num_classes, average="micro").to(device)
        self.iou_macro = MulticlassJaccardIndex(num_classes=num_classes, average="macro").to(device)
        self.iou_per_class = MulticlassJaccardIndex(num_classes=num_classes, average="none").to(device)

    def update(self, preds: torch.Tensor, targets: torch.Tensor) -> None:
        self.accuracy.update(preds, targets)
        self.iou_macro.update(preds, targets)
        self.iou_per_class.update(preds, targets)

    def compute(self) -> dict[str, float | list[float]]:
        iou_classes = self.iou_per_class.compute().detach().cpu().tolist()
        return {
            "accuracy": float(self.accuracy.compute().cpu()),
            "iou_macro": float(self.iou_macro.compute().cpu()),
            "iou_background": float(iou_classes[0]),
            "iou_pet": float(iou_classes[1]),
        }

    def reset(self) -> None:
        self.accuracy.reset()
        self.iou_macro.reset()
        self.iou_per_class.reset()
