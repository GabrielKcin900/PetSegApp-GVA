"""Funcoes de loss para segmentacao."""

from __future__ import annotations

import torch
import torch.nn.functional as F

IGNORE_INDEX = 255


def dice_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int = 2,
    ignore_index: int = IGNORE_INDEX,
) -> torch.Tensor:
    """Dice loss multiclasse (media sobre classes, ignora pixels de borda)."""
    probs = F.softmax(logits, dim=1)
    valid = targets != ignore_index
    if valid.sum() == 0:
        return logits.sum() * 0.0

    dice_scores: list[torch.Tensor] = []
    for class_id in range(num_classes):
        pred_c = probs[:, class_id][valid]
        target_c = (targets[valid] == class_id).float()
        intersection = (pred_c * target_c).sum()
        union = pred_c.sum() + target_c.sum()
        dice = (2.0 * intersection + 1.0) / (union + 1.0)
        dice_scores.append(dice)

    dice_mean = torch.stack(dice_scores).mean()
    return 1.0 - dice_mean


def segmentation_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    ce_criterion: torch.nn.Module,
    dice_weight: float = 0.5,
) -> torch.Tensor:
    ce = ce_criterion(logits, targets)
    dice = dice_loss(logits, targets)
    return ce + dice_weight * dice
