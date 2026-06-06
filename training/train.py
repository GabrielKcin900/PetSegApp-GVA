"""Treino UNet na GPU — loss CE+Dice, borda ignorada, best por IoU pet."""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

from dataset import IGNORE_INDEX, RANDOM_SEED, TRAIN_SUBSET_SIZE, VAL_SUBSET_SIZE, build_dataloaders
from losses import segmentation_loss
from metrics import SegmentationMetrics
from model import build_unet, count_parameters

CHECKPOINT_DIR = Path(__file__).resolve().parent / "checkpoints"
HISTORY_PATH = CHECKPOINT_DIR / "history.json"


@dataclass
class EpochMetrics:
    epoch: int
    train_loss: float
    val_loss: float
    val_iou_pet: float
    val_accuracy: float
    lr: float
    seconds: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Treino UNet (GPU obrigatoria)")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--dice-weight", type=float, default=0.5)
    parser.add_argument("--train-size", type=int, default=TRAIN_SUBSET_SIZE)
    parser.add_argument("--val-size", type=int, default=VAL_SUBSET_SIZE)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--checkpoint-dir", type=Path, default=CHECKPOINT_DIR)
    parser.add_argument("--resume", type=Path, default=None, help="Continuar de um checkpoint .pt")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def require_gpu() -> torch.device:
    if not torch.cuda.is_available():
        raise SystemExit(
            "ERRO: CUDA indisponivel.\n"
            "Este script exige GPU.\n"
            "Interrompido — aguardando sua decisao."
        )

    device = torch.device("cuda:0")
    print(f"GPU: {torch.cuda.get_device_name(0)}")

    try:
        probe = nn.Conv2d(3, 4, kernel_size=3, padding=1).to(device)
        x = torch.randn(2, 3, 64, 64, device=device, requires_grad=True)
        loss = probe(x).mean()
        loss.backward()
        torch.cuda.synchronize()
    except RuntimeError as exc:
        raise SystemExit(f"ERRO: GPU falhou no teste forward/backward.\n{exc}") from exc

    print("Teste GPU forward/backward: OK")
    return device


def _masks_for_metrics(masks: torch.Tensor) -> torch.Tensor:
    """Pixels de borda (255) tratados como fundo apenas para metricas."""
    out = masks.clone()
    out[out == IGNORE_INDEX] = 0
    return out


@torch.no_grad()
def estimate_class_weights(loader: torch.utils.data.DataLoader, device: torch.device) -> torch.Tensor:
    counts = torch.zeros(2, dtype=torch.float64)
    for _, masks in loader:
        masks = masks.view(-1)
        valid = masks != IGNORE_INDEX
        for class_id in range(2):
            counts[class_id] += (masks[valid] == class_id).sum().item()

    total = counts.sum()
    weights = total / (2.0 * counts.clamp(min=1.0))
    weights = weights / weights.sum() * 2.0
    print(f"Pesos de classe (bg, pet): {weights[0]:.3f}, {weights[1]:.3f}")
    return weights.float().to(device)


def run_train_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    ce_criterion: nn.Module,
    device: torch.device,
    optimizer: Adam,
    dice_weight: float,
) -> float:
    model.train()
    total_loss = 0.0
    total_batches = 0

    for images, masks in tqdm(loader, leave=False, desc="train"):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        logits = model(images)
        loss = segmentation_loss(logits, masks, ce_criterion, dice_weight=dice_weight)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_batches += 1

    return total_loss / max(total_batches, 1)


@torch.no_grad()
def run_val_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    ce_criterion: nn.Module,
    device: torch.device,
    dice_weight: float,
) -> tuple[float, float, float]:
    model.eval()
    total_loss = 0.0
    total_batches = 0
    metrics = SegmentationMetrics(device=device)

    for images, masks in tqdm(loader, leave=False, desc="val"):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        logits = model(images)
        loss = segmentation_loss(logits, masks, ce_criterion, dice_weight=dice_weight)
        preds = logits.argmax(dim=1)

        metrics.update(preds, _masks_for_metrics(masks))
        total_loss += loss.item()
        total_batches += 1

    result = metrics.compute()
    return (
        total_loss / max(total_batches, 1),
        float(result["iou_pet"]),
        float(result["accuracy"]),
    )


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: Adam,
    scheduler: ReduceLROnPlateau,
    epoch: int,
    train_loss: float,
    val_loss: float,
    val_iou_pet: float,
    info,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_iou_pet": val_iou_pet,
            "dataset_info": asdict(info),
        },
        path,
    )


def main() -> int:
    args = parse_args()
    set_seed(args.seed)

    print("=== Treino melhorado (GPU) ===")
    device = require_gpu()

    train_loader, val_loader, info = build_dataloaders(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        train_size=args.train_size,
        val_size=args.val_size,
        download=False,
    )

    class_weights = estimate_class_weights(train_loader, device)
    ce_criterion = nn.CrossEntropyLoss(weight=class_weights, ignore_index=IGNORE_INDEX)

    model = build_unet().to(device)
    optimizer = Adam(model.parameters(), lr=args.lr)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3, min_lr=1e-6)

    start_epoch = 1
    if args.resume and args.resume.exists():
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        print(f"Retomando do epoch {start_epoch} ({args.resume})")

    print(f"Train: {info.train_size} | Val: {info.val_size}")
    print(f"Epochs: {args.epochs} | Batch: {args.batch_size} | LR: {args.lr}")
    print(f"Dice weight: {args.dice_weight} | Borda ignorada: {IGNORE_INDEX}")
    print(f"Parametros: {count_parameters(model):,}")

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict] = []
    best_iou = 0.0
    best_loss = float("inf")

    for epoch in range(start_epoch, args.epochs + 1):
        start = time.perf_counter()
        print(f"\nEpoca {epoch}/{args.epochs}")

        train_loss = run_train_epoch(
            model, train_loader, ce_criterion, device, optimizer, args.dice_weight
        )
        val_loss, val_iou_pet, val_acc = run_val_epoch(
            model, val_loader, ce_criterion, device, args.dice_weight
        )
        scheduler.step(val_iou_pet)
        elapsed = time.perf_counter() - start

        metrics = EpochMetrics(
            epoch=epoch,
            train_loss=train_loss,
            val_loss=val_loss,
            val_iou_pet=val_iou_pet,
            val_accuracy=val_acc,
            lr=optimizer.param_groups[0]["lr"],
            seconds=elapsed,
        )
        history.append(asdict(metrics))

        print(
            f"  train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"IoU_pet={val_iou_pet * 100:.2f}% | acc={val_acc * 100:.2f}% | "
            f"lr={metrics.lr:.6f} | tempo={elapsed:.1f}s"
        )

        save_checkpoint(
            args.checkpoint_dir / "last.pt",
            model,
            optimizer,
            scheduler,
            epoch,
            train_loss,
            val_loss,
            val_iou_pet,
            info,
        )

        if val_iou_pet > best_iou:
            best_iou = val_iou_pet
            save_checkpoint(
                args.checkpoint_dir / "best_iou.pt",
                model,
                optimizer,
                scheduler,
                epoch,
                train_loss,
                val_loss,
                val_iou_pet,
                info,
            )
            print(f"  novo best_iou.pt (IoU pet={val_iou_pet * 100:.2f}%)")

        if val_loss < best_loss:
            best_loss = val_loss
            save_checkpoint(
                args.checkpoint_dir / "best.pt",
                model,
                optimizer,
                scheduler,
                epoch,
                train_loss,
                val_loss,
                val_iou_pet,
                info,
            )
            print(f"  novo best.pt (val_loss={val_loss:.4f})")

    HISTORY_PATH.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"\nHistorico: {HISTORY_PATH}")
    print(f"Melhor IoU pet: {best_iou * 100:.2f}% -> {args.checkpoint_dir / 'best_iou.pt'}")
    print("Treino concluido.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
