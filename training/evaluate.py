"""Passo 5 — avaliacao com IoU e acuracia (torchmetrics)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from tqdm import tqdm

from dataset import IGNORE_INDEX, NUM_CLASSES, build_dataloaders
from metrics import SegmentationMetrics
from model import build_unet

CHECKPOINT_DIR = Path(__file__).resolve().parent / "checkpoints"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "outputs" / "metrics.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Avaliacao UNet — Passo 5")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT_DIR / "best_iou.pt")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--eval-train", action="store_true", help="Tambem avalia no subset de treino")
    return parser.parse_args()


def resolve_device(choice: str) -> torch.device:
    if choice == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit(
                "ERRO: --device cuda solicitado, mas CUDA indisponivel.\n"
                "Use --device cpu ou corrija o ambiente GPU."
            )
        return torch.device("cuda:0")
    return torch.device("cpu")


def load_model(checkpoint_path: Path, device: torch.device) -> tuple[torch.nn.Module, dict]:
    if not checkpoint_path.exists():
        raise SystemExit(f"ERRO: checkpoint nao encontrado: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = build_unet(num_classes=NUM_CLASSES).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


@torch.no_grad()
def evaluate_split(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    split_name: str,
) -> dict[str, float | list[float]]:
    metrics = SegmentationMetrics(num_classes=NUM_CLASSES, device=device)

    for images, masks in tqdm(loader, desc=f"eval-{split_name}"):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        preds = model(images).argmax(dim=1)
        masks_eval = masks.clone()
        masks_eval[masks_eval == IGNORE_INDEX] = 0
        metrics.update(preds, masks_eval)

    result = metrics.compute()
    result["split"] = split_name
    result["samples"] = len(loader.dataset)
    return result


def main() -> int:
    args = parse_args()
    device = resolve_device(args.device)

    print("=== Passo 5 — Metricas (IoU + Acuracia) ===")
    print(f"Device: {device}")
    print(f"Checkpoint: {args.checkpoint}")

    model, checkpoint = load_model(args.checkpoint, device)
    epoch = checkpoint.get("epoch", "?")
    val_loss = checkpoint.get("val_loss", "?")
    print(f"Epoca do checkpoint: {epoch} | val_loss salvo: {val_loss}")

    _, val_loader, info = build_dataloaders(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        download=False,
    )

    report: dict = {
        "checkpoint": str(args.checkpoint),
        "epoch": epoch,
        "val_loss_at_checkpoint": val_loss,
        "dataset": {
            "train_size": info.train_size,
            "val_size": info.val_size,
            "num_classes": info.num_classes,
        },
        "splits": {},
    }

    val_metrics = evaluate_split(model, val_loader, device, "val")
    report["splits"]["val"] = val_metrics

    print("\n--- Validacao ---")
    print(f"  Acuracia (pixel): {val_metrics['accuracy'] * 100:.2f}%")
    print(f"  IoU macro:        {val_metrics['iou_macro'] * 100:.2f}%")
    print(f"  IoU fundo:        {val_metrics['iou_background'] * 100:.2f}%")
    print(f"  IoU pet:          {val_metrics['iou_pet'] * 100:.2f}%")

    if args.eval_train:
        train_loader, _, _ = build_dataloaders(
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            download=False,
        )
        train_metrics = evaluate_split(model, train_loader, device, "train")
        report["splits"]["train"] = train_metrics
        print("\n--- Treino ---")
        print(f"  Acuracia (pixel): {train_metrics['accuracy'] * 100:.2f}%")
        print(f"  IoU pet:          {train_metrics['iou_pet'] * 100:.2f}%")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nRelatorio salvo: {args.output}")
    print("Passo 5 validado: metricas calculadas.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
