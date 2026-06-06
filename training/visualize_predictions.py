"""Passo 6 — visualiza original, GT, predicao e overlay."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from dataset import NUM_CLASSES, build_datasets, denormalize_image, mask_to_rgb, overlay_mask
from evaluate import CHECKPOINT_DIR, load_model, resolve_device

DEFAULT_CHECKPOINT = CHECKPOINT_DIR / "best_iou.pt"

DEFAULT_OUTPUT = Path(__file__).resolve().parent / "outputs" / "predictions"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualizacao de predicoes — Passo 6")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--num-samples", type=int, default=5)
    parser.add_argument("--split", choices=["val", "train"], default="val")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def mask_to_rgb_pred(mask: torch.Tensor) -> np.ndarray:
    """Predicao em ciano para distinguir da GT (verde)."""
    mask_np = mask.detach().cpu().numpy().astype(np.uint8)
    rgb = np.zeros((*mask_np.shape, 3), dtype=np.uint8)
    rgb[mask_np == 1] = (0, 180, 255)
    return rgb


def overlay_prediction(image: torch.Tensor, mask: torch.Tensor, alpha: float = 0.45) -> np.ndarray:
    rgb = (denormalize_image(image).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    color_mask = mask_to_rgb_pred(mask)
    blended = rgb.astype(np.float32)
    pet_pixels = mask.cpu().numpy().astype(bool)
    blended[pet_pixels] = (1.0 - alpha) * blended[pet_pixels] + alpha * color_mask[pet_pixels]
    return blended.astype(np.uint8)


def save_prediction_figure(
    image: torch.Tensor,
    gt_mask: torch.Tensor,
    pred_mask: torch.Tensor,
    title: str,
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))

    img_rgb = (denormalize_image(image).permute(1, 2, 0).cpu().numpy() * 255).astype("uint8")

    axes[0].imshow(img_rgb)
    axes[0].set_title("Original")
    axes[0].axis("off")

    axes[1].imshow(mask_to_rgb(gt_mask))
    axes[1].set_title("GT (verde)")
    axes[1].axis("off")

    axes[2].imshow(mask_to_rgb_pred(pred_mask))
    axes[2].set_title("Predicao (ciano)")
    axes[2].axis("off")

    axes[3].imshow(overlay_prediction(image, pred_mask))
    axes[3].set_title("Overlay predicao")
    axes[3].axis("off")

    fig.suptitle(title)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def main() -> int:
    args = parse_args()
    device = resolve_device(args.device)

    print("=== Passo 6 — Visualizacao ===")
    print(f"Device: {device}")
    print(f"Checkpoint: {args.checkpoint}")

    model, checkpoint = load_model(args.checkpoint, device)
    print(f"Epoca do checkpoint: {checkpoint.get('epoch', '?')}")

    train_ds, val_ds, info = build_datasets(download=False)
    dataset = val_ds if args.split == "val" else train_ds

    args.output_dir.mkdir(parents=True, exist_ok=True)
    count = min(args.num_samples, len(dataset))

    for index in range(count):
        image, gt_mask = dataset[index]
        image_batch = image.unsqueeze(0).to(device)
        pred_mask = model(image_batch).argmax(dim=1).squeeze(0).cpu()

        iou_sample = ((pred_mask == gt_mask) & (gt_mask == 1)).sum().float()
        union = ((pred_mask == 1) | (gt_mask == 1)).sum().float()
        sample_iou = (iou_sample / union.clamp(min=1)).item() if union > 0 else 1.0

        out_path = args.output_dir / f"{args.split}_pred_{index:02d}.png"
        save_prediction_figure(
            image,
            gt_mask,
            pred_mask,
            title=f"{args.split} #{index} | IoU pet ~ {sample_iou * 100:.1f}%",
            output_path=out_path,
        )
        print(f"  salvo: {out_path} (IoU pet amostra: {sample_iou * 100:.1f}%)")

    print(f"\nPasso 6 validado: {count} imagens em {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
