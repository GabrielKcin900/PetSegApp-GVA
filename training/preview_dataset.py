"""Passo 2 — baixa Oxford-IIIT Pet, mostra estatisticas e salva previews."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from dataset import (
    DATA_DIR,
    TRAIN_SUBSET_SIZE,
    VAL_SUBSET_SIZE,
    build_datasets,
    denormalize_image,
    mask_to_rgb,
    overlay_mask,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preview do dataset Oxford-IIIT Pet")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--train-size", type=int, default=TRAIN_SUBSET_SIZE)
    parser.add_argument("--val-size", type=int, default=VAL_SUBSET_SIZE)
    parser.add_argument("--num-samples", type=int, default=3, help="Amostras salvas por split")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "outputs" / "dataset_preview",
    )
    return parser.parse_args()


def _pixel_stats(loader_name: str, images: torch.Tensor, masks: torch.Tensor) -> None:
    pet_ratio = masks.float().mean().item()
    print(f"{loader_name}: batch shape imagem={tuple(images.shape)}, mascara={tuple(masks.shape)}")
    print(f"  pixels pet (classe 1): {pet_ratio * 100:.2f}%")


def save_sample_figure(
    image: torch.Tensor,
    mask: torch.Tensor,
    title: str,
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    img_rgb = (denormalize_image(image).permute(1, 2, 0).cpu().numpy() * 255).astype("uint8")
    axes[0].imshow(img_rgb)
    axes[0].set_title("Imagem")
    axes[0].axis("off")

    axes[1].imshow(mask_to_rgb(mask))
    axes[1].set_title("Mascara (pet=verde)")
    axes[1].axis("off")

    axes[2].imshow(overlay_mask(image, mask))
    axes[2].set_title("Overlay")
    axes[2].axis("off")

    fig.suptitle(title)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    args = parse_args()

    print("Baixando/carregando Oxford-IIIT Pet...")
    train_ds, val_ds, info = build_datasets(
        data_dir=args.data_dir,
        train_size=args.train_size,
        val_size=args.val_size,
        download=True,
    )

    print("\n=== Dataset ===")
    print(f"Diretorio: {info.data_dir}")
    print(f"Train subset: {info.train_size}")
    print(f"Val subset:   {info.val_size}")
    print(f"Resolucao:    {info.image_size}x{info.image_size}")
    print(f"Classes:      {info.num_classes} (0=fundo, 1=pet)")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    for split_name, dataset in [("train", train_ds), ("val", val_ds)]:
        print(f"\n--- Preview {split_name} ---")
        for i in range(min(args.num_samples, len(dataset))):
            image, mask = dataset[i]
            unique, counts = torch.unique(mask, return_counts=True)
            stats = {int(k.item()): int(v.item()) for k, v in zip(unique, counts)}
            print(f"  amostra {i}: contagem pixels por classe {stats}")

            if i == 0:
                batch_img = image.unsqueeze(0)
                batch_mask = mask.unsqueeze(0)
                _pixel_stats(split_name, batch_img, batch_mask)

            out_file = args.output_dir / f"{split_name}_sample_{i:02d}.png"
            save_sample_figure(
                image,
                mask,
                title=f"Oxford-IIIT Pet ({split_name} #{i})",
                output_path=out_file,
            )
            print(f"  salvo: {out_file}")

    print(f"\nPasso 2 validado: previews em {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
