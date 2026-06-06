"""Passo 3 — valida arquitetura UNet (forward pass CPU/GPU)."""

from __future__ import annotations

import argparse

import torch

from dataset import IMAGE_SIZE, NUM_CLASSES, build_dataloaders
from model import build_unet, count_parameters


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validacao UNet — Passo 3")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--skip-dataloader", action="store_true", help="So testa tensor sintetico")
    return parser.parse_args()


def _run_forward(
    model: torch.nn.Module,
    images: torch.Tensor,
    device: torch.device,
    label: str,
) -> torch.Tensor:
    model = model.to(device)
    images = images.to(device)

    with torch.no_grad():
        logits = model(images)

    print(f"\n[{label}] device={device}")
    print(f"  entrada:  {tuple(images.shape)}")
    print(f"  saida:    {tuple(logits.shape)}")
    print(f"  dtype:    {logits.dtype}")

    expected = (images.shape[0], NUM_CLASSES, IMAGE_SIZE, IMAGE_SIZE)
    if tuple(logits.shape) != expected:
        raise RuntimeError(f"Shape esperado {expected}, obtido {tuple(logits.shape)}")

    return logits


def main() -> int:
    args = parse_args()

    model = build_unet()
    model.eval()
    print("=== UNet ===")
    print(f"Classes: {NUM_CLASSES}")
    print(f"Resolucao: {IMAGE_SIZE}x{IMAGE_SIZE}")
    print(f"Parametros treinaveis: {count_parameters(model):,}")

    dummy = torch.randn(args.batch_size, 3, IMAGE_SIZE, IMAGE_SIZE)
    _run_forward(model, dummy, torch.device("cpu"), "tensor sintetico")

    if torch.cuda.is_available():
        try:
            _run_forward(build_unet(), dummy, torch.device("cuda:0"), "tensor sintetico")
        except RuntimeError as exc:
            print(f"\n[AVISO] Forward na GPU falhou: {exc}")
            print("Treino ainda pode usar CPU; ou atualize PyTorch (cu128) para RTX 50xx.")
    else:
        print("\nCUDA indisponivel — pulando teste GPU.")

    if not args.skip_dataloader:
        train_loader, _, info = build_dataloaders(
            batch_size=args.batch_size,
            download=False,
        )
        images, masks = next(iter(train_loader))
        print(f"\n[DataLoader] batch real — train_size={info.train_size}")
        print(f"  imagens: {tuple(images.shape)}")
        print(f"  mascaras: {tuple(masks.shape)}")

        logits = _run_forward(build_unet(), images, torch.device("cpu"), "batch real")
        preds = logits.argmax(dim=1)
        if preds.shape != masks.shape:
            raise RuntimeError("Predicao e mascara devem ter o mesmo shape espacial.")

        print(f"  pred shape: {tuple(preds.shape)}")
        print("  batch real: OK")

    print("\nPasso 3 validado: UNet pronta para treino.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
