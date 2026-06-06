"""Oxford-IIIT Pet — carregamento, subset e transforms para segmentacao binaria."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.datasets import OxfordIIITPet
from torchvision.transforms import functional as TF

DATA_DIR = Path(__file__).resolve().parent / "data"
IMAGE_SIZE = 256
NUM_CLASSES = 2
TRAIN_SUBSET_SIZE = 2944
VAL_SUBSET_SIZE = 736
IGNORE_INDEX = 255
RANDOM_SEED = 42

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class DatasetInfo:
    train_size: int
    val_size: int
    image_size: int
    num_classes: int
    data_dir: Path


class PetSegmentationDataset(Dataset):
    """Wrapper que redimensiona imagem/mascara e converte trimap em binario (0=fundo, 1=pet)."""

    def __init__(
        self,
        base: Dataset,
        image_size: int = IMAGE_SIZE,
        augment: bool = False,
    ) -> None:
        self.base = base
        self.image_size = image_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image, mask = self.base[index]

        image = TF.resize(image, [self.image_size, self.image_size])
        mask = TF.resize(
            mask,
            [self.image_size, self.image_size],
            interpolation=TF.InterpolationMode.NEAREST,
        )

        if self.augment:
            if random.random() > 0.5:
                image = TF.hflip(image)
                mask = TF.hflip(mask)
            if random.random() > 0.5:
                image = TF.adjust_brightness(image, brightness_factor=random.uniform(0.8, 1.2))
            if random.random() > 0.5:
                image = TF.adjust_contrast(image, contrast_factor=random.uniform(0.8, 1.2))
            if random.random() > 0.5:
                image = TF.adjust_saturation(image, saturation_factor=random.uniform(0.8, 1.2))

        image = TF.to_tensor(image)
        image = TF.normalize(image, IMAGENET_MEAN, IMAGENET_STD)

        trimap = torch.from_numpy(np.array(mask, dtype=np.int64))
        # Trimap Oxford: 1=pet, 2=fundo, 3=borda (borda ignorada na loss)
        mask_tensor = torch.full_like(trimap, IGNORE_INDEX)
        mask_tensor[trimap == 1] = 1
        mask_tensor[trimap == 2] = 0

        return image, mask_tensor


def _split_indices(total: int, train_size: int, val_size: int, seed: int) -> tuple[list[int], list[int]]:
    if train_size + val_size > total:
        raise ValueError(
            f"Subset ({train_size}+{val_size}) maior que dataset ({total}). "
            "Reduza train_size ou val_size."
        )

    indices = list(range(total))
    rng = random.Random(seed)
    rng.shuffle(indices)
    return indices[:train_size], indices[train_size : train_size + val_size]


def build_datasets(
    data_dir: Path | str = DATA_DIR,
    train_size: int = TRAIN_SUBSET_SIZE,
    val_size: int = VAL_SUBSET_SIZE,
    image_size: int = IMAGE_SIZE,
    seed: int = RANDOM_SEED,
    download: bool = True,
) -> tuple[PetSegmentationDataset, PetSegmentationDataset, DatasetInfo]:
    root = Path(data_dir)
    root.mkdir(parents=True, exist_ok=True)

    full = OxfordIIITPet(
        root=str(root),
        split="trainval",
        target_types="segmentation",
        download=download,
    )

    train_indices, val_indices = _split_indices(len(full), train_size, val_size, seed)
    train_ds = PetSegmentationDataset(Subset(full, train_indices), image_size=image_size, augment=True)
    val_ds = PetSegmentationDataset(Subset(full, val_indices), image_size=image_size, augment=False)

    info = DatasetInfo(
        train_size=len(train_ds),
        val_size=len(val_ds),
        image_size=image_size,
        num_classes=NUM_CLASSES,
        data_dir=root,
    )
    return train_ds, val_ds, info


def build_dataloaders(
    batch_size: int = 8,
    num_workers: int = 0,
    **dataset_kwargs,
) -> tuple[DataLoader, DataLoader, DatasetInfo]:
    train_ds, val_ds, info = build_datasets(**dataset_kwargs)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, val_loader, info


def denormalize_image(image: torch.Tensor) -> torch.Tensor:
    """Converte tensor normalizado (C,H,W) de volta para [0, 1]."""
    mean = torch.tensor(IMAGENET_MEAN, device=image.device).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=image.device).view(3, 1, 1)
    return (image * std + mean).clamp(0.0, 1.0)


def mask_to_rgb(mask: torch.Tensor) -> np.ndarray:
    """Mascara binaria (H,W) -> RGB para visualizacao (fundo=preto, pet=verde)."""
    mask_np = mask.detach().cpu().numpy().astype(np.uint8)
    rgb = np.zeros((*mask_np.shape, 3), dtype=np.uint8)
    rgb[mask_np == 1] = (0, 200, 0)
    return rgb


def overlay_mask(image: torch.Tensor, mask: torch.Tensor, alpha: float = 0.45) -> np.ndarray:
    """Sobrepoe mascara verde semi-transparente na imagem [0,1] (C,H,W)."""
    rgb = (denormalize_image(image).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    color_mask = mask_to_rgb(mask)
    blended = rgb.astype(np.float32)
    pet_pixels = mask.cpu().numpy().astype(bool)
    blended[pet_pixels] = (1.0 - alpha) * blended[pet_pixels] + alpha * color_mask[pet_pixels]
    return blended.astype(np.uint8)
