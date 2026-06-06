"""UNet para segmentacao semantica binaria (pet vs fundo)."""

from __future__ import annotations

import torch
import torch.nn as nn

from dataset import IMAGE_SIZE, NUM_CLASSES


class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DownBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = DoubleConv(in_channels, out_channels)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.conv(x)
        return features, self.pool(features)


class UpBlock(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv = DoubleConv(out_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            diff_y = skip.shape[-2] - x.shape[-2]
            diff_x = skip.shape[-1] - x.shape[-1]
            x = nn.functional.pad(
                x,
                [diff_x // 2, diff_x - diff_x // 2, diff_y // 2, diff_y - diff_y // 2],
            )
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class UNet(nn.Module):
    """UNet padrao com 4 niveis de encoder/decoder."""

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = NUM_CLASSES,
        features: tuple[int, ...] = (64, 128, 256, 512),
    ) -> None:
        super().__init__()
        if len(features) != 4:
            raise ValueError("Esperado 4 niveis em features.")

        f1, f2, f3, f4 = features

        self.down1 = DownBlock(in_channels, f1)
        self.down2 = DownBlock(f1, f2)
        self.down3 = DownBlock(f2, f3)
        self.down4 = DownBlock(f3, f4)

        self.bottleneck = DoubleConv(f4, f4 * 2)

        self.up1 = UpBlock(f4 * 2, f4, f4)
        self.up2 = UpBlock(f4, f3, f3)
        self.up3 = UpBlock(f3, f2, f2)
        self.up4 = UpBlock(f2, f1, f1)

        self.head = nn.Conv2d(f1, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s1, x = self.down1(x)
        s2, x = self.down2(x)
        s3, x = self.down3(x)
        s4, x = self.down4(x)

        x = self.bottleneck(x)

        x = self.up1(x, s4)
        x = self.up2(x, s3)
        x = self.up3(x, s2)
        x = self.up4(x, s1)

        return self.head(x)


def build_unet(
    in_channels: int = 3,
    num_classes: int = NUM_CLASSES,
    image_size: int = IMAGE_SIZE,
) -> UNet:
    """Factory alinhada ao pipeline (256x256, 2 classes)."""
    del image_size  # reservado para validacao futura / export
    return UNet(in_channels=in_channels, num_classes=num_classes)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
