# models/refiner.py

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """
    Basic conv -> BN -> ReLU block.
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class SareeRefiner(nn.Module):
    """
    UNet-like refinement network.

    - Input: coarse_drape (B,3,H,W), person (B,3,H,W)
    - Concatenated to 6 channels: [coarse, person]
    - Output: refined RGB image (B,3,H,W) in [0,1]
    """

    def __init__(self, in_channels: int = 6, base_channels: int = 64):
        super().__init__()

        # ---------- Encoder ----------
        self.enc1 = ConvBlock(in_channels, base_channels)          # 6 -> 64
        self.pool1 = nn.MaxPool2d(2)                              # 1024 -> 512

        self.enc2 = ConvBlock(base_channels, base_channels * 2)   # 64 -> 128
        self.pool2 = nn.MaxPool2d(2)                              # 512 -> 256

        self.enc3 = ConvBlock(base_channels * 2, base_channels * 4)  # 128 -> 256
        self.pool3 = nn.MaxPool2d(2)                                 # 256 -> 128

        self.enc4 = ConvBlock(base_channels * 4, base_channels * 8)  # 256 -> 512
        self.pool4 = nn.MaxPool2d(2)                                 # 128 -> 64

        # Bottleneck
        self.bottleneck = ConvBlock(base_channels * 8, base_channels * 16)  # 512 -> 1024

        # ---------- Decoder ----------
        self.up4 = nn.ConvTranspose2d(base_channels * 16, base_channels * 8, 2, stride=2)
        self.dec4 = ConvBlock(base_channels * 16, base_channels * 8)  # (up + skip) 1024 -> 512

        self.up3 = nn.ConvTranspose2d(base_channels * 8, base_channels * 4, 2, stride=2)
        self.dec3 = ConvBlock(base_channels * 8, base_channels * 4)   # 512 -> 256

        self.up2 = nn.ConvTranspose2d(base_channels * 4, base_channels * 2, 2, stride=2)
        self.dec2 = ConvBlock(base_channels * 4, base_channels * 2)   # 256 -> 128

        self.up1 = nn.ConvTranspose2d(base_channels * 2, base_channels, 2, stride=2)
        self.dec1 = ConvBlock(base_channels * 2, base_channels)       # 128 -> 64

        # Final 3-channel RGB output
        self.final_conv = nn.Conv2d(base_channels, 3, kernel_size=1)
        self.final_act = nn.Sigmoid()  # outputs in [0,1]

    def forward(self, coarse: torch.Tensor, person: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            coarse: (B,3,H,W) coarse draped saree
            person: (B,3,H,W) original person image

        Returns:
            refined: (B,3,H,W) refined output in [0,1]
        """
        # Concatenate along channels -> (B,6,H,W)
        x = torch.cat([coarse, person], dim=1)

        # Encoder
        e1 = self.enc1(x)            # 1024 x 1024
        p1 = self.pool1(e1)          # 512 x 512

        e2 = self.enc2(p1)
        p2 = self.pool2(e2)          # 256 x 256

        e3 = self.enc3(p2)
        p3 = self.pool3(e3)          # 128 x 128

        e4 = self.enc4(p3)
        p4 = self.pool4(e4)          # 64 x 64

        # Bottleneck
        b = self.bottleneck(p4)

        # Decoder
        d4 = self.up4(b)             # 128 x 128
        d4 = torch.cat([d4, e4], dim=1)
        d4 = self.dec4(d4)

        d3 = self.up3(d4)            # 256 x 256
        d3 = torch.cat([d3, e3], dim=1)
        d3 = self.dec3(d3)

        d2 = self.up2(d3)            # 512 x 512
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)            # 1024 x 1024
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)

        out = self.final_conv(d1)
        out = self.final_act(out)    # [0,1]

        return out
