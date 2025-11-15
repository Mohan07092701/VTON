# models/losses.py

import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision import models


class PerceptualLoss(nn.Module):
    """
    Perceptual loss using VGG19 features.
    Expects inputs in [0,1] normalized to ImageNet stats.
    """

    def __init__(self, layer_ids=None, weights=None):
        super().__init__()

        if layer_ids is None:
            # Use these VGG19 feature layers (conv blocks)
            layer_ids = [3, 8, 17, 26]  # relu1_2, relu2_2, relu3_3, relu4_3 approx
        if weights is None:
            weights = [1.0, 0.5, 0.25, 0.125]

        self.layer_ids = layer_ids
        self.weights = weights

        vgg = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1).features
        vgg.eval()
        for p in vgg.parameters():
            p.requires_grad = False

        self.vgg = vgg

        # ImageNet normalization
        self.register_buffer(
            "mean",
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "std",
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1),
            persistent=False,
        )

    @torch.no_grad()
    def _extract_features(self, x: torch.Tensor):
        feats = []
        h = x
        for i, layer in enumerate(self.vgg):
            h = layer(h)
            if i in self.layer_ids:
                feats.append(h)
        return feats

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # normalize to ImageNet stats
        x = (pred - self.mean) / self.std
        y = (target - self.mean) / self.std

        with torch.no_grad():
            y_feats = self._extract_features(y)

        x_feats = self._extract_features(x)

        loss = 0.0
        for w, xf, yf in zip(self.weights, x_feats, y_feats):
            loss = loss + w * F.l1_loss(xf, yf)

        return loss


class SSIMLoss(nn.Module):
    """
    Structural Similarity (SSIM) loss: 1 - SSIM.
    Lightweight implementation for 3-ch images.
    """

    def __init__(self, window_size: int = 11, channel: int = 3):
        super().__init__()
        self.window_size = window_size
        self.channel = channel
        self.register_buffer(
            "window",
            self.create_window(window_size, channel),
            persistent=False,
        )

    def create_window(self, window_size, channel):
        # Gaussian window
        def gauss(x, sigma):
            return torch.exp(-(x - window_size // 2) ** 2 / float(2 * sigma**2))

        _1d = torch.tensor([gauss(x, 1.5) for x in range(window_size)])
        _1d = (_1d / _1d.sum()).unsqueeze(1)
        _2d = _1d @ _1d.t()
        window = _2d.expand(channel, 1, window_size, window_size).contiguous()
        return window

    def forward(self, img1: torch.Tensor, img2: torch.Tensor) -> torch.Tensor:
        # Assume [0,1], 3-ch
        window = self.window.to(img1.device, dtype=img1.dtype)

        mu1 = F.conv2d(img1, window, padding=self.window_size // 2, groups=self.channel)
        mu2 = F.conv2d(img2, window, padding=self.window_size // 2, groups=self.channel)

        mu1_sq = mu1.pow(2)
        mu2_sq = mu2.pow(2)
        mu1_mu2 = mu1 * mu2

        sigma1_sq = F.conv2d(
            img1 * img1, window, padding=self.window_size // 2, groups=self.channel
        ) - mu1_sq
        sigma2_sq = F.conv2d(
            img2 * img2, window, padding=self.window_size // 2, groups=self.channel
        ) - mu2_sq
        sigma12 = F.conv2d(
            img1 * img2, window, padding=self.window_size // 2, groups=self.channel
        ) - mu1_mu2

        C1 = 0.01**2
        C2 = 0.03**2

        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / (
            (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
        )
        ssim = ssim_map.mean()
        return 1.0 - ssim  # loss


class CombinedLoss(nn.Module):
    """
    Final training loss = a * L1 + b * Perceptual + c * SSIM (optional).
    """

    def __init__(
        self,
        lambda_l1: float = 1.0,
        lambda_perc: float = 0.1,
        lambda_ssim: float = 0.0,
    ):
        super().__init__()
        self.lambda_l1 = lambda_l1
        self.lambda_perc = lambda_perc
        self.lambda_ssim = lambda_ssim

        self.l1 = nn.L1Loss()
        self.perc = PerceptualLoss()
        self.ssim = SSIMLoss() if lambda_ssim > 0.0 else None

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        loss = 0.0

        if self.lambda_l1 > 0:
            loss = loss + self.lambda_l1 * self.l1(pred, target)

        if self.lambda_perc > 0:
            loss = loss + self.lambda_perc * self.perc(pred, target)

        if self.lambda_ssim > 0 and self.ssim is not None:
            loss = loss + self.lambda_ssim * self.ssim(pred, target)

        return loss
