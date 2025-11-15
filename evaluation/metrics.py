# evaluation/metrics.py
import torch
import torch.nn.functional as F
import lpips
import math


def psnr(pred, gt):
    mse = F.mse_loss(pred, gt).item()
    if mse == 0:
        return 100
    PIXEL_MAX = 1.0
    return 20 * math.log10(PIXEL_MAX / math.sqrt(mse))


def ssim(pred, gt):
    # Simple SSIM implementation
    mu_x = pred.mean()
    mu_y = gt.mean()
    sigma_x = pred.var()
    sigma_y = gt.var()
    sigma_xy = ((pred - mu_x) * (gt - mu_y)).mean()

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    ssim_val = ((2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)) / \
               ((mu_x ** 2 + mu_y ** 2 + C1) * (sigma_x + sigma_y + C2))
    return float(ssim_val)


class LPIPS_Scorer:
    def __init__(self):
        self.loss_fn = lpips.LPIPS(net='vgg').cuda()

    def __call__(self, pred, gt):
        return float(self.loss_fn(pred, gt).item())
