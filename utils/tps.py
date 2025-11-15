# utils/tps.py
import torch
import torch.nn.functional as F
import numpy as np


def _U_func(r):
    """TPS kernel radial basis function."""
    eps = 1e-8
    r = r + eps
    return (r * r) * torch.log(r)


def tps_warp(image, src_pts, dst_pts, out_size=1024, device="cuda"):
    """
    TPS warp using GPU.
    image: (H, W, C) float32
    src_pts, dst_pts: Nx2 numpy or torch
    out_size: output resolution
    """
    device = torch.device(device if torch.cuda.is_available() else "cpu")

    if isinstance(src_pts, np.ndarray):
        src_pts = torch.tensor(src_pts, dtype=torch.float32, device=device)
    if isinstance(dst_pts, np.ndarray):
        dst_pts = torch.tensor(dst_pts, dtype=torch.float32, device=device)

    N = src_pts.shape[0]

    # Build K matrix
    diff = src_pts.unsqueeze(1) - src_pts.unsqueeze(0)
    dist = torch.linalg.norm(diff, dim=2)
    K = _U_func(dist)

    # P matrix
    ones = torch.ones(N, 1, device=device)
    P = torch.cat([ones, src_pts], dim=1)

    # L matrix (system)
    zero_pad = torch.zeros(3, 3, device=device)
    upper = torch.cat([K, P], dim=1)
    lower = torch.cat([P.t(), zero_pad], dim=1)
    L = torch.cat([upper, lower], dim=0)

    # Y vector (dst padded)
    Y = torch.cat([dst_pts, torch.zeros(3, 2, device=device)], dim=0)

    # Solve L·params = Y
    params = torch.linalg.lstsq(L, Y).solution

    W = params[:N]
    A = params[N:]

    # Build target grid
    grid_y, grid_x = torch.meshgrid(
        torch.linspace(0, out_size - 1, out_size, device=device),
        torch.linspace(0, out_size - 1, out_size, device=device),
        indexing="ij"
    )
    grid = torch.stack([grid_x, grid_y], dim=-1)  # (H, W, 2)

    # Apply TPS transform
    diff_grid = grid.unsqueeze(2) - src_pts.unsqueeze(0).unsqueeze(0)  # (H,W,N,2)
    r = torch.linalg.norm(diff_grid, dim=3)
    U = _U_func(r).unsqueeze(3)  # (H,W,N,1)

    # Compute warp
    tps_term = torch.sum(W * U, dim=2)

    affine_term = A[0] + A[1] * grid[..., 0] + A[2] * grid[..., 1]
    mapped = affine_term + tps_term  # (H, W, 2)

    # Normalize for grid_sample
    mapped_norm = mapped.clone()
    mapped_norm[..., 0] = (mapped[..., 0] / (out_size - 1)) * 2 - 1
    mapped_norm[..., 1] = (mapped[..., 1] / (out_size - 1)) * 2 - 1
    mapped_norm = mapped_norm.unsqueeze(0).unsqueeze(0)

    # Convert image to tensor
    img_t = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).to(device)

    warped = F.grid_sample(
        img_t,
        mapped_norm,
        mode="bilinear",
        padding_mode="border",
        align_corners=True
    )

    warped = warped.squeeze(0).permute(1, 2, 0).cpu().numpy()
    return warped


def multi_stage_tps_warp(image, src, dst, stages=3, out_size=1024):
    """
    Smooth multi-stage TPS warping.
    Recommended for saree fabrics + occlusion.
    """
    img = image.copy()
    for _ in range(stages):
        img = tps_warp(img, src, dst, out_size=out_size)
    return img
