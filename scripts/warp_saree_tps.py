# scripts/warp_saree_tps.py
import os
import numpy as np
import torch
import cv2
from utils.tps import multi_stage_warp
from utils.image_ops import load_image_cv2, save_image_cv2

def warp_saree_tps(textures_dir, person_mask_dir, pose_dir, out_dir, image_size=1024):
    os.makedirs(out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    for fname in os.listdir(person_mask_dir):
        if not fname.endswith("_mask.png"):
            continue

        base = fname.replace("_mask.png", "")

        mask_path = os.path.join(person_mask_dir, fname)
        pose_path = os.path.join(pose_dir, f"{base}_pose.npy")

        if not os.path.exists(pose_path):
            print(f"[WARN] Missing pose for {base}")
            continue

        mask = load_image_cv2(mask_path)[:, :, 0] / 255.0
        mask_t = torch.tensor(mask, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)

        # Pick the "body" texture
        tex_file = None
        for t in os.listdir(textures_dir):
            if t.startswith(base) and "body" in t:
                tex_file = t
                break

        if tex_file is None:
            print(f"[WARN] No body texture for {base}")
            continue

        tex = load_image_cv2(os.path.join(textures_dir, tex_file))
        tex = cv2.resize(tex, (image_size, image_size))

        tex_t = torch.tensor(tex / 255.0, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0).to(device)

        # Load keypoints
        kp = np.load(pose_path)  # (17, 2)

        # Source control points (canonical)
        src = torch.tensor([[
            [256, 256],
            [768, 256],
            [512, 900],
        ]], dtype=torch.float32).to(device)

        # Destination from YOLO keypoints
        dst = torch.tensor([[
            kp[6],   # right shoulder
            kp[5],   # left shoulder
            kp[11],  # mid hip
        ]], dtype=torch.float32).to(device)

        warped = multi_stage_warp(tex_t, src, dst, out_size=(image_size, image_size))

        warped_img = warped[0].permute(1, 2, 0).cpu().numpy() * 255
        warped_img = warped_img.astype(np.uint8)

        out_path = os.path.join(out_dir, f"{base}_warp.png")
        save_image_cv2(out_path, warped_img)

    print(f"[OK] Saree warp done → {out_dir}")
