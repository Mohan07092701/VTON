# scripts/generate_coarse_drape.py
import os
import cv2
import numpy as np
from utils.image_ops import save_image_cv2, load_image_cv2

def generate_coarse_drape(warp_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    for fname in os.listdir(warp_dir):
        if not fname.endswith("_warp.png"):
            continue

        img = load_image_cv2(os.path.join(warp_dir, fname))
        base = np.full_like(img, 180)

        coarse = cv2.addWeighted(img, 0.85, base, 0.15, 0)

        save_image_cv2(os.path.join(out_dir, fname.replace("_warp", "_coarse")), coarse)

    print(f"[OK] Coarse drape saved → {out_dir}")
