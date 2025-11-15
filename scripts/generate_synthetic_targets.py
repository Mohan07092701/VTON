# scripts/generate_synthetic_targets.py
import os
import cv2
import numpy as np
from utils.image_ops import load_image_cv2, save_image_cv2

def generate_synthetic_targets(coarse_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    for fname in os.listdir(coarse_dir):
        if not fname.endswith("_coarse.png"):
            continue

        img = load_image_cv2(os.path.join(coarse_dir, fname))

        refined = cv2.bilateralFilter(img, 9, 75, 75)
        refined = cv2.edgePreservingFilter(refined, flags=1, sigma_s=60, sigma_r=0.4)

        save_image_cv2(os.path.join(out_dir, fname.replace("_coarse", "_target")), refined)

    print(f"[OK] Synthetic targets saved → {out_dir}")
