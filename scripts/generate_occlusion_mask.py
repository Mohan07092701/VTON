# scripts/generate_occlusion_mask.py
import os
import torch
import numpy as np
from ultralytics import YOLO
from utils.image_ops import load_image_cv2, save_image_cv2, resize_pad_1024

OCCLUSION_CLASSES = {
    0: "hand",
    1: "hair",
    2: "bag",
    3: "child",
    4: "misc"
}

def generate_occlusion_mask(person_dir, yolo_occ_weights, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = YOLO(yolo_occ_weights).to(device)

    for fname in os.listdir(person_dir):
        if not fname.lower().endswith((".png", ".jpg", ".jpeg")):
            continue

        img = resize_pad_1024(load_image_cv2(os.path.join(person_dir, fname)))

        results = model.predict(img, imgsz=1024, device=device, half=True)
        masks = results[0].masks

        if masks is None:
            occ_mask = np.zeros((1024, 1024, 3), dtype=np.float32)
        else:
            combined = np.zeros((1024, 1024), dtype=np.float32)
            for m in masks.data:
                combined = np.maximum(combined, m.cpu().numpy())
            occ_mask = np.stack([combined]*3, axis=-1)

        save_image_cv2(os.path.join(out_dir, f"{fname[:-4]}_occ.png"), occ_mask)

    print(f"[OK] Occlusion masks saved → {out_dir}")
