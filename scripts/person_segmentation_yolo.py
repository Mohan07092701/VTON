# scripts/person_segmentation_yolo.py
import os
import numpy as np
import cv2
import torch
from ultralytics import YOLO
from utils.image_ops import load_image_cv2, save_image_cv2, resize_pad_1024

def person_segmentation_yolo(person_dir, yolo_seg_weights, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = YOLO(yolo_seg_weights).to(device)

    for fname in os.listdir(person_dir):
        if not fname.lower().endswith((".png", ".jpg", ".jpeg")):
            continue

        img_path = os.path.join(person_dir, fname)
        img = load_image_cv2(img_path)
        img_resized = resize_pad_1024(img)

        results = model.predict(img_resized, imgsz=1024, device=device, half=True)
        masks = results[0].masks

        if masks is None:
            print(f"[WARN] No segmentation for: {fname}")
            continue

        # Assume highest confidence mask = person mask
        person_mask = masks.data[0].cpu().numpy()

        save_path = os.path.join(out_dir, f"{os.path.splitext(fname)[0]}_mask.png")
        save_image_cv2(save_path, np.stack([person_mask]*3, axis=-1))

    print(f"[OK] Person segmentation saved → {out_dir}")
