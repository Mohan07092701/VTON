# scripts/extract_saree_textures.py
import os
import cv2
import torch
import numpy as np
from ultralytics import YOLO
from utils.image_ops import load_image_cv2, save_image_cv2, resize_pad_1024

LABEL_MAP = {
    0: "border_left",
    1: "border_right",
    2: "body",
    3: "pallu"
}

def extract_saree_textures(saree_dir, yolo_weights, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = YOLO(yolo_weights).to(device)

    for fname in os.listdir(saree_dir):
        if not fname.lower().endswith((".png", ".jpg", ".jpeg")):
            continue

        img_path = os.path.join(saree_dir, fname)
        img = load_image_cv2(img_path)
        img_resized = resize_pad_1024(img)

        results = model.predict(img_resized, imgsz=1024, device=device, half=True)

        if len(results) == 0:
            continue

        detections = results[0].boxes

        for i, box in enumerate(detections):
            cls = int(box.cls.cpu().numpy())
            label = LABEL_MAP.get(cls, f"class_{cls}")

            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)

            crop = img_resized[y1:y2, x1:x2]
            out_path = os.path.join(out_dir, f"{os.path.splitext(fname)[0]}_{label}.png")

            save_image_cv2(out_path, crop)

    print(f"[OK] Saree textures extracted → {out_dir}")
