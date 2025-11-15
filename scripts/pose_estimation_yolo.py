# scripts/pose_estimation_yolo.py
import os
import torch
import numpy as np
from ultralytics import YOLO
from utils.image_ops import load_image_cv2, resize_pad_1024

def pose_estimation_yolo(person_dir, yolo_pose_weights, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = YOLO(yolo_pose_weights).to(device)

    for fname in os.listdir(person_dir):
        if not fname.lower().endswith((".png", ".jpg", ".jpeg")):
            continue

        img = resize_pad_1024(load_image_cv2(os.path.join(person_dir, fname)))

        results = model.predict(img, imgsz=1024, device=device, half=True)
        keypoints = results[0].keypoints

        if keypoints is None:
            print(f"[WARN] No pose found → {fname}")
            continue

        kp = keypoints.data[0].cpu().numpy()[:, :2]  # 17x2

        np.save(os.path.join(out_dir, f"{fname[:-4]}_pose.npy"), kp)

    print(f"[OK] Pose estimation saved → {out_dir}")
