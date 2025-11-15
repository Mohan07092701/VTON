# utils/image_ops.py
import cv2
import numpy as np
import torch

TARGET_SIZE = 1024  # global required resolution


def load_image_cv2(path):
    """Loads an image (RGB, float32)."""
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"[ERROR] Could not read image: {path}")

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img.astype(np.float32) / 255.0


def save_image_cv2(path, img):
    """Saves an RGB float32 image."""
    img = (img * 255).clip(0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    cv2.imwrite(path, bgr)


def resize_pad_1024(img):
    """
    Resizes keeping aspect ratio, pads to 1024x1024.
    Always returns RGB float32 image.
    """
    h, w = img.shape[:2]
    scale = TARGET_SIZE / max(h, w)

    nh, nw = int(h * scale), int(w * scale)
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((TARGET_SIZE, TARGET_SIZE, 3), dtype=np.float32)

    top = (TARGET_SIZE - nh) // 2
    left = (TARGET_SIZE - nw) // 2

    canvas[top:top + nh, left:left + nw] = resized

    return canvas
