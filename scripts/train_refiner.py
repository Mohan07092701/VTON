# scripts/train_refiner.py

import os
import cv2
import torch
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from models.refiner import SareeRefiner
from models.losses import CombinedLoss
import numpy as np


class SareeDataset(Dataset):
    def __init__(self, img_dir, tgt_dir):
        self.imgs = sorted(os.listdir(img_dir))
        self.img_dir = img_dir
        self.tgt_dir = tgt_dir

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, idx):
        fname = self.imgs[idx]

        img = cv2.imread(os.path.join(self.img_dir, fname))[:, :, ::-1] / 255.0
        tgt = cv2.imread(os.path.join(self.tgt_dir, fname))[:, :, ::-1] / 255.0

        img = torch.tensor(img, dtype=torch.float32).permute(2, 0, 1)
        tgt = torch.tensor(tgt, dtype=torch.float32).permute(2, 0, 1)

        style_vec = torch.randn(256)

        return img, tgt, style_vec


def train_refiner(data_dir, ckpt_dir, cfg):
    os.makedirs(ckpt_dir, exist_ok=True)

    img_dir = os.path.join(data_dir, "images")
    tgt_dir = os.path.join(data_dir, "targets")

    dataset = SareeDataset(img_dir, tgt_dir)
    loader = DataLoader(
        dataset,
        batch_size=cfg["train"]["batch_size"],
        shuffle=True,
        num_workers=4,
        pin_memory=True,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = SareeRefiner().to(device)
    optimizer = optim.Adam(model.parameters(), lr=cfg["train"]["lr"])
    loss_fn = CombinedLoss()

    scaler = torch.cuda.amp.GradScaler()

    print("[INFO] Training started…")
    for epoch in range(cfg["train"]["epochs"]):
        for img, tgt, style in loader:
            img = img.to(device)
            tgt = tgt.to(device)
            style = style.to(device)

            with torch.cuda.amp.autocast():
                pred = model(img, img, style)
                loss = loss_fn(pred, tgt)

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        ckpt_path = os.path.join(ckpt_dir, f"epoch_{epoch+1}.pth")
        torch.save(model.state_dict(), ckpt_path)
        print(f"[INFO] Saved checkpoint: {ckpt_path}")

    print("[DONE] Training finished!")


if __name__ == "__main__":
    import argparse, yaml
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, "r"))

    train_refiner(
        data_dir=cfg["paths"]["dataset_out"],
        ckpt_dir=cfg["paths"]["checkpoints"],
        cfg=cfg,
    )
