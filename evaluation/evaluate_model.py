# evaluation/evaluate_model.py
import os
import torch
import cv2
from infer import infer
from metrics import psnr, ssim, LPIPS_Scorer


def evaluate(dataset_dir, ckpt_path):
    lpips_fn = LPIPS_Scorer()

    total_psnr, total_ssim, total_lpips = 0, 0, 0
    count = 0

    for fname in os.listdir(os.path.join(dataset_dir, "persons")):
        person = os.path.join(dataset_dir, "persons", fname)
        saree = os.path.join(dataset_dir, "sarees", fname.replace(".jpg", ".png"))
        label = os.path.join(dataset_dir, "labels", fname.replace(".jpg", ".txt"))
        gt = os.path.join(dataset_dir, "targets", fname)

        if not (os.path.exists(saree) and os.path.exists(label) and os.path.exists(gt)):
            continue

        pred = infer(saree, label, person, ckpt_path)

        pred_t = torch.tensor(pred / 255.0).permute(2,0,1).unsqueeze(0).cuda()
        gt_img = cv2.imread(gt)[:, :, ::-1] / 255.0
        gt_t = torch.tensor(gt_img).permute(2,0,1).unsqueeze(0).cuda()

        total_psnr += psnr(pred_t, gt_t)
        total_ssim += ssim(pred_t, gt_t)
        total_lpips += lpips_fn(pred_t, gt_t)

        count += 1

    return {
        "psnr": total_psnr / count,
        "ssim": total_ssim / count,
        "lpips": total_lpips / count
    }


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt", required=True)
    args = ap.parse_args()

    scores = evaluate(args.data, args.ckpt)
    print(scores)
