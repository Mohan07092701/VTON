# scripts/build_training_dataset.py

import os
import shutil

def build_training_dataset(coarse_dir, target_dir, out_dir):
    """
    Builds final training dataset:
    coarse drapes → input
    synthetic targets → ground truth
    """

    img_out = os.path.join(out_dir, "images")
    tgt_out = os.path.join(out_dir, "targets")

    os.makedirs(img_out, exist_ok=True)
    os.makedirs(tgt_out, exist_ok=True)

    for fname in os.listdir(coarse_dir):
        if not fname.endswith("_coarse.png"):
            continue

        base = fname.replace("_coarse.png", "")
        coarse = os.path.join(coarse_dir, fname)
        target = os.path.join(target_dir, base + "_target.png")

        if not os.path.exists(target):
            print(f"[WARN] Missing target for {base}")
            continue

        shutil.copy(coarse, os.path.join(img_out, fname.replace("_coarse", "")))
        shutil.copy(target, os.path.join(tgt_out, fname.replace("_coarse", "")))

    print(f"[OK] Dataset built → {out_dir}")


if __name__ == "__main__":
    import argparse, yaml

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, "r"))

    build_training_dataset(
        coarse_dir=cfg["paths"]["coarse_out"],
        target_dir=cfg["paths"]["targets_out"],
        out_dir=cfg["paths"]["dataset_out"],
    )
