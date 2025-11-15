import os
import yaml
import time

from scripts.extract_saree_textures import extract_saree_textures
from scripts.person_segmentation_yolo import run_person_segmentation
from scripts.generate_occlusion_mask import generate_occlusion_mask
from scripts.pose_estimation_yolo import run_pose_estimation
from scripts.warp_saree_tps import warp_saree_tps
from scripts.generate_coarse_drape import generate_coarse_drape
from scripts.generate_synthetic_targets import generate_synthetic_targets
from scripts.build_training_dataset import build_training_dataset
from scripts.train_refiner import train_refiner

print("\n====================================")
print("🚀 SAREE VTON HYBRID — FULL PIPELINE")
print("====================================\n")

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def run_pipeline(cfg):

    # ------------------------
    # PATHS
    # ------------------------
    saree_dir     = cfg["paths"]["saree_images"]
    person_dir    = cfg["paths"]["person_images"]

    tex_dir       = cfg["paths"]["textures_out"]
    seg_dir       = cfg["paths"]["person_seg_out"]
    occ_dir       = cfg["paths"]["occlusion_out"]
    pose_dir      = cfg["paths"]["pose_out"]
    warp_dir      = cfg["paths"]["warp_out"]
    coarse_dir    = cfg["paths"]["coarse_out"]
    targets_dir   = cfg["paths"]["targets_out"]
    dataset_dir   = cfg["paths"]["dataset_out"]
    ckpt_dir      = cfg["paths"]["ckpt_dir"]

    # Ensure directories exist
    for d in [
        tex_dir, seg_dir, occ_dir, pose_dir, warp_dir,
        coarse_dir, targets_dir, dataset_dir, ckpt_dir
    ]:
        ensure_dir(d)

    # =================================================================
    # STEP 1 — Extract Saree Textures (YOLO-Labeled Borders/Body/Pallu)
    # =================================================================
    print("\n============================")
    print("🧵 STEP 1 — Extract Textures")
    print("============================")
    extract_saree_textures(
        saree_dir=saree_dir,
        out_dir=tex_dir
    )

    # ============================================================
    # STEP 2 — Person Segmentation Using YOLOv11-Seg
    # ============================================================
    print("\n==========================================")
    print("🧍 STEP 2 — YOLOv11 Person Segmentation")
    print("==========================================")
    run_person_segmentation(
        person_dir=person_dir,
        out_dir=seg_dir
    )

    # ============================================================
    # STEP 3 — Generate Occlusion Mask
    # ============================================================
    print("\n================================")
    print("🟣 STEP 3 — Occlusion Mask")
    print("================================")
    generate_occlusion_mask(
        person_images=person_dir,
        person_masks=seg_dir,
        out_dir=occ_dir
    )

    # ============================================================
    # STEP 4 — Pose Estimation Using YOLOv11-Pose
    # ============================================================
    print("\n========================================")
    print("📐 STEP 4 — YOLOv11 Pose Estimation")
    print("========================================")
    run_pose_estimation(
        person_dir=person_dir,
        out_dir=pose_dir
    )

    # ============================================================
    # STEP 5 — Warp Saree Textures to Person Geometry (TPS)
    # ============================================================
    print("\n==============================================")
    print("🌀 STEP 5 — TPS Warp Saree Onto Person")
    print("==============================================")
    warp_saree_tps(
        textures_dir=tex_dir,
        seg_dir=seg_dir,
        pose_dir=pose_dir,
        occ_dir=occ_dir,
        out_dir=warp_dir,
        image_size=cfg["train"]["image_size"]
    )

    # ============================================================
    # STEP 6 — Generate Coarse Drape
    # ============================================================
    print("\n====================================")
    print("🎨 STEP 6 — Generate Coarse Drape")
    print("====================================")
    generate_coarse_drape(
        warp_dir=warp_dir,
        out_dir=coarse_dir
    )

    # ============================================================
    # STEP 7 — Generate Synthetic Targets
    # ============================================================
    print("\n=========================================")
    print("✨ STEP 7 — Generate Synthetic Targets")
    print("=========================================")
    generate_synthetic_targets(
        coarse_dir=coarse_dir,
        out_dir=targets_dir
    )

    # ============================================================
    # STEP 8 — Build Training Dataset (Images + Targets)
    # ============================================================
    print("\n===============================================")
    print("📦 STEP 8 — Build Training Dataset")
    print("===============================================")
    build_training_dataset(
        coarse_dir=coarse_dir,
        target_dir=targets_dir,
        out_dir=dataset_dir
    )

    # ============================================================
    # STEP 9 — Train Final Refiner Model
    # ============================================================
    print("\n===============================================")
    print("🧪 STEP 9 — Train Refiner Model")
    print("===============================================")
    train_refiner(
        dataset_dir=dataset_dir,
        ckpt_dir=ckpt_dir,
        cfg=cfg
    )

    print("\n===============================================")
    print("🎉 PIPELINE COMPLETE — ALL STEPS FINISHED")
    print("===============================================\n")


if __name__ == "__main__":

    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="Path to config.yaml")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, "r"))

    start = time.time()
    run_pipeline(cfg)
    end = time.time()

    print(f"\n⏳ Total Execution Time: {round((end - start) / 60, 2)} minutes\n")
