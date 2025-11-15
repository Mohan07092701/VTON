# infer.py
import cv2
import torch
import numpy as np
from utils.tps import apply_tps
from models.refiner import SareeRefiner
from scripts.person_segmentation_yolo import segment_person
from scripts.pose_estimation_yolo import get_pose
from scripts.generate_occlusion_mask import get_occlusion_mask
from scripts.extract_saree_textures import extract_texture


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def infer(saree_img, saree_label, person_img, ckpt_path):
    # ----------------------------------
    # 1. Load person
    # ----------------------------------
    person = cv2.imread(person_img)
    H, W = 1024, 1024
    person = cv2.resize(person, (W, H))

    # ----------------------------------
    # 2. Extract saree texture
    # ----------------------------------
    texture = extract_texture(saree_img, saree_label)
    texture = cv2.resize(texture, (W, H))

    # ----------------------------------
    # 3. Person segmentation (YOLOv11-Seg)
    # ----------------------------------
    seg_mask = segment_person(person_img)
    seg_mask = cv2.resize(seg_mask, (W, H))

    # ----------------------------------
    # 4. Pose estimation (YOLOv11-Pose)
    # ----------------------------------
    pose = get_pose(person_img)

    # ----------------------------------
    # 5. Occlusion mask
    # ----------------------------------
    occ_mask = get_occlusion_mask(seg_mask, pose)

    # ----------------------------------
    # 6. TPS Warp texture onto person
    # ----------------------------------
    warped = apply_tps(texture, pose, seg_mask)

    # ----------------------------------
    # 7. Coarse composite
    # ----------------------------------
    coarse = warped.copy()
    coarse[occ_mask > 0] = person[occ_mask > 0]

    # ----------------------------------
    # 8. Refinement Model
    # ----------------------------------
    model = SareeRefiner().to(DEVICE)
    model.load_state_dict(torch.load(ckpt_path))
    model.eval()

    inp_person = torch.tensor(person / 255.0).float().permute(2, 0, 1).unsqueeze(0).to(DEVICE)
    inp_coarse = torch.tensor(coarse / 255.0).float().permute(2, 0, 1).unsqueeze(0).to(DEVICE)
    style_vec = torch.randn(1, 256).to(DEVICE)

    with torch.no_grad():
        out = model(inp_coarse, inp_person, style_vec)[0]

    out = (out.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)

    return out


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--saree", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--person", required=True)
    ap.add_argument("--ckpt", required=True)

    args = ap.parse_args()

    result = infer(args.saree, args.label, args.person, args.ckpt)
    cv2.imwrite("output.png", result)
    print("Saved -> output.png")
