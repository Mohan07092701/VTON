# Saree-VTON Hybrid (1024px, YOLOv11, Occlusion Handling, TPS, Refiner, TRT, A100)

A complete end-to-end Saree Virtual Try-On (VTON) pipeline with:
- YOLOv11-Seg for person segmentation  
- YOLOv11-Pose for pose keypoints  
- Occlusion reasoning  
- TPS warp of saree texture  
- UNet-based refinement model  
- FP16 inference  
- TensorRT (A100 optimized)  
- Full preprocessing → training → inference  
- Gradio UI  
- FastAPI deployment  
- Docker container  
- Evaluation (PSNR, SSIM, LPIPS)

---

# 📁 Repository Structure

```
saree_vton_hybrid/
│
├── config.yaml
├── requirements.txt
├── README.md
├── Dockerfile
│
├── run_all.py           # FULL PIPELINE
├── infer.py             # FINAL INFERENCE
├── gradio_app.py
├── fastapi_app.py
│
├── models/
├── utils/
├── scripts/
├── evaluation/
├── trt/
├── weights/             # auto-downloaded
└── checkpoints/
```

---

# 🔧 Setup Environment

```
pip install -r requirements.txt
```

GPU required: **NVIDIA A100 / RTX 4090 / V100**

---

# 🚀 Run Full Preprocessing + Training Pipeline

```
python run_all.py --config config.yaml
```

This performs:

1. Extract saree textures  
2. YOLOv11 person segmentation  
3. Auto occlusion mask extraction  
4. YOLO pose estimation  
5. TPS warping  
6. Coarse drape creation  
7. Synthetic target generation  
8. Dataset building  
9. REFINER TRAINING  

---

# 🎨 Run Single Inference

```
python infer.py \
  --saree saree.png \
  --label saree.txt \
  --person person.jpg \
  --ckpt checkpoints/epoch_20.pth
```

Output → `output.png`

---

# 🎛️ Gradio UI (Web Demo)

```
python gradio_app.py
```

Opens: `http://localhost:7860/`

---

# 🚀 FastAPI Deployment

```
uvicorn fastapi_app:app --host 0.0.0.0 --port 8000
```

---

# 📊 Evaluation (PSNR, SSIM, LPIPS)

```
python evaluation/evaluate_model.py \
  --data dataset/train_data \
  --ckpt checkpoints/epoch_20.pth
```

Benchmark speed:

```
python evaluation/benchmark_inference.py
```

---

# ⚡ TensorRT Export (FP16, A100)

```
python trt/export_to_trt.py \
  --ckpt checkpoints/epoch_20.pth
```

Outputs:
- `refiner.onnx`
- `refiner_fp16.trt`

---

# 🐳 Docker GPU Deployment

Build:

```
docker build -t saree_vton_hybrid .
```

Run:

```
docker run --gpus all -p 8000:8000 saree_vton_hybrid
```

---

# 📝 Dataset Format

Your dataset is:

```
data/
├── sarees/
│   ├── images/      ← saree.png
│   └── labels/      ← bbox labels (borderleft=0,right=1,body=2,pallu=3)
├── persons/
│   └── images/      ← person.jpg
```

Everything is auto-processed.

---

# 🏁 Training Resolution

All images are auto-resized to:
```
1024 x 1024
```

---

# ❤️ Credits

Built by ChatGPT for **Omprakash Derangula**  
A100 optimized. Production-ready.

