"""
infer_trt.py
Production-ready TensorRT inference for Saree VTON Hybrid Refiner
Author: ChatGPT
"""

import os
import cv2
import numpy as np
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit


# ============================================================
# 1. TensorRT Engine Loader
# ============================================================

class TRTRefiner:
    def __init__(self, engine_path):

        if not os.path.exists(engine_path):
            raise FileNotFoundError(f"TensorRT engine not found: {engine_path}")

        print(f"🔄 Loading TensorRT engine: {engine_path}")

        TRT_LOGGER = trt.Logger(trt.Logger.ERROR)
        runtime = trt.Runtime(TRT_LOGGER)

        with open(engine_path, "rb") as f:
            self.engine = runtime.deserialize_cuda_engine(f.read())

        self.context = self.engine.create_execution_context()

        # binding indices
        self.input_idx_coarse = self.engine.get_binding_index("coarse")
        self.input_idx_person = self.engine.get_binding_index("person")
        self.input_idx_style = self.engine.get_binding_index("style")
        self.output_idx = self.engine.get_binding_index("output")

        # allocate buffers
        self.allocate_buffers()

        print("✅ TensorRT engine ready for inference")

    # ------------------------------------------------------------
    # Allocate GPU buffers for inference
    # ------------------------------------------------------------
    def allocate_buffers(self):
        self.bindings = [None] * self.engine.num_bindings

        # input shapes (batch1, channels, H, W)
        self.c_shape = (1, 3, 1024, 1024)
        self.p_shape = (1, 3, 1024, 1024)
        self.s_shape = (1, 256)

        self.o_shape = (1, 3, 1024, 1024)

        # allocate device memory
        self.c_host = np.empty(self.c_shape, dtype=np.float32)
        self.c_device = cuda.mem_alloc(self.c_host.nbytes)

        self.p_host = np.empty(self.p_shape, dtype=np.float32)
        self.p_device = cuda.mem_alloc(self.p_host.nbytes)

        self.s_host = np.empty(self.s_shape, dtype=np.float32)
        self.s_device = cuda.mem_alloc(self.s_host.nbytes)

        self.o_host = np.empty(self.o_shape, dtype=np.float32)
        self.o_device = cuda.mem_alloc(self.o_host.nbytes)

        # binding map
        self.bindings[self.input_idx_coarse] = int(self.c_device)
        self.bindings[self.input_idx_person] = int(self.p_device)
        self.bindings[self.input_idx_style]  = int(self.s_device)
        self.bindings[self.output_idx]       = int(self.o_device)


    # ============================================================
    # 2. Inference Function
    # ============================================================
    def infer(self, coarse_img, person_img, style_vec):
        """
        coarse_img, person_img -> numpy arrays (H,W,3) RGB
        style_vec -> numpy array (256,)
        Output: refined image numpy array (1024,1024,3)
        """

        # ------------------------ preprocess --------------------
        coarse = cv2.resize(coarse_img, (1024, 1024)).astype(np.float32) / 255
        person = cv2.resize(person_img, (1024, 1024)).astype(np.float32) / 255

        coarse = coarse.transpose(2,0,1)[None, ...]
        person = person.transpose(2,0,1)[None, ...]

        style_vec = style_vec.astype(np.float32)[None, ...]

        # copy to GPU
        cuda.memcpy_htod(self.c_device, coarse)
        cuda.memcpy_htod(self.p_device, person)
        cuda.memcpy_htod(self.s_device, style_vec)

        # ---------------- run TensorRT engine -------------------
        self.context.execute_v2(self.bindings)

        # copy back result
        cuda.memcpy_dtoh(self.o_host, self.o_device)

        out = self.o_host[0].transpose(1,2,0)
        out = np.clip(out * 255, 0, 255).astype(np.uint8)

        return out



# ============================================================
# 3. Standalone CLI inference example
# ============================================================
def load_style_vector():
    """Returns a random style vector (can replace with encoder output)."""
    return np.random.randn(256).astype(np.float32)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True, help="Path to TensorRT engine")
    ap.add_argument("--coarse", required=True, help="Coarse drape image")
    ap.add_argument("--person", required=True, help="Person image")
    ap.add_argument("--out", default="refined_output.png", help="Output path")
    args = ap.parse_args()

    # Load images
    coarse = cv2.imread(args.coarse)[:, :, ::1]
    person = cv2.imread(args.person)[:, :, ::1]

    # Load engine
    model = TRTRefiner(args.engine)

    # Inference
    output = model.infer(
        coarse_img=coarse,
        person_img=person,
        style_vec = load_style_vector()
    )

    cv2.imwrite(args.out, output)
    print("✅ Saved:", args.out)
