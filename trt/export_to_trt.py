# trt/export_to_trt.py
import os
import argparse
import torch
import numpy as np
import onnx
import onnxruntime as ort

from models.refiner import SareeRefiner
import tensorrt as trt

os.makedirs("trt", exist_ok=True)

# -----------------------------
# 1. Load PyTorch model
# -----------------------------
def load_pytorch_model(ckpt_path):
    model = SareeRefiner()
    state = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    return model


# -----------------------------
# 2. Export ONNX
# -----------------------------
def export_onnx(model, onnx_path):
    print("🔄 Exporting ONNX...")

    dummy_coarse = torch.randn(1, 3, 1024, 1024)
    dummy_person = torch.randn(1, 3, 1024, 1024)
    dummy_style = torch.randn(1, 256)

    torch.onnx.export(
        model,
        (dummy_coarse, dummy_person, dummy_style),
        onnx_path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["coarse", "person", "style"],
        output_names=["output"],
        dynamic_axes={
            "coarse": {0: "batch"},
            "person": {0: "batch"},
            "style": {0: "batch"},
            "output": {0: "batch"},
        }
    )

    print(f"✅ ONNX saved at: {onnx_path}")

    # Validate
    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)
    print("✅ ONNX model is valid!")


# -----------------------------
# 3. Convert ONNX → TensorRT
# -----------------------------
def build_trt_engine(onnx_path, engine_path):
    print("⚡ Building TensorRT engine (FP16)...")

    TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(TRT_LOGGER)

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 3 * (1 << 30))   # 3GB
    config.set_flag(trt.BuilderFlag.FP16)

    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )

    parser = trt.OnnxParser(network, TRT_LOGGER)
    
    with open(onnx_path, "rb") as model_file:
        if not parser.parse(model_file.read()):
            print("❌ ONNX parsing failed:")
            for i in range(parser.num_errors):
                print(parser.get_error(i))
            return

    engine = builder.build_engine(network, config)
    if engine is None:
        print("❌ Failed to build TensorRT engine.")
        return
    
    with open(engine_path, "wb") as f:
        f.write(engine.serialize())

    print(f"🚀 TensorRT engine saved at: {engine_path}")


# -----------------------------
# 4. Sanity Test Inference
# -----------------------------
def test_trt(engine_path):
    print("🧪 Testing TensorRT engine...")

    import pycuda.driver as cuda
    import pycuda.autoinit

    TRT_LOGGER = trt.Logger(trt.Logger.ERROR)
    runtime = trt.Runtime(TRT_LOGGER)

    with open(engine_path, "rb") as f:
        engine = runtime.deserialize_cuda_engine(f.read())

    context = engine.create_execution_context()

    # Allocate buffers
    def allocate(shape):
        size = np.prod(shape)
        host = np.random.randn(*shape).astype(np.float32)
        device = cuda.mem_alloc(host.nbytes)
        cuda.memcpy_htod(device, host)
        return host, device

    coarse_h, coarse_d = allocate((1, 3, 1024, 1024))
    person_h, person_d = allocate((1, 3, 1024, 1024))
    style_h, style_d = allocate((1, 256))

    output_h = np.empty((1, 3, 1024, 1024), dtype=np.float32)
    output_d = cuda.mem_alloc(output_h.nbytes)

    bindings = [int(coarse_d), int(person_d), int(style_d), int(output_d)]

    context.execute_v2(bindings)

    cuda.memcpy_dtoh(output_h, output_d)

    print("✅ TensorRT inference OK")
    print("Output mean:", output_h.mean())


# -----------------------------
# ENTRYPOINT
# -----------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--onnx", type=str, default="trt/refiner.onnx")
    ap.add_argument("--engine", type=str, default="trt/refiner_fp16.engine")
    args = ap.parse_args()

    model = load_pytorch_model(args.ckpt)

    export_onnx(model, args.onnx)

    build_trt_engine(args.onnx, args.engine)

    test_trt(args.engine)
