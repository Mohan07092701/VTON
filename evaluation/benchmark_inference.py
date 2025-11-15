# evaluation/benchmark_inference.py
import time
from infer import infer


def benchmark(saree, label, person, ckpt):
    start = time.time()
    for _ in range(5):
        infer(saree, label, person, ckpt)
    end = time.time()

    avg = (end - start) / 5
    fps = 1 / avg

    return {"avg_latency": avg, "fps": fps}
