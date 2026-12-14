"""Faqat model forward (ultralytics pre/post-processing'siz): PyTorch FP16 vs ONNX Runtime CUDA FP16.

GPU "shifti" (ceiling)ni ko'rsatadi: Python/ultralytics overhead'siz qancha kadr/s mumkin.
Kirish: 384x640 (720p kadr 640 ga letterbox qilinganda shu o'lcham chiqadi).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch


def bench(fn, warm=30, iters=300):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / iters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = {"model": a.name, "input": [3, 384, 640], "results": []}

    from ultralytics import YOLO
    m = YOLO(f"{a.name}.pt").model.cuda().half().eval()
    m.fuse() if hasattr(m, "fuse") else None
    for b in (1, 14):
        x = torch.rand(b, 3, 384, 640, device="cuda", dtype=torch.float16)
        with torch.inference_mode():
            dt = bench(lambda: m(x), iters=300 if b == 1 else 60)
        out["results"].append({"backend": "pytorch_fp16_cuda", "batch": b, "ms_per_batch": dt * 1e3,
                               "ms_per_frame": dt * 1e3 / b, "fps": b / dt})
        print(out["results"][-1])
    torch.cuda.empty_cache()

    import onnxruntime as ort
    for b, path in ((1, f"{a.name}.onnx"), (14, f"b14/{a.name}.onnx")):
        s = ort.InferenceSession(path, providers=["CUDAExecutionProvider"])
        assert s.get_providers()[0] == "CUDAExecutionProvider", s.get_providers()
        inp = s.get_inputs()[0].name
        x = np.random.rand(b, 3, 384, 640).astype(np.float16)
        dt = bench(lambda: s.run(None, {inp: x}), iters=300 if b == 1 else 60)
        out["results"].append({"backend": "onnxruntime_cuda_fp16 (host->device nusxa bilan)", "batch": b,
                               "ms_per_batch": dt * 1e3, "ms_per_frame": dt * 1e3 / b, "fps": b / dt,
                               "providers": s.get_providers()})
        print(out["results"][-1])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
