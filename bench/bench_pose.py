"""RTX 3050 uchun YOLO-pose benchmark (Havas PoC, 1-bosqich).

Foydalanish:
  python bench_pose.py --video <720p video> --model yolo26n-pose.pt --batch 1 4 8 --out results.json

O'lchanadi:
  * end-to-end (preprocess + inference + postprocess) ms/kadr, ultralytics predict() orqali
  * ultralytics ichki speed dict (preprocess / inference / postprocess ms)
  * torch.cuda.max_memory_allocated / max_memory_reserved
  * tracking (BoT-SORT, batch 1, persist=True) ms/kadr
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO


def load_frames(video, n, size=(1280, 720)):
    cap = cv2.VideoCapture(str(video))
    frames = []
    while len(frames) < n:
        ok, f = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, f = cap.read()
            if not ok:
                break
        frames.append(cv2.resize(f, size))
    cap.release()
    return frames


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def bench_predict(model, frames, batch, imgsz, half, device, warmup=10, iters=60):
    # warmup
    for i in range(warmup):
        chunk = [frames[(i * batch + k) % len(frames)] for k in range(batch)]
        model.predict(chunk, imgsz=imgsz, quantize=(16 if half else None), device=device, verbose=False, batch=batch)
    torch.cuda.reset_peak_memory_stats()
    sp = {"preprocess": [], "inference": [], "postprocess": []}
    n_det = 0
    sync()
    t0 = time.perf_counter()
    for i in range(iters):
        chunk = [frames[(i * batch + k) % len(frames)] for k in range(batch)]
        res = model.predict(chunk, imgsz=imgsz, quantize=(16 if half else None), device=device, verbose=False, batch=batch)
        for r in res:
            n_det += len(r.boxes)
        for k in sp:
            sp[k].append(res[0].speed[k])
    sync()
    dt = time.perf_counter() - t0
    nfr = iters * batch
    return {
        "batch": batch,
        "frames": nfr,
        "e2e_ms_per_frame": 1000 * dt / nfr,
        "e2e_fps": nfr / dt,
        "speed_ms_per_image_median": {k: float(np.median(v)) for k, v in sp.items()},
        "mean_dets_per_frame": n_det / nfr,
        "max_mem_alloc_MB": torch.cuda.max_memory_allocated() / 2**20,
        "max_mem_reserved_MB": torch.cuda.max_memory_reserved() / 2**20,
    }


def bench_track(model_path, frames, imgsz, half, device, tracker="botsort.yaml", iters=150, warmup=10):
    model = YOLO(model_path, task="pose")
    for i in range(warmup):
        model.track(frames[i % len(frames)], persist=True, tracker=tracker, imgsz=imgsz, quantize=(16 if half else None),
                    device=device, verbose=False)
    sp = {"preprocess": [], "inference": [], "postprocess": []}
    sync()
    t0 = time.perf_counter()
    ids = set()
    for i in range(iters):
        r = model.track(frames[(warmup + i) % len(frames)], persist=True, tracker=tracker, imgsz=imgsz,
                        quantize=(16 if half else None), device=device, verbose=False)[0]
        if r.boxes.id is not None:
            ids.update(r.boxes.id.int().tolist())
        for k in sp:
            sp[k].append(r.speed[k])
    sync()
    dt = time.perf_counter() - t0
    return {
        "tracker": tracker,
        "frames": iters,
        "e2e_ms_per_frame": 1000 * dt / iters,
        "e2e_fps": iters / dt,
        "speed_ms_median": {k: float(np.median(v)) for k, v in sp.items()},
        "unique_ids": len(ids),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--batch", type=int, nargs="+", default=[1])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--track", action="store_true")
    ap.add_argument("--tracker", default="botsort.yaml")
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    half = not a.fp32
    device = 0
    frames = load_frames(a.video, 240)
    print(f"frames loaded: {len(frames)} shape={frames[0].shape}")
    out = {"model": a.model, "imgsz": a.imgsz, "half": half, "gpu": torch.cuda.get_device_name(0),
           "torch": torch.__version__, "predict": [], "track": None}
    model = YOLO(a.model, task="pose")
    for b in a.batch:
        try:
            r = bench_predict(model, frames, b, a.imgsz, half, device, iters=max(10, a.iters // b * 1))
            r["autobackend_fp16"] = bool(getattr(model.predictor.model, "fp16", None))
            r["device"] = str(model.predictor.device)
            print(json.dumps(r))
            out["predict"].append(r)
        except Exception as e:  # noqa
            print(f"batch {b} FAILED: {e!r}")
            out["predict"].append({"batch": b, "error": repr(e)})
    if a.track:
        r = bench_track(a.model, frames, a.imgsz, half, device, tracker=a.tracker)
        print(json.dumps(r))
        out["track"] = r
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

