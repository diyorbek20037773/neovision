"""14 kamera simulyatsiyasi: N oqim x 720p, bitta GPU, batch inference + har oqimga alohida BoT-SORT.

Har qadamda: N oqimning har biridan bitta kadr -> model.predict(batch) -> har oqim uchun tracker.update().
Barqaror o'tkazuvchanlik = N / qadam_vaqti (kadr/s). 14 kamera x 10 kadr/s = 140 kadr/s kerak.

Kadrlar oldindan xotiraga dekodlanadi (dekodlash narxi alohida o'lchanadi: --decode-test).
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.trackers.bot_sort import BOTSORT
from ultralytics.utils import YAML, IterableSimpleNamespace
from ultralytics.utils.checks import check_yaml


def load_frames(videos, n_per_video, size=(1280, 720)):
    frames = []
    for v in videos:
        cap = cv2.VideoCapture(str(v))
        k = 0
        while k < n_per_video:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(cv2.resize(f, size))
            k += 1
        cap.release()
    return frames


def decode_test(video, seconds=10):
    """720p H.264 videoni bitta CPU oqimida dekodlash tezligi (cv2/FFmpeg)."""
    cap = cv2.VideoCapture(str(video))
    n, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        ok, _ = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue
        n += 1
    dt = time.perf_counter() - t0
    return {"decoded_frames": n, "decode_fps_single_thread": n / dt, "ms_per_frame": 1000 * dt / n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="+", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--streams", type=int, default=14)
    ap.add_argument("--batch", type=int, default=14, help="GPU batch (oqimlar shu bo'yicha bo'linadi)")
    ap.add_argument("--tracker", default="botsort.yaml")
    ap.add_argument("--no-track", action="store_true")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--decode-test", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    frames = load_frames(a.videos, 150)
    print(f"frames in memory: {len(frames)}")
    model = YOLO(a.model, task="pose")
    cfg = IterableSimpleNamespace(**YAML.load(check_yaml(a.tracker)))
    trackers = [BOTSORT(args=cfg) for _ in range(a.streams)]
    offsets = [int(i * len(frames) / a.streams) for i in range(a.streams)]

    def step(s):
        imgs = [frames[(offsets[i] + s) % len(frames)] for i in range(a.streams)]
        t0 = time.perf_counter()
        results = []
        for j in range(0, a.streams, a.batch):
            results += model.predict(imgs[j:j + a.batch], imgsz=a.imgsz, quantize=16, device=0, verbose=False,
                                     batch=a.batch, conf=0.1, classes=[0])
        t1 = time.perf_counter()
        n_trk = 0
        if not a.no_track:
            for i, r in enumerate(results):
                tr = trackers[i].update(r.boxes.cpu().numpy(), imgs[i])
                n_trk += len(tr)
        t2 = time.perf_counter()
        return t1 - t0, t2 - t1, n_trk, sum(len(r.boxes) for r in results)

    for s in range(10):
        step(s)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    det_t, trk_t, ntr, ndet = [], [], 0, 0
    t0 = time.perf_counter()
    for s in range(10, 10 + a.steps):
        d, t, n, nd = step(s)
        det_t.append(d)
        trk_t.append(t)
        ntr += n
        ndet += nd
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    total_frames = a.steps * a.streams
    out = {
        "model": a.model, "streams": a.streams, "batch": a.batch, "imgsz": a.imgsz, "precision": "FP16",
        "tracker": None if a.no_track else a.tracker,
        "gmc_method": None if a.no_track else cfg.gmc_method,
        "steps": a.steps, "frames": total_frames, "wall_s": wall,
        "throughput_fps": total_frames / wall,
        "ms_per_step_mean": 1000 * wall / a.steps,
        "detect_pose_ms_per_step_mean": 1000 * float(np.mean(det_t)),
        "tracking_ms_per_step_mean": 1000 * float(np.mean(trk_t)),
        "tracking_ms_per_stream_frame": 1000 * float(np.mean(trk_t)) / a.streams,
        "mean_dets_per_frame": ndet / total_frames,
        "mean_tracks_per_frame": ntr / total_frames,
        "max_mem_alloc_MB": torch.cuda.max_memory_allocated() / 2**20,
        "max_mem_reserved_MB": torch.cuda.max_memory_reserved() / 2**20,
        "autobackend_fp16": bool(getattr(model.predictor.model, "fp16", None)),
        "device": str(model.predictor.device),
        "needed_fps_14cam_10fps": 140,
    }
    out["headroom_vs_140fps"] = out["throughput_fps"] / 140
    if a.decode_test:
        out["decode"] = decode_test(a.videos[0])
    print(json.dumps(out, indent=2))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
