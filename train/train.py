"""Neo Vision detektorini (bag, held_item) o'qitish — RTX 3050 6GB uchun sozlangan.

  python train/train.py --epochs 40                       # yolo26n, 640
  python train/train.py --model yolo26s.pt --batch 8      # kattaroq model

CCTV sifatiga moslash uchun augmentatsiya: rang, masshtab, kichik burilish/perspektiva,
mosaic; albumentations o'rnatilgan bo'lsa Ultralytics blur/JPEG ham qo'shadi.
"""
import argparse, sys
from pathlib import Path

from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).parent))
from common import DATA, MODELS, ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA / "neo_v1" / "data.yaml"))
    ap.add_argument("--model", default=str(MODELS / "yolo26n.pt"))
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--name", default="neo_det_v1")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--patience", type=int, default=15)
    a = ap.parse_args()

    m = YOLO(a.model)
    m.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=0, workers=a.workers,
            project=str(ROOT / "runs" / "train"), name=a.name, exist_ok=True, patience=a.patience,
            hsv_h=0.015, hsv_s=0.6, hsv_v=0.45, degrees=5.0, translate=0.1, scale=0.5, shear=2.0,
            perspective=0.0005, fliplr=0.5, mosaic=1.0, close_mosaic=5, mixup=0.05,
            cos_lr=True, plots=True, amp=True, cache=False, seed=0, deterministic=False)
    best = ROOT / "runs" / "train" / a.name / "weights" / "best.pt"
    print("BEST:", best, best.exists())


if __name__ == "__main__":
    main()
