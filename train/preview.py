"""Belgilangan kadrlardan tasodifiy kontakt-varaq (sifatni ko'z bilan tekshirish uchun).
  python train/preview.py --data data/neo_v1 --src mnnit --n 12 --out preview.jpg"""
import argparse, random
from pathlib import Path
import cv2, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--src", default="*")
ap.add_argument("--n", type=int, default=12); ap.add_argument("--out", required=True); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--only-labeled", action="store_true")
a = ap.parse_args(); random.seed(a.seed); d = Path(a.data)
imgs = sorted(d.glob(f"images/{a.src}/*.jpg"))
lab = lambda p: d / "labels" / p.parent.name / f"{p.stem}.txt"
if a.only_labeled: imgs = [p for p in imgs if lab(p).exists() and lab(p).read_text().strip()]
tiles = []
for p in random.sample(imgs, min(a.n, len(imgs))):
    im = cv2.imread(str(p)); H, W = im.shape[:2]
    for l in (lab(p).read_text().splitlines() if lab(p).exists() else []):
        c, x, y, w, h = map(float, l.split()); col = (61, 200, 255) if c == 0 else (212, 230, 42)
        cv2.rectangle(im, (int((x - w / 2) * W), int((y - h / 2) * H)), (int((x + w / 2) * W), int((y + h / 2) * H)), col, max(2, W // 300))
    s = 300 / H; im = cv2.resize(im, (int(W * s), 300)); im = cv2.resize(im, (400, 300)) if im.shape[1] > 400 else cv2.copyMakeBorder(im, 0, 0, 0, 400 - im.shape[1], 0)
    tiles.append(im)
while len(tiles) % 4: tiles.append(np.zeros((300, 400, 3), np.uint8))
cv2.imwrite(a.out, np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]))
