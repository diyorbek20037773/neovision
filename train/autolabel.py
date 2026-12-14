"""Videodan kadr olib, o'qituvchi model (YOLOE-26 prompt-free) + pose bilan avtomatik belgilash.

Har bir tanlangan kadr uchun:
  1. pose modeli odamlar va bilaklarni topadi (odam yo'q kadrlar ko'pi tashlanadi);
  2. YOLOE butun kadrda sumka/ryukzak qidiradi  -> odamga yaqin bo'lsa "bag" (0);
  3. YOLOE har odamning kesmasida (kattalashtirib) narsalarni qidiradi -> bilak ichida yoki yonida
     bo'lgan kichik narsa "held_item" (1).
Natija: <out>/images/<src>/*.jpg, <out>/labels/<src>/*.txt (YOLO format), <out>/meta/<src>/*.json
(o'qituvchining xom topilmalari — annotatorda ko'rib tekshirish uchun). Hammasi "pseudo" holatda;
annotator orqali tasdiqlangani review.json ga yoziladi.

Misol:
  python train/autolabel.py --src mnnit "downloads/hf_tcc_shoplifting/Shoplifting - MNNIT/*/*.mp4" --every 1.0
"""
import argparse, glob, json, random, sys, time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO, YOLOE

sys.path.insert(0, str(Path(__file__).parent))
from common import DATA, MODELS, is_bag, is_item_candidate

L_WR, R_WR = 9, 10


def expand(b, f, W, H):
    x1, y1, x2, y2 = b
    w, h = x2 - x1, y2 - y1
    return [max(0, x1 - f * w), max(0, y1 - f * h), min(W, x2 + f * w), min(H, y2 + f * h)]


def inter(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return w * h


def area(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def nms_keep(boxes, thr=0.6):
    boxes = sorted(boxes, key=lambda d: -d["conf"])
    keep = []
    for d in boxes:
        if all(inter(d["box"], k["box"]) / max(1e-6, min(area(d["box"]), area(k["box"]))) < thr
               for k in keep if k["cls"] == d["cls"]):
            keep.append(d)
    return keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="manba nomi (papka nomi bo'ladi)")
    ap.add_argument("videos", nargs="+", help="video glob(lar)")
    ap.add_argument("--out", default=str(DATA / "neo_v1"))
    ap.add_argument("--every", type=float, default=1.0, help="har necha soniyada bitta kadr")
    ap.add_argument("--max-per-video", type=int, default=40)
    ap.add_argument("--max-videos", type=int, default=0)
    ap.add_argument("--teacher", default=str(MODELS / "yoloe-26l-seg-pf.pt"))
    ap.add_argument("--pose", default=str(MODELS / "yolo26s-pose.pt"))
    ap.add_argument("--bag-conf", type=float, default=0.30)
    ap.add_argument("--item-conf", type=float, default=0.25)
    ap.add_argument("--keep-empty", type=float, default=0.15, help="odamsiz kadrlarning qancha ulushi saqlansin")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed)

    out = Path(a.out)
    for d in ("images", "labels", "meta"):
        (out / d / a.src).mkdir(parents=True, exist_ok=True)

    files = sorted({f for g in a.videos for f in glob.glob(g, recursive=True)})
    if a.max_videos:
        random.shuffle(files)
        files = sorted(files[: a.max_videos])
    print(f"{len(files)} video", flush=True)

    pose = YOLO(a.pose)
    teacher = YOLOE(a.teacher)
    names = teacher.names
    stats = dict(frames=0, saved=0, bag=0, held_item=0, persons=0)
    t0 = time.time()

    for vi, f in enumerate(files):
        cap = cv2.VideoCapture(f)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        step = max(1, int(round(fps * a.every)))
        idxs = list(range(step // 2, n, step))
        if len(idxs) > a.max_per_video:
            idxs = sorted(random.sample(idxs, a.max_per_video))
        stem = Path(f).stem.replace(" ", "_").replace("(", "").replace(")", "")
        stem = f"{Path(f).parent.name.replace(' ', '_')}__{stem}"
        for fi in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, fr = cap.read()
            if not ok:
                continue
            stats["frames"] += 1
            H, W = fr.shape[:2]
            rp = pose.predict(fr, imgsz=640, conf=0.35, device=0, verbose=False, classes=[0])[0]
            persons = []
            if rp.boxes is not None and len(rp.boxes):
                kp = rp.keypoints.data.cpu().numpy()
                for b, k in zip(rp.boxes.xyxy.cpu().numpy().tolist(), kp):
                    wr = [k[j][:2].tolist() for j in (L_WR, R_WR) if k[j][2] > 0.3]
                    persons.append(dict(box=b, wrists=wr))
            if not persons and random.random() > a.keep_empty:
                continue
            stats["persons"] += len(persons)

            labels, raw = [], []
            # --- 1) sumka: butun kadr ---
            rt = teacher.predict(fr, imgsz=960, conf=min(a.bag_conf, 0.2), device=0, verbose=False)[0]
            for b, c, s in zip(rt.boxes.xyxy.cpu().numpy().tolist(), rt.boxes.cls.cpu().numpy(),
                               rt.boxes.conf.cpu().numpy()):
                nm = names[int(c)]
                if is_bag(nm):
                    raw.append(dict(name=nm, conf=round(float(s), 3), box=[round(v, 1) for v in b], where="frame"))
                    near = any(inter(b, expand(p["box"], 0.15, W, H)) / max(1e-6, area(b)) > 0.4 for p in persons)
                    if s >= a.bag_conf and near:
                        labels.append(dict(cls=0, box=b, conf=float(s), name=nm))
            # --- 2) qo'ldagi tovar: har odam kesmasi ---
            for p in persons:
                if not p["wrists"]:
                    continue
                ex = [int(v) for v in expand(p["box"], 0.12, W, H)]
                crop = fr[ex[1]:ex[3], ex[0]:ex[2]]
                if crop.size == 0 or min(crop.shape[:2]) < 24:
                    continue
                ph = p["box"][3] - p["box"][1]
                pa = area(p["box"])
                rc = teacher.predict(crop, imgsz=640, conf=min(a.item_conf, 0.2), device=0, verbose=False)[0]
                for b, c, s in zip(rc.boxes.xyxy.cpu().numpy().tolist(), rc.boxes.cls.cpu().numpy(),
                                   rc.boxes.conf.cpu().numpy()):
                    nm = names[int(c)]
                    gb = [b[0] + ex[0], b[1] + ex[1], b[2] + ex[0], b[3] + ex[1]]
                    if is_bag(nm):
                        if s >= a.bag_conf:
                            labels.append(dict(cls=0, box=gb, conf=float(s), name=nm))
                        continue
                    if not is_item_candidate(nm):
                        continue
                    raw.append(dict(name=nm, conf=round(float(s), 3), box=[round(v, 1) for v in gb], where="person"))
                    if s < a.item_conf or area(gb) > 0.2 * pa:
                        continue
                    r = 0.07 * ph
                    if any(gb[0] - r <= wx <= gb[2] + r and gb[1] - r <= wy <= gb[3] + r for wx, wy in p["wrists"]):
                        labels.append(dict(cls=1, box=gb, conf=float(s), name=nm))
            labels = nms_keep(labels)

            name = f"{stem}_f{fi:06d}"
            cv2.imwrite(str(out / "images" / a.src / f"{name}.jpg"), fr, [cv2.IMWRITE_JPEG_QUALITY, 92])
            with open(out / "labels" / a.src / f"{name}.txt", "w") as fh:
                for d in labels:
                    x1, y1, x2, y2 = d["box"]
                    fh.write(f"{d['cls']} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} "
                             f"{(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}\n")
                    stats["bag" if d["cls"] == 0 else "held_item"] += 1
            json.dump(dict(video=f, frame=fi, t=round(fi / fps, 2), W=W, H=H,
                           persons=[dict(box=[round(v, 1) for v in p["box"]], wrists=p["wrists"]) for p in persons],
                           labels=[dict(cls=d["cls"], name=d["name"], conf=round(d["conf"], 3)) for d in labels],
                           teacher_raw=raw), open(out / "meta" / a.src / f"{name}.json", "w"))
            stats["saved"] += 1
        cap.release()
        print(f"[{vi + 1}/{len(files)}] {Path(f).name}  {stats}  {time.time() - t0:.0f}s", flush=True)
    json.dump(stats, open(out / f"autolabel_{a.src}_stats.json", "w"), indent=1)
    print("DONE", stats)


if __name__ == "__main__":
    main()
