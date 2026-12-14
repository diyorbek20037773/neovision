"""O'qitilgan detektorni 4 ta real o'g'irlik videosida sinash (bular o'qitishda ishlatilmagan).

Har kadrda (10 fps): sumka bormi, bilak yonida "held_item" bormi. Natija:
  <out>/<v>_timeline.csv, <out>/<v>_annotated.mp4, <out>/summary.json
Yashirish oynalari qo'lda, taxminiy belgilangan (RESULTS-real-holatlar.md).

  python train/eval_real.py --model runs/train/neo_det_v1/weights/best.pt
  python train/eval_real.py --model models/yolo26n.pt --coco    # solishtirish uchun COCO modeli
"""
import argparse, csv, json, sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT

V = "D:/myprojects/HAVAS/dashboard/real_shoplifting_cases/video_2026-12-12_14-40-"
CASES = {"v1": (V + "23.mp4", 12.0, 15.5), "v2": (V + "43.mp4", 4.3, 5.8),
         "v3": (V + "49.mp4", 3.4, 5.0), "v4": (V + "53.mp4", 13.0, 18.0)}
L_WR, R_WR = 9, 10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--coco", action="store_true", help="COCO modeli: bag = 24,26,28; held_item yo'q")
    ap.add_argument("--pose", default=str(ROOT / "models" / "yolo26s-pose.pt"))
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--fps", type=float, default=10)
    ap.add_argument("--out", default="")
    ap.add_argument("--no-video", action="store_true")
    a = ap.parse_args()
    out = Path(a.out or ROOT / "outputs" / "train_eval" / Path(a.model).parent.parent.name)
    out.mkdir(parents=True, exist_ok=True)
    det, pose = YOLO(a.model), YOLO(a.pose)
    summary = {}
    for v, (path, w0, w1) in CASES.items():
        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        step = max(1, round(fps / a.fps))
        W, H = int(cap.get(3)), int(cap.get(4))
        vw = None if a.no_video else cv2.VideoWriter(str(out / f"{v}_annotated.mp4"),
                                                      cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (W, H))
        rows, fi = [], -1
        while True:
            ok, fr = cap.read()
            fi += 1
            if not ok:
                break
            if fi % step:
                continue
            t = fi / fps
            r = det.predict(fr, imgsz=a.imgsz, conf=a.conf, device=0, verbose=False)[0]
            bags, items = [], []
            for b, c, s in zip(r.boxes.xyxy.cpu().numpy().tolist(), r.boxes.cls.cpu().numpy().astype(int),
                               r.boxes.conf.cpu().numpy()):
                if a.coco:
                    if c in (24, 26, 28):
                        bags.append((b, float(s)))
                elif c == 0:
                    bags.append((b, float(s)))
                elif c == 1:
                    items.append((b, float(s)))
            rp = pose.predict(fr, imgsz=640, conf=0.35, device=0, verbose=False, classes=[0])[0]
            wrists = []
            if rp.keypoints is not None and len(rp.boxes):
                for k, pb in zip(rp.keypoints.data.cpu().numpy(), rp.boxes.xyxy.cpu().numpy()):
                    ph = pb[3] - pb[1]
                    wrists += [(k[j][0], k[j][1], 0.08 * ph) for j in (L_WR, R_WR) if k[j][2] > 0.3]
            in_hand = [it for it in items if any(it[0][0] - rr <= x <= it[0][2] + rr and it[0][1] - rr <= y <= it[0][3] + rr
                                                 for x, y, rr in wrists)]
            rows.append(dict(t=round(t, 2), in_window=int(w0 <= t <= w1), bag=len(bags),
                             bag_conf=round(max([s for _, s in bags], default=0), 3), item=len(items),
                             item_in_hand=len(in_hand), item_conf=round(max([s for _, s in in_hand], default=0), 3)))
            if vw is not None:
                vis = fr.copy()
                for b, s in bags:
                    cv2.rectangle(vis, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (61, 200, 255), 2)
                    cv2.putText(vis, f"sumka {s:.2f}", (int(b[0]), int(b[1]) - 4), 0, 0.5, (61, 200, 255), 2)
                for b, s in items:
                    col = (212, 230, 42) if any(b is ih[0] for ih in in_hand) else (120, 120, 120)
                    cv2.rectangle(vis, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), col, 2)
                    cv2.putText(vis, f"tovar {s:.2f}", (int(b[0]), int(b[1]) - 4), 0, 0.5, col, 2)
                for x, y, _ in wrists:
                    cv2.circle(vis, (int(x), int(y)), 4, (94, 77, 255), -1)
                cv2.putText(vis, f"{v} t={t:.1f}s" + ("  [YASHIRISH OYNASI]" if w0 <= t <= w1 else ""),
                            (10, 28), 0, 0.8, (255, 255, 255), 2)
                vw.write(vis)
        cap.release()
        if vw is not None:
            vw.release()
        with open(out / f"{v}_timeline.csv", "w", newline="") as fh:
            wcsv = csv.DictWriter(fh, fieldnames=list(rows[0]))
            wcsv.writeheader()
            wcsv.writerows(rows)
        win = [r for r in rows if r["in_window"]]
        pre = [r for r in rows if w0 - 3 <= r["t"] < w0]
        frac = lambda rs, k: round(float(np.mean([r[k] > 0 for r in rs])), 2) if rs else None
        summary[v] = dict(frames=len(rows), window=[w0, w1],
                          bag_frames_all=frac(rows, "bag"), bag_frames_window=frac(win, "bag"),
                          bag_max_conf=max(r["bag_conf"] for r in rows),
                          item_in_hand_3s_before=frac(pre, "item_in_hand"),
                          item_in_hand_window=frac(win, "item_in_hand"),
                          item_in_hand_all=frac(rows, "item_in_hand"))
        print(v, summary[v], flush=True)
    (out / "summary.json").write_text(json.dumps(dict(model=a.model, conf=a.conf, imgsz=a.imgsz, cases=summary), indent=1))
    print("OUT:", out)


if __name__ == "__main__":
    main()
