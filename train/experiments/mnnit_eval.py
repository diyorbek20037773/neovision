"""MNNIT (Normal 90 / Shoplifting 92, sahnalashtirilgan, qo'zg'almas kamera) da pipeline'ni video darajasida o'lchash.

Faqat asosiy kamera burchagidagi videolar olinadi (birinchi kadr mos yozuv kadrga o'xshash bo'lsa), chunki zona bitta.
Har video uchun pipeline alohida ishga tushadi (--no-video); hodisalar yig'ilib jadval chiqadi.
  python train/experiments/mnnit_eval.py --out outputs/mnnit_eval/yoloe -- --bag-model models/yoloe-26l-seg-pf.pt --bag-classes auto --item-classes auto --bag-conf 0.25 --item-conf 0.25
"""
import argparse, csv, glob, json, subprocess, sys
from pathlib import Path
import cv2, numpy as np

sys.path.insert(0, str(Path(__file__).parent))

D = "downloads/hf_tcc_shoplifting/Shoplifting - MNNIT"
REF = f"{D}/Shoplifting/Shoplifting (13).mp4"
EVENTS = ["SHELF_REACH", "HOT_ZONE_TAKE", "HAND_TO_BODY_AFTER_REACH", "HAND_TO_BAG_AFTER_REACH",
          "ITEM_IN_HAND", "ITEM_CONCEALED", "ITEM_GONE_AFTER_CONCEAL", "HOT_CONCEAL_PREALERT"]


def thumb(path):
    cap = cv2.VideoCapture(path); ok, fr = cap.read(); cap.release()
    g = cv2.cvtColor(cv2.resize(fr, (64, 48)), cv2.COLOR_BGR2GRAY).astype(np.float32)
    # odam o'rtada turadi: faqat chap (0-40%) va o'ng (82-100%) chetlar, ya'ni xona/deraza solishtiriladi
    m = np.concatenate([g[:, :26].ravel(), g[:, 52:].ravel()])
    return (m - m.mean()) / (m.std() + 1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--thr", type=float, default=0.6)
    ap.add_argument("--align", action="store_true",
                    help="zonani har videoga moslash (zone_align.py: 3 ta mos yozuv kadri, ORB+RANSAC); --thr o'rniga inlier >= --min-inliers")
    ap.add_argument("--min-inliers", type=int, default=22)
    ap.add_argument("--dump", action="store_true", help="har videoga <out>/<name>/frames.jsonl (havas_pipeline --dump-frames)")
    ap.add_argument("rest", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    extra = [x for x in a.rest if x != "--"]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ref = thumb(REF)
    vids = sorted(glob.glob(f"{D}/*/*.mp4"))
    rows = []
    for i, v in enumerate(vids):
        cls = Path(v).parent.name
        sim = float(np.mean(thumb(v) * ref))
        name = cls[0] + Path(v).stem.split("(")[1].rstrip(")")
        row = dict(video=name, cls=cls, sim=round(sim, 2), used=sim >= a.thr)
        cfg_path = "pipeline/zones_mnnit_table.json"
        if a.align:
            from zone_align import best_zone
            q, ri, n = best_zone(v, min_inliers=a.min_inliers)
            row.update(ref="ABC"[ri] if ri >= 0 else "-", inliers=n, used=q is not None)
            if q is not None:
                cfg = json.load(open(cfg_path)); cfg["zones"][0]["polygon"] = [[round(x, 4), round(y, 4)] for x, y in q]
                cfg["_izoh"] = f"zone_align.py: mos yozuv {'ABC'[ri]}, inlier {n}"
                cfg_path = str(out / f"{name}_zones.json"); json.dump(cfg, open(cfg_path, "w"), indent=1)
        if row["used"]:
            od = out / name
            if not (od / "events.csv").exists():
                cmd = [sys.executable, "pipeline/havas_pipeline.py", "--video", v, "--config", cfg_path,
                       "--model", "models/yolo26s-pose.pt", "--out-dir", str(od), "--no-video"] + extra
                if a.dump:
                    od.mkdir(parents=True, exist_ok=True)
                    cmd += ["--dump-frames", str(od / "frames.jsonl")]
                subprocess.run(cmd, stdout=open(out / f"{name}.log", "w"), stderr=subprocess.STDOUT)
            ev = list(csv.DictReader(open(od / "events.csv"))) if (od / "events.csv").exists() else []
            for e in EVENTS:
                row[e] = sum(r["event"] == e for r in ev)
        rows.append(row)
        print(i + 1, len(vids), row, flush=True)
    json.dump(rows, open(out / "rows.json", "w"), indent=0)
    used = [r for r in rows if r["used"]]
    print(f"\nishlatildi {len(used)} / {len(rows)}  (Normal {sum(r['cls']=='Normal' for r in used)}, Shoplifting {sum(r['cls']=='Shoplifting' for r in used)})")
    for e in EVENTS:
        s = [r for r in used if r["cls"] == "Shoplifting"]; n = [r for r in used if r["cls"] == "Normal"]
        print(f"{e:28s} Shoplifting {sum(r[e] > 0 for r in s):3d}/{len(s)}   Normal {sum(r[e] > 0 for r in n):3d}/{len(n)}")


if __name__ == "__main__":
    main()
