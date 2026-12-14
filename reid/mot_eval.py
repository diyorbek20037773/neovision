"""T5(a): bitta kamera ichida ID barqarorligi. MOT16 (statik kamera ketma-ketliklari) ground truth bilan.

YOLO26-pose (FP16, GPU) + ultralytics tracker (har xil sozlamalar) -> MOT formatdagi natija -> motmetrics:
IDF1, IDP, IDR, MOTA, ID switch (IDSW), fragmentatsiya, track soni (pred) va GT ID soni.
Kamera 10 kadr/s ni taqlid qilish uchun --step 3 (30 fps -> 10 fps); GT ham faqat ishlangan kadrlarda baholanadi.

python mot_eval.py --seqs <MOT16/train/MOT16-04 ...> --model yolo26s-pose.pt --configs <yaml...> --out results.json
"""
import argparse
import configparser
import json
import time
from pathlib import Path

import numpy as np

if not hasattr(np, "asfarray"):  # motmetrics 1.4.0 NumPy 2 bilan mos emas: olib tashlangan funksiyani tiklash
    np.asfarray = lambda a, dtype=np.float64: np.asarray(a, dtype=dtype)
import motmetrics as mm  # noqa: E402
import pandas as pd
import torch
from ultralytics import YOLO


def run_seq(model_path, seq, tracker, step, imgsz):
    ini = configparser.ConfigParser()
    ini.read(seq / "seqinfo.ini")
    n = int(ini["Sequence"]["seqLength"])
    model = YOLO(model_path, task="pose")
    rows = []
    t0 = time.perf_counter()
    frames = list(range(1, n + 1, step))
    for f in frames:
        img = str(seq / "img1" / f"{f:06d}.jpg")
        r = model.track(img, persist=True, tracker=tracker, imgsz=imgsz, quantize=16, device=0, verbose=False,
                        classes=[0])[0]
        if r.boxes.id is None:
            continue
        for (x1, y1, x2, y2), tid, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.id.int().cpu().numpy(),
                                            r.boxes.conf.cpu().numpy()):
            rows.append([f, int(tid), x1, y1, x2 - x1, y2 - y1, float(c), -1, -1, -1])
    dt = time.perf_counter() - t0
    return rows, frames, dt


def evaluate(seq, rows, frames):
    gt_raw = pd.read_csv(seq / "gt" / "gt.txt", header=None)
    gt_raw.columns = ["FrameId", "Id", "X", "Y", "W", "H", "Flag", "Class", "Vis"]
    gt_raw = gt_raw[gt_raw.FrameId.isin(frames)]
    # MOT16 qoidasi: faqat Class==1 (pedestrian) va Flag==1 baholanadi; distractor sinflariga (2,7,8,12)
    # mos kelgan bashoratlar olib tashlanadi (TrackEval/MOTChallenge preprocessing'ning soddalashtirilgani).
    keep = gt_raw[(gt_raw.Class == 1) & (gt_raw.Flag == 1)]
    distr = gt_raw[gt_raw.Class.isin([2, 7, 8, 12])]
    pred = pd.DataFrame(rows, columns=["FrameId", "Id", "X", "Y", "W", "H", "Score", "a", "b", "c"]) if rows else \
        pd.DataFrame(columns=["FrameId", "Id", "X", "Y", "W", "H", "Score", "a", "b", "c"])
    acc = mm.MOTAccumulator(auto_id=False)
    removed = 0
    for f in frames:
        g = keep[keep.FrameId == f]
        p = pred[pred.FrameId == f]
        d = distr[distr.FrameId == f]
        if len(p) and len(d):  # distractorga IoU>=0.5 bilan mos bashoratni chiqarish
            # iou_matrix 1-IoU qaytaradi, IoU<0.5 bo'lsa NaN
            dd = mm.distances.iou_matrix(p[["X", "Y", "W", "H"]].values, d[["X", "Y", "W", "H"]].values, max_iou=0.5)
            drop = (~np.isnan(dd)).any(axis=1)
            removed += int(drop.sum())
            p = p[~drop]
        dist = mm.distances.iou_matrix(g[["X", "Y", "W", "H"]].values, p[["X", "Y", "W", "H"]].values, max_iou=0.5)
        acc.update(g.Id.values, p.Id.values, dist, frameid=f)
    mh = mm.metrics.create()
    s = mh.compute(acc, metrics=["idf1", "idp", "idr", "mota", "motp", "num_switches", "num_fragmentations",
                                 "num_unique_objects", "mostly_tracked", "mostly_lost", "precision", "recall",
                                 "num_false_positives", "num_misses"], name="x")
    out = {k: (float(v) if not isinstance(v, (int, np.integer)) else int(v)) for k, v in s.iloc[0].items()}
    out["pred_unique_ids"] = int(pred.Id.nunique()) if len(pred) else 0
    out["preds_removed_as_distractor"] = removed
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", nargs="+", required=True)
    ap.add_argument("--model", default="yolo26s-pose.pt")
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--step", type=int, default=3)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = []
    for cfgp in a.configs:
        for s in a.seqs:
            seq = Path(s)
            rows, frames, dt = run_seq(a.model, seq, cfgp, a.step, a.imgsz)
            m = evaluate(seq, rows, frames)
            m.update({"seq": seq.name, "tracker_cfg": Path(cfgp).name, "model": a.model, "step": a.step,
                      "frames": len(frames), "fps_track": len(frames) / dt})
            print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items()}))
            res.append(m)
            torch.cuda.empty_cache()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
