"""MERL Shopping Dataset: pipeline SHELF_REACH hodisalarini ground truth bilan solishtirish.

GT "javon bilan o'zaro ta'sir epizodi" = 1 (Reach To Shelf), 2 (Retract From Shelf), 3 (Hand In Shelf)
intervallarining birlashmasi (oraliq <= merge_gap kadr bo'lsa qo'shiladi).
Prediction to'g'ri = SHELF_REACH kadri biror epizod ichida (+-tol kadr).

python eval_merl.py <label.mat> <events.json> [--fps 30] [--tol-s 0.5]
"""
import argparse
import json

import numpy as np
from scipy.io import loadmat


def merge(iv, gap):
    iv = sorted(iv)
    out = []
    for s, e in iv:
        if out and s - out[-1][1] <= gap:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("label")
    ap.add_argument("events")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--tol-s", type=float, default=0.5)
    ap.add_argument("--merge-gap-s", type=float, default=0.5)
    a = ap.parse_args()
    m = loadmat(a.label)
    tl = m["tlabs"]
    cls = {}
    for k in range(tl.shape[0]):
        arr = np.atleast_2d(tl[k, 0])
        cls[k + 1] = [(int(s), int(e)) for s, e in arr] if arr.size else []
    tol = int(a.tol_s * a.fps)
    eps = merge(cls[1] + cls[2] + cls[3], int(a.merge_gap_s * a.fps))
    ev = [e for e in json.load(open(a.events, encoding="utf-8")) if e["event"] == "SHELF_REACH"]
    pf = [e["frame"] for e in ev]
    tp = sum(any(s - tol <= f <= e + tol for s, e in eps) for f in pf)
    hit = sum(any(s - tol <= f <= e + tol for f in pf) for s, e in eps)
    res = {
        "gt_counts_per_class": {k: len(v) for k, v in cls.items()},
        "gt_shelf_interaction_episodes": len(eps),
        "pred_shelf_reach_events": len(pf),
        "precision_events_inside_episode": round(tp / len(pf), 3) if pf else None,
        "recall_episodes_with_event": round(hit / len(eps), 3) if eps else None,
        "tolerance_s": a.tol_s,
        "gt_last_frame": max(e for _, e in eps) if eps else None,
    }
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
