"""T3: MERL Shopping test split bo'yicha SHELF_REACH ni yig'ma baholash, Wilson 95% ishonch oralig'i bilan.

python merl_aggregate.py --labels <Labels dir> --runs <outputs dir with pipeline_merl_<vid>/events.json> --out res.json
Ta'riflar (eval_merl.py bilan bir xil):
  GT epizod = 1/2/3 sinf intervallari birlashmasi (oraliq <= 0.5 s qo'shiladi)
  precision_event = epizod ichidagi (+-tol) SHELF_REACH / barcha SHELF_REACH
  recall_episode  = kamida bitta SHELF_REACH tushgan epizod / barcha epizod
  Qo'shimcha: "birinchi hodisa" precision (epizodga bitta hodisa hisoblanadi, takrorlar olib tashlanadi),
  vaqt aniqligi: epizod boshlanishidan birinchi mos hodisagacha bo'lgan kechikish (s).
"""
import argparse
import glob
import json
import math
import os
from pathlib import Path

import numpy as np
from scipy.io import loadmat


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def merge(iv, gap):
    out = []
    for s, e in sorted(iv):
        if out and s - out[-1][1] <= gap:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--tol-s", type=float, default=0.5)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tol = int(a.tol_s * a.fps)
    per, TP, P, HIT, E, DUP_FREE_TP, DUP_FREE_P, lat = [], 0, 0, 0, 0, 0, 0, []
    for d in sorted(glob.glob(os.path.join(a.runs, "pipeline_merl_*"))):
        vid = os.path.basename(d).replace("pipeline_merl_", "")
        evf = os.path.join(d, "events.json")
        lab = os.path.join(a.labels, f"{vid}_label.mat")
        if not (os.path.exists(evf) and os.path.exists(lab)):
            continue
        tl = loadmat(lab)["tlabs"]
        iv = []
        for k in (0, 1, 2):
            arr = np.atleast_2d(tl[k, 0])
            if arr.size:
                iv += [(int(s), int(e)) for s, e in arr]
        eps = merge(iv, int(0.5 * a.fps))
        pf = sorted(e["frame"] for e in json.load(open(evf, encoding="utf-8")) if e["event"] == "SHELF_REACH")
        inside = [next((j for j, (s, e) in enumerate(eps) if s - tol <= f <= e + tol), None) for f in pf]
        tp = sum(x is not None for x in inside)
        hit_eps = sorted({x for x in inside if x is not None})
        # takrorsiz: har epizodga 1 ta to'g'ri hodisa + barcha noto'g'ri hodisalar
        df_tp = len(hit_eps)
        df_p = df_tp + (len(pf) - tp)
        for j in hit_eps:
            first = min(f for f, x in zip(pf, inside) if x == j)
            lat.append((first - eps[j][0]) / a.fps)
        per.append({"video": vid, "episodes": len(eps), "events": len(pf), "tp_events": tp, "hit_episodes": len(hit_eps)})
        TP += tp
        P += len(pf)
        HIT += len(hit_eps)
        E += len(eps)
        DUP_FREE_TP += df_tp
        DUP_FREE_P += df_p
    res = {
        "videos": len(per), "episodes": E, "events": P,
        "precision_event": round(TP / P, 4) if P else None, "precision_event_wilson95": wilson(TP, P),
        "precision_dedup": round(DUP_FREE_TP / DUP_FREE_P, 4) if DUP_FREE_P else None,
        "precision_dedup_wilson95": wilson(DUP_FREE_TP, DUP_FREE_P),
        "recall_episode": round(HIT / E, 4) if E else None, "recall_episode_wilson95": wilson(HIT, E),
        "latency_s_from_episode_start": {"median": float(np.median(lat)) if lat else None,
                                         "p10": float(np.percentile(lat, 10)) if lat else None,
                                         "p90": float(np.percentile(lat, 90)) if lat else None},
        "tolerance_s": a.tol_s,
        "note": "Wilson oralig'i hodisalarni mustaqil deb hisoblaydi; bir video ichidagi hodisalar bog'liq, haqiqiy noaniqlik kengroq.",
        "per_video": per,
    }
    print(json.dumps({k: v for k, v in res.items() if k != "per_video"}, indent=2))
    Path(a.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
