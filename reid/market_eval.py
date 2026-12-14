"""T5(b1): OSNet Market-1501 reproduktsiyasi (rank-1, mAP) + kameralar orasidagi juftlik tahlili.

Juftlik tahlili (Havas savoli): query va galereya rasmlari turli kamerada; har query uchun eng yaqin galereya
(top-1) ishonch (cosine) bo'yicha qabul qilinadi yoki rad etiladi. Chegara t bo'yicha:
  qabul ulushi (coverage) = qabul qilingan querylar / hamma query
  noto'g'ri bog'lash (wrong-link rate) = qabul qilinganlardan noto'g'ri pid ulushi
Bu "trek yo'qotish" (rad etilgan = bog'lanmagan) va "noto'g'ri bog'lash" muvozanatini beradi.
"""
import argparse
import glob
import json
import os
import re
import time
from pathlib import Path

import cv2
import numpy as np

from reid_common import cosine_sim, eval_market, euclid, extract, load_osnet

PAT = re.compile(r"([-\d]+)_c(\d)")


def read_dir(d, drop_junk=True):
    files = sorted(glob.glob(os.path.join(d, "*.jpg")))
    imgs, pids, cams = [], [], []
    for f in files:
        pid, cam = map(int, PAT.search(os.path.basename(f)).groups())
        if drop_junk and pid == -1:
            continue
        imgs.append(cv2.imread(f))
        pids.append(pid)
        cams.append(cam)
    return imgs, np.array(pids), np.array(cams)


def threshold_table(sim, q_pids, g_pids, q_cams, g_cams, thresholds):
    """Faqat boshqa kameradagi va distractor bo'lmagan (pid>0) galereya; top-1 bo'yicha."""
    rows = []
    s = sim.copy()
    mask = (g_cams[None, :] == q_cams[:, None]) | (g_pids[None, :] <= 0)
    s[mask] = -np.inf
    top = np.argmax(s, axis=1)
    top_sim = s[np.arange(len(top)), top]
    correct = g_pids[top] == q_pids
    for t in thresholds:
        acc = top_sim >= t
        n = int(acc.sum())
        wrong = int((acc & ~correct).sum())
        rows.append({"threshold": float(t), "accepted": n, "coverage": n / len(top),
                     "wrong_link_rate": (wrong / n) if n else None, "wrong": wrong})
    return rows, float(correct.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--query", default=None)
    ap.add_argument("--arch", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    model, info = load_osnet(a.arch, a.weights)
    print("load_state_dict:", {k: v[:5] for k, v in info.items()}, "missing:", len(info["missing"]))
    qi, qp, qc = read_dir(a.query or os.path.join(a.root, "query"))
    gi, gp, gc = read_dir(os.path.join(a.root, "bounding_box_test"))
    print(f"query {len(qi)}, gallery {len(gi)}")
    t0 = time.perf_counter()
    qf = extract(model, qi)
    gf = extract(model, gi)
    dt = time.perf_counter() - t0
    res = {"arch": a.arch, "weights": os.path.basename(a.weights), "num_query": len(qi), "num_gallery": len(gi),
           "extract_s": dt, "imgs_per_s": (len(qi) + len(gi)) / dt}
    res["euclidean"] = eval_market(euclid(qf, gf), qp, gp, qc, gc)
    sim = cosine_sim(qf, gf)
    res["cosine"] = eval_market(-sim, qp, gp, qc, gc)
    rows, top1 = threshold_table(sim, qp, gp, qc, gc, np.round(np.arange(0.30, 0.96, 0.025), 3))
    res["cross_camera_top1_accuracy_no_threshold"] = top1
    res["threshold_table"] = rows
    print(json.dumps({k: v for k, v in res.items() if k != "threshold_table"}, indent=2))
    for r in rows:
        print(r)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    np.savez_compressed(Path(a.out).with_suffix(".npz"), qf=qf, gf=gf, qp=qp, gp=gp, qc=qc, gc=gc)


if __name__ == "__main__":
    main()

