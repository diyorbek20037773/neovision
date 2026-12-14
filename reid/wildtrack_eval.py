"""T5(b2): login'siz ko'p kamerali dataset (EPFL WILDTRACK, 7 kamera) da OSNet kameralararo bog'lash.

Kesmalar (crop) GT bbox'lardan olinadi (detektor xatosi kirmaydi -> bu ReID'ning o'zi uchun yuqori chegara).
Protokol (Market'ga o'xshash): query = har bir kesma; galereya = boshqa kameralardagi barcha kesmalar.
  'all'       : bir vaqtdagi boshqa ko'rinish ham galereyada (kameralar ustma-ust, oson holat)
  'diff_time' : query bilan bir kadrdagi galereya elementlari chiqariladi (boshqa kamera + boshqa vaqt)
Qiyin holat: kichik kesmalar (balandlik < 128 px) alohida.
Chegara jadvali: top-1 cosine >= t bo'lsa bog'lanadi; coverage va noto'g'ri bog'lash ulushi.
"""
import argparse
import glob
import json
import os
from pathlib import Path

import cv2
import numpy as np

from reid_common import cosine_sim, extract, load_osnet


_DET = None


def _refine(im, gtb, det_model, iou_min=0.3):
    """GT qutilarini detektor qutisiga almashtiradi (Hungarian, IoU>=iou_min). Mos kelmaganlar None."""
    from scipy.optimize import linear_sum_assignment
    r = det_model.predict(im, imgsz=1280, conf=0.25, classes=[0], verbose=False)[0]
    db = r.boxes.xyxy.cpu().numpy() if r.boxes is not None else np.zeros((0, 4))
    out = [None] * len(gtb)
    if len(db) == 0 or len(gtb) == 0:
        return out
    g = np.array(gtb, dtype=float)
    ix1 = np.maximum(g[:, None, 0], db[None, :, 0]); iy1 = np.maximum(g[:, None, 1], db[None, :, 1])
    ix2 = np.minimum(g[:, None, 2], db[None, :, 2]); iy2 = np.minimum(g[:, None, 3], db[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    ag = (g[:, 2] - g[:, 0]) * (g[:, 3] - g[:, 1]); ad = (db[:, 2] - db[:, 0]) * (db[:, 3] - db[:, 1])
    iou = inter / (ag[:, None] + ad[None, :] - inter + 1e-9)
    ri, ci = linear_sum_assignment(-iou)
    for a_, b_ in zip(ri, ci):
        if iou[a_, b_] >= iou_min:
            out[a_] = tuple(int(round(x)) for x in db[b_])
    return out


def load_crops(root, min_h, frames=None, det_model=None):
    ann_dir = os.path.join(root, "annotations_positions")
    imgs, pids, cams, fids, hs, occ = [], [], [], [], [], []
    for jf in sorted(glob.glob(os.path.join(ann_dir, "*.json"))):
        fid = int(os.path.splitext(os.path.basename(jf))[0])
        if frames is not None and fid not in frames:
            continue
        ims = {}
        for c in range(7):
            p = os.path.join(root, "Image_subsets", f"C{c + 1}", f"{fid:08d}.png")
            if os.path.exists(p) and os.path.getsize(p) > 0:
                im = cv2.imread(p)
                if im is not None:
                    ims[c] = im
        if len(ims) < 2:
            continue
        people = json.load(open(jf))
        allbox = {}
        for person in people:
            for v in person["views"]:
                if v["xmin"] >= 0:
                    allbox.setdefault(v["viewNum"], []).append((person["personID"], v["xmin"], v["ymin"], v["xmax"], v["ymax"]))
        refined = {}
        if det_model is not None:
            for c in ims:
                lst = allbox.get(c, [])
                rb = _refine(ims[c], [b[1:] for b in lst], det_model)
                refined[c] = {lst[k][0]: rb[k] for k in range(len(lst))}
        for person in people:
            for v in person["views"]:
                if v["xmin"] < 0:
                    continue
                c = v["viewNum"]
                if c not in ims:
                    continue
                im = ims[c]
                if det_model is not None:
                    bb = refined[c].get(person["personID"])
                    if bb is None:
                        continue
                    v = {"xmin": bb[0], "ymin": bb[1], "xmax": bb[2], "ymax": bb[3], "viewNum": c}
                x1, y1 = max(0, v["xmin"]), max(0, v["ymin"])
                x2, y2 = min(im.shape[1], v["xmax"]), min(im.shape[0], v["ymax"])
                if y2 - y1 < min_h or x2 - x1 < min_h // 4:
                    continue
                imgs.append(im[y1:y2, x1:x2].copy())
                pids.append(person["personID"])
                cams.append(c)
                fids.append(fid)
                hs.append(y2 - y1)
                # to'silish: boshqa odam qutilari bu qutining qancha qismini qoplaydi (eng kattasi, IoA)
                a0 = max(1, (v["xmax"] - v["xmin"]) * (v["ymax"] - v["ymin"]))
                mx = 0.0
                for (op, ox1, oy1, ox2, oy2) in allbox.get(c, []):
                    if op == person["personID"]:
                        continue
                    iw = min(v["xmax"], ox2) - max(v["xmin"], ox1); ih = min(v["ymax"], oy2) - max(v["ymin"], oy1)
                    if iw > 0 and ih > 0:
                        mx = max(mx, iw * ih / a0)
                occ.append(mx)
    return imgs, np.array(pids), np.array(cams), np.array(fids), np.array(hs), np.array(occ)


def metrics(sim, pids, cams, fids, mode, qmask=None, thresholds=()):
    n = len(pids)
    s = sim.copy()
    if mode == "samecam_diff_time":  # tekshiruv: faqat o'sha kamera, boshqa kadr
        inval = (cams[None, :] != cams[:, None]) | (fids[None, :] == fids[:, None])
    else:
        inval = cams[None, :] == cams[:, None]  # bir xil kamera chiqariladi
    if mode == "diff_time":
        inval |= fids[None, :] == fids[:, None]
    s[inval] = -np.inf
    qs = np.arange(n) if qmask is None else np.where(qmask)[0]
    r1, aps, valid = [], [], []
    top_sim, top_ok = [], []
    for i in qs:
        row = s[i]
        pos = (pids == pids[i]) & np.isfinite(row)
        if not pos.any():
            continue
        order = np.argsort(-row)
        order = order[np.isfinite(row[order])]
        rel = pos[order].astype(np.float32)
        r1.append(rel[0])
        cs = np.cumsum(rel)
        aps.append(float((cs / (np.arange(len(rel)) + 1) * rel).sum() / rel.sum()))
        top_sim.append(row[order[0]])
        top_ok.append(bool(rel[0]))
        valid.append(i)
    top_sim, top_ok = np.array(top_sim), np.array(top_ok)
    tab = []
    for t in thresholds:
        acc = top_sim >= t
        k = int(acc.sum())
        tab.append({"threshold": float(t), "coverage": k / len(top_sim), "accepted": k,
                    "wrong_link_rate": float((acc & ~top_ok).sum() / k) if k else None})
    return {"queries": len(valid), "rank1": float(np.mean(r1)), "mAP": float(np.mean(aps)), "threshold_table": tab}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--arch", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--min-h", type=int, default=64)
    ap.add_argument("--out", required=True)
    ap.add_argument("--det-refine", default=None, help="ultralytics model .pt: GT qutilari detektor qutisiga almashtiriladi")
    a = ap.parse_args()
    det = None
    if a.det_refine:
        from ultralytics import YOLO
        det = YOLO(a.det_refine)
    imgs, pids, cams, fids, hs, occ = load_crops(a.root, a.min_h, det_model=det)
    print(f"crops={len(imgs)} ids={len(set(pids))} frames={len(set(fids))} per_cam={np.bincount(cams).tolist()}")
    model, _ = load_osnet(a.arch, a.weights)
    f = extract(model, imgs)
    sim = cosine_sim(f, f)
    th = np.round(np.arange(0.30, 0.96, 0.025), 3)
    res = {"arch": a.arch, "crops": len(imgs), "identities": int(len(set(pids))), "frames": int(len(set(fids))),
           "min_h": a.min_h, "det_refine": a.det_refine, "cameras_used": sorted(set(int(c) + 1 for c in cams)), "crop_height_median": float(np.median(hs))}
    res["occl_share"] = {"lt0.1": float((occ < 0.1).mean()), "ge0.4": float((occ >= 0.4).mean()), "median": float(np.median(occ))}
    res["samecam_diff_time"] = metrics(sim, pids, cams, fids, "samecam_diff_time", thresholds=th)
    print("samecam_diff_time", res["samecam_diff_time"]["rank1"], res["samecam_diff_time"]["mAP"], res["occl_share"])
    for mode in ("all", "diff_time"):
        res[mode] = metrics(sim, pids, cams, fids, mode, thresholds=th)
        res[mode + "_small_lt128"] = metrics(sim, pids, cams, fids, mode, qmask=hs < 128, thresholds=th)
        res[mode + "_large_ge128"] = metrics(sim, pids, cams, fids, mode, qmask=hs >= 128, thresholds=th)
        res[mode + "_occl_lt0.1"] = metrics(sim, pids, cams, fids, mode, qmask=occ < 0.1, thresholds=th)
        res[mode + "_occl_ge0.4"] = metrics(sim, pids, cams, fids, mode, qmask=occ >= 0.4, thresholds=th)
        for k in (mode, mode + "_small_lt128", mode + "_large_ge128", mode + "_occl_lt0.1", mode + "_occl_ge0.4"):
            print(k, {kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in res[k].items() if kk != "threshold_table"})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
