"""T2: VideoMAE (DCSASS fine-tune, safetensors) klip klassifikatorini datasetlarda baholash.

python -I videomae_eval.py --model <local model dir> --list <clips.csv: path,label,group> --out <res.json>
       [--window 64 --stride 32]   # 16 kadr = window/4 qadam bilan (HF tutorial: num_frames 16, sample_rate 4)

Har klip uchun:
  * "uniform": butun klipdan teng oraliqda 16 kadr -> bitta ehtimol;
  * "win_max": 64 kadrlik oynalar (har 4-kadr, 16 ta), qadam 32 -> oynalar ehtimolining maksimumi.
Asosiy (oldindan belgilangan) skor: win_max (detektor ma'nosida: klipning biror joyida o'g'irlik bormi).
Label: 1 = o'g'irlik, 0 = normal. group = manba video (DCSASS uchun bir videodan kliplar).
"""
import argparse
import csv
import json
import math
import os
import time

import cv2
import numpy as np
import torch
from transformers import VideoMAEForVideoClassification, VideoMAEImageProcessor


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def auc_roc(y, s):
    y = np.asarray(y); s = np.asarray(s)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    # Mann-Whitney (ties = 0.5)
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv)); ranks[order] = np.arange(1, len(allv) + 1)
    # tie correction
    _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=ranks); ranks = (sums / cnt)[inv]
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def pr_curve(y, s):
    y = np.asarray(y); s = np.asarray(s)
    o = np.argsort(-s, kind="mergesort"); y = y[o]; s = s[o]
    tp = np.cumsum(y); fp = np.cumsum(1 - y); P = y.sum()
    idx = np.r_[np.where(np.diff(s))[0], len(s) - 1]
    prec = tp[idx] / (tp[idx] + fp[idx]); rec = tp[idx] / max(P, 1)
    return prec, rec, s[idx]


def auc_pr(y, s):
    prec, rec, _ = pr_curve(y, s)
    r_prev, ap = 0.0, 0.0
    for p, r in zip(prec, rec):
        ap += p * (r - r_prev); r_prev = r
    return float(ap)


def recall_at_precision(y, s, pmin):
    prec, rec, thr = pr_curve(y, s)
    ok = np.where(prec >= pmin)[0]
    if len(ok) == 0:
        return {"recall": 0.0, "threshold": None}
    i = ok[np.argmax(rec[ok])]
    return {"recall": round(float(rec[i]), 4), "threshold": round(float(thr[i]), 4), "precision": round(float(prec[i]), 4)}


def read_frames(path, max_frames=6000, short=224):
    """Kadrlar o'qilayotganda qisqa tomoni 224 ga kichraytiriladi (processor ham shunday qiladi) - xotira uchun."""
    cap = cv2.VideoCapture(path)
    fr = []
    while len(fr) < max_frames:
        ok, f = cap.read()
        if not ok:
            break
        h, w = f.shape[:2]
        k = short / min(h, w)
        if k < 1:
            f = cv2.resize(f, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
        fr.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    return fr, fps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--list", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--window", type=int, default=64)
    ap.add_argument("--stride", type=int, default=32)
    ap.add_argument("--pos-label", default=None, help="id2label nomi (default: 'shoplifting' ga o'xshash)")
    a = ap.parse_args()

    dev = "cuda"
    proc = VideoMAEImageProcessor.from_pretrained(a.model)
    model = VideoMAEForVideoClassification.from_pretrained(a.model, use_safetensors=True).to(dev).eval().half()
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    nf = model.config.num_frames
    if a.pos_label is None:
        cand = [i for i, v in id2label.items() if "shop" in v.lower() or v.strip() in ("1", "LABEL_1")]
        pos_idx = cand[0] if cand else 1
    else:
        pos_idx = [i for i, v in id2label.items() if v == a.pos_label][0]
    print("id2label", id2label, "pos_idx", pos_idx, "num_frames", nf, flush=True)

    def probs(clips):
        inp = proc([list(c) for c in clips], return_tensors="pt")["pixel_values"].to(dev).half()
        with torch.no_grad():
            lg = model(pixel_values=inp).logits.float()
        return torch.softmax(lg, -1)[:, pos_idx].cpu().numpy()

    rows = list(csv.DictReader(open(a.list, encoding="utf-8")))
    res = []
    t0 = time.time(); nwin = 0
    for i, r in enumerate(rows):
        fr, fps = read_frames(r["path"])
        if len(fr) < 2:
            res.append({**r, "err": "no frames"}); continue
        idx = np.linspace(0, len(fr) - 1, nf).round().astype(int)
        p_uni = float(probs([[fr[j] for j in idx]])[0])
        step = max(1, a.window // nf)
        starts = list(range(0, max(1, len(fr) - a.window + 1), a.stride)) or [0]
        wins = []
        for s0 in starts:
            ii = [min(s0 + k * step, len(fr) - 1) for k in range(nf)]
            wins.append([fr[j] for j in ii])
        pw = []
        for b in range(0, len(wins), 8):
            pw.extend(probs(wins[b:b + 8]).tolist())
        nwin += len(wins) + 1
        res.append({"path": r["path"], "label": int(r["label"]), "group": r.get("group", ""),
                    "n_frames": len(fr), "fps": fps, "p_uniform": round(p_uni, 4),
                    "p_win_max": round(max(pw), 4), "p_win_mean": round(float(np.mean(pw)), 4),
                    "n_win": len(pw), "win_probs": [round(x, 4) for x in pw]})
        if i % 25 == 0:
            print(f"{i}/{len(rows)} {time.time()-t0:.0f}s", flush=True)
    dt = time.time() - t0

    ok = [x for x in res if "err" not in x]
    y = [x["label"] for x in ok]
    summ = {"n_clips": len(ok), "n_pos": int(sum(y)), "n_neg": int(len(y) - sum(y)),
            "errors": len(res) - len(ok), "sec": round(dt, 1), "windows_per_s": round(nwin / dt, 2)}
    for key in ("p_win_max", "p_uniform", "p_win_mean"):
        s = [x[key] for x in ok]
        m = {}
        if 0 < sum(y) < len(y):
            m["auc_roc"] = round(auc_roc(y, s), 4)
            m["auc_pr"] = round(auc_pr(y, s), 4)
            m["recall_at_p0.9"] = recall_at_precision(y, s, 0.9)
        yy = np.array(y); pr = np.array(s) >= 0.5
        tp = int((pr & (yy == 1)).sum()); fp = int((pr & (yy == 0)).sum())
        fn = int((~pr & (yy == 1)).sum()); tn = int((~pr & (yy == 0)).sum())
        m["thr0.5"] = {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
                       "precision": round(tp / (tp + fp), 4) if tp + fp else None,
                       "precision_wilson": wilson(tp, tp + fp),
                       "recall": round(tp / (tp + fn), 4) if tp + fn else None,
                       "recall_wilson": wilson(tp, tp + fn),
                       "fpr": round(fp / (fp + tn), 4) if fp + tn else None,
                       "fpr_wilson": wilson(fp, fp + tn),
                       "accuracy": round((tp + tn) / len(y), 4)}
        summ[key] = m
    json.dump({"summary": summ, "id2label": id2label, "pos_idx": pos_idx, "clips": res},
              open(a.out, "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
