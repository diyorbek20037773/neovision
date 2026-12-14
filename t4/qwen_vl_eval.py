"""T4: Qwen3-VL-2B zero-shot o'g'irlik aniqlash (VLM'ni alert yo'lida ishlatmaslik isboti uchun).

python qwen_vl_eval.py --model <local dir> --list <clips.csv> --out <res.json> [--frames 8] [--limit-neg N --seed 0]

Har klipdan teng oraliqda 8 kadr (alohida rasm sifatida, tartib bilan) + savol. Javob: YES/NO.
Skor = P(YES) / (P(YES)+P(NO)) birinchi generatsiya tokenining logitlaridan (ROC uchun).
"""
import argparse
import csv
import json
import os
import random
import sys
import time

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "t2"))
from videomae_eval import auc_roc, auc_pr, recall_at_precision, wilson  # noqa: E402

PROMPT = ("These {n} images are consecutive frames (in time order) from a CCTV camera in a store. "
          "Is any person shoplifting, i.e. hiding merchandise in a pocket, bag or under clothing instead of paying? "
          "Answer with exactly one word: YES or NO.")


def sample_frames(path, n, width=448):
    cap = cv2.VideoCapture(path)
    tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idx = np.linspace(0, max(tot - 1, 0), n).round().astype(int)
    out = []
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        if not ok:
            continue
        h, w = f.shape[:2]
        k = width / w
        f = cv2.resize(f, (width, round(h * k)), interpolation=cv2.INTER_AREA)
        out.append(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
    cap.release()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--list", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--limit-neg", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    rows = list(csv.DictReader(open(a.list, encoding="utf-8")))
    if a.limit_neg is not None:
        neg = [r for r in rows if r["label"] == "0"]; pos = [r for r in rows if r["label"] == "1"]
        random.Random(a.seed).shuffle(neg)
        rows = pos + neg[:a.limit_neg]

    proc = AutoProcessor.from_pretrained(a.model)
    model = Qwen3VLForConditionalGeneration.from_pretrained(a.model, dtype=torch.float16).cuda().eval()
    tok = proc.tokenizer
    yes_ids = sorted({tok.encode(w, add_special_tokens=False)[0] for w in ("YES", "Yes", " YES", "yes")})
    no_ids = sorted({tok.encode(w, add_special_tokens=False)[0] for w in ("NO", "No", " NO", "no")})

    res = []
    t0 = time.time()
    for i, r in enumerate(rows):
        ims = sample_frames(r["path"], a.frames)
        if len(ims) < 2:
            res.append({**r, "err": "no frames"}); continue
        content = [{"type": "image", "image": im} for im in ims] + [{"type": "text", "text": PROMPT.format(n=len(ims))}]
        msgs = [{"role": "user", "content": content}]
        inputs = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True,
                                          return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=3, do_sample=False, output_scores=True, return_dict_in_generate=True)
        lg = out.scores[0][0].float()
        py = torch.logsumexp(lg[yes_ids], 0); pn = torch.logsumexp(lg[no_ids], 0)
        p_yes = float(torch.sigmoid(py - pn))
        txt = proc.batch_decode(out.sequences[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()
        res.append({"path": r["path"], "label": int(r["label"]), "group": r.get("group", ""), "p_yes": round(p_yes, 4),
                    "answer": txt})
        if i % 25 == 0:
            print(f"{i}/{len(rows)} {time.time()-t0:.0f}s ans={txt!r} p={p_yes:.3f} y={r['label']}", flush=True)
            json.dump({"partial": True, "clips": res}, open(a.out, "w"))
    dt = time.time() - t0
    ok = [x for x in res if "err" not in x]
    y = np.array([x["label"] for x in ok]); s = np.array([x["p_yes"] for x in ok])
    ans_yes = np.array([x["answer"].upper().startswith("YES") for x in ok])
    summ = {"n": len(ok), "n_pos": int(y.sum()), "n_neg": int(len(y) - y.sum()), "sec": round(dt, 1),
            "sec_per_clip": round(dt / max(1, len(ok)), 2), "frames": a.frames,
            "max_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}
    if 0 < y.sum() < len(y):
        summ["auc_roc"] = round(auc_roc(y, s), 4); summ["auc_pr"] = round(auc_pr(y, s), 4)
        summ["recall_at_p0.9"] = recall_at_precision(y, s, 0.9)
    tp = int((ans_yes & (y == 1)).sum()); fp = int((ans_yes & (y == 0)).sum())
    fn = int((~ans_yes & (y == 1)).sum()); tn = int((~ans_yes & (y == 0)).sum())
    summ["answer_yes"] = {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
                          "precision": round(tp / (tp + fp), 4) if tp + fp else None, "precision_wilson": wilson(tp, tp + fp),
                          "recall": round(tp / (tp + fn), 4) if tp + fn else None, "recall_wilson": wilson(tp, tp + fn),
                          "fpr": round(fp / (fp + tn), 4) if fp + tn else None, "fpr_wilson": wilson(fp, fp + tn)}
    json.dump({"summary": summ, "prompt": PROMPT, "clips": res}, open(a.out, "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
