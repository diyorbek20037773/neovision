"""Belgilarni ikkinchi bosqichda tekshirish: har bir ramka kesib olinib Qwen3-VL'ga ha/yo'q savoli beriladi.

Grounding (ramka chizish) 2B modelda shovqinli; lekin kesilgan rasmga "bu sumkami?" degan savol ancha aniq.
P(ha) = softmax(logit["yes"], logit["no"]) birinchi token bo'yicha. Chegara (--thr-bag / --thr-item, ko'z bilan kalibrlangan) dan past ramkalar o'chiriladi.
Asl belgilar birinchi ishga tushishda labels_raw/ ga ko'chiriladi (qayta ishlatilsa labels_raw dan o'qiladi).
Natija: labels/ yangilanadi, verify_scores.jsonl ga har ramkaning bahosi yoziladi.

  python train/verify_labels_qwen.py --data data/neo_v1 --thr-bag 0.6 --thr-item 0.85
  python train/verify_labels_qwen.py --data data/neo_v1 --limit 60 --dry   # faqat baholash, yozmaydi
"""
import argparse, json, shutil, sys, time
from pathlib import Path

import cv2
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

sys.path.insert(0, str(Path(__file__).parent))
from common import DATA, ROOT

Q = {
    0: ("This is a crop from a store CCTV camera around one object. Is that object a bag carried by a person "
        "(handbag, backpack, shoulder bag, purse or shopping bag)? A whole person, a shelf, a shopping basket, "
        "a cart or a sign is NOT a bag. Answer yes or no."),
    1: ("This is a crop from a store CCTV camera around a person's hand. Is the hand holding a product or small "
        "object (bottle, can, box, chocolate bar, package, phone or similar)? An empty hand is NOT. Answer yes or no."),
}
PAD = {0: 0.15, 1: 0.6}   # held_item uchun qo'l ko'rinsin deb kattaroq


def crop(img, cls, cx, cy, w, h):
    H, W = img.shape[:2]
    bw, bh = w * W, h * H
    p = PAD[cls]
    side = max(bw, bh) * (1 + 2 * p)
    side = max(side, 48)
    x1, y1 = int(max(0, cx * W - side / 2)), int(max(0, cy * H - side / 2))
    x2, y2 = int(min(W, cx * W + side / 2)), int(min(H, cy * H + side / 2))
    c = img[y1:y2, x1:x2]
    if c.size == 0:
        return None
    s = 336 / max(c.shape[:2])
    c = cv2.resize(c, (max(1, round(c.shape[1] * s)), max(1, round(c.shape[0] * s))),
                   interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
    return Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA / "neo_v1"))
    ap.add_argument("--qwen", default=str(ROOT / "downloads" / "hf_qwen3_vl_2b"))
    ap.add_argument("--thr-bag", type=float, default=0.6)
    ap.add_argument("--thr-item", type=float, default=0.85)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    data = Path(a.data)
    raw = data / "labels_raw"
    if not raw.exists():
        shutil.copytree(data / "labels", raw)
        print("asl belgilar ->", raw, flush=True)

    proc = AutoProcessor.from_pretrained(a.qwen)
    proc.tokenizer.padding_side = "left"
    model = Qwen3VLForConditionalGeneration.from_pretrained(a.qwen, dtype=torch.float16).cuda().eval()
    tok = proc.tokenizer
    yes_ids = sorted({tok.encode(w, add_special_tokens=False)[0] for w in ("yes", "Yes")})
    no_ids = sorted({tok.encode(w, add_special_tokens=False)[0] for w in ("no", "No")})

    jobs = []  # (src, name, idx, cls, box)
    for lf in sorted(raw.glob("*/*.txt")):
        for i, ln in enumerate(lf.read_text().split("\n")):
            p = ln.split()
            if len(p) == 5:
                jobs.append((lf.parent.name, lf.stem, i, int(p[0]), [float(v) for v in p[1:]]))
    if a.limit:
        jobs = jobs[:a.limit]
    print(f"{len(jobs)} ramka tekshiriladi", flush=True)

    scores, t0, cache = {}, time.time(), {}

    def img_of(src, name):
        k = (src, name)
        if k not in cache:
            cache.clear()
            cache[k] = cv2.imread(str(data / "images" / src / f"{name}.jpg"))
        return cache[k]

    def run(batch):
        msgs = [[{"role": "user", "content": [{"type": "image", "image": b[1]}, {"type": "text", "text": Q[b[0][3]]}]}]
                for b in batch]
        inp = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True,
                                       return_tensors="pt", processor_kwargs={"padding": True}).to(model.device)
        with torch.no_grad():
            lg = model(**inp).logits[:, -1, :].float()
        y = lg[:, yes_ids].max(1).values
        n = lg[:, no_ids].max(1).values
        p = torch.softmax(torch.stack([y, n], 1), 1)[:, 0].cpu().tolist()
        for (j, _), pv in zip(batch, p):
            scores[j[:3]] = pv

    batch = []
    for k, j in enumerate(jobs):
        im = img_of(j[0], j[1])
        c = crop(im, j[3], *j[4]) if im is not None else None
        if c is None:
            scores[j[:3]] = 0.0
            continue
        batch.append((j, c))
        if len(batch) == a.batch:
            run(batch)
            batch = []
            if (k + 1) % 80 < a.batch:
                print(f"[{k + 1}/{len(jobs)}] {time.time() - t0:.0f}s", flush=True)
    if batch:
        run(batch)

    # natijalar
    thr = {0: a.thr_bag, 1: a.thr_item}
    stat = {0: [0, 0], 1: [0, 0]}
    with open(data / ("verify_scores_dry.jsonl" if a.dry else "verify_scores.jsonl"), "w") as fh:
        for j in jobs:
            s = scores.get(j[:3], 0.0)
            stat[j[3]][s >= thr[j[3]]] += 1
            fh.write(json.dumps(dict(src=j[0], name=j[1], idx=j[2], cls=j[3], box=j[4], p_yes=round(s, 4))) + "\n")
    print("rad/qabul  bag:", stat[0], " held_item:", stat[1], f" {time.time() - t0:.0f}s", flush=True)
    if a.dry:
        return
    by_file = {}
    for j in jobs:
        by_file.setdefault((j[0], j[1]), []).append(j)
    for (src, name), js in by_file.items():
        keep = [j for j in js if scores.get(j[:3], 0) >= thr[j[3]]]
        (data / "labels" / src / f"{name}.txt").write_text(
            "".join(f"{j[3]} {' '.join(f'{v:.6f}' for v in j[4])}\n" for j in keep))
    print("labels/ yangilandi", flush=True)


if __name__ == "__main__":
    main()
