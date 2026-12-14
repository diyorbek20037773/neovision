"""Avtomatik belgilash: Qwen3-VL-2B (lokal, oflayn) o'qituvchi + pose filtri.

Qwen3-VL faqat O'QITISH MA'LUMOTINI belgilash uchun ishlatiladi; alert yo'lida VLM yo'q.
Qwen topgan ramkalar pose bilan tekshiriladi:
  bag       — odam qutisiga (15% kengaytirilgan) yuzasining >=30% i tushsa;
  held_item — bilakdan 0.10*odam_balandligi radiusda bo'lsa va odam yuzasining <20% bo'lsa.
Chiqish formati autolabel.py bilan bir xil: images/, labels/, meta/ (annotatorda ko'rish mumkin).

  python train/autolabel_qwen.py --src mnnit "downloads/hf_tcc_shoplifting/Shoplifting - MNNIT/*/*.mp4" --per-video 4
"""
import argparse, glob, json, random, re, sys, time
from pathlib import Path

import cv2
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).parent))
from common import DATA, MODELS, ROOT
from autolabel import area, expand, inter, nms_keep

PROMPT = ('Detect objects in this store CCTV image. Find (1) every bag carried or worn by a person: backpack, '
          'handbag, shoulder bag, shopping bag; (2) every product or item held in a person\'s hand. '
          'Output a compact one-line JSON list, each element {"label": "bag" or "held_item", '
          '"bbox_2d": [x1, y1, x2, y2]}. Output [] if none.')
RX = re.compile(r'"label"\s*:\s*"([^"]+)"\s*,\s*"bbox_2d"\s*:\s*\[\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*\]')
L_WR, R_WR = 9, 10


def norm_label(s):
    s = s.lower()
    if any(w in s for w in ("bag", "backpack", "purse", "rucksack", "satchel", "tote")):
        return 0
    if any(w in s for w in ("held", "item", "product", "bottle", "box", "can", "package", "chocolate", "jar")):
        return 1
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--out", default=str(DATA / "neo_v1"))
    ap.add_argument("--per-video", type=int, default=4, help="har videodan nechta kadr (teng oraliqda)")
    ap.add_argument("--max-videos", type=int, default=0)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--long-side", type=int, default=768)
    ap.add_argument("--qwen", default=str(ROOT / "downloads" / "hf_qwen3_vl_2b"))
    ap.add_argument("--pose", default=str(MODELS / "yolo26s-pose.pt"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed)
    out = Path(a.out)
    for d in ("images", "labels", "meta"):
        (out / d / a.src).mkdir(parents=True, exist_ok=True)

    files = sorted({f for g in a.videos for f in glob.glob(g, recursive=True)})
    if a.max_videos and len(files) > a.max_videos:
        files = sorted(random.sample(files, a.max_videos))
    proc = AutoProcessor.from_pretrained(a.qwen)
    proc.tokenizer.padding_side = "left"
    model = Qwen3VLForConditionalGeneration.from_pretrained(a.qwen, dtype=torch.float16).cuda().eval()
    pose = YOLO(a.pose)
    print(f"{len(files)} video", flush=True)

    # 1) kadrlar ro'yxati (odam bor kadrlar)
    jobs = []
    for f in files:
        cap = cv2.VideoCapture(f)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        stem = f"{Path(f).parent.name.replace(' ', '_')}__" + re.sub(r"[ ()]", "", Path(f).stem)
        k = a.per_video
        for i in range(k):
            fi = int(n * (i + 0.5 + random.uniform(-0.3, 0.3)) / k)
            jobs.append((f, stem, min(max(fi, 0), n - 1), fps))
        cap.release()
    stats = dict(frames=0, saved=0, bag=0, held_item=0, qwen_boxes=0, rejected=0)
    t0 = time.time()

    def flush(batch):
        msgs = [[{"role": "user", "content": [{"type": "image", "image": b["pil"]}, {"type": "text", "text": PROMPT}]}]
                for b in batch]
        inp = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True,
                                       return_tensors="pt", processor_kwargs={"padding": True}).to(model.device)
        with torch.no_grad():
            o = model.generate(**inp, max_new_tokens=220, do_sample=False)
        txts = proc.batch_decode(o[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)
        for b, txt in zip(batch, txts):
            save(b, txt)

    def save(b, txt):
        fr, W, H, persons = b["frame"], b["W"], b["H"], b["persons"]
        raw, labels = [], []
        for m in RX.finditer(txt):
            lab = m.group(1)
            x1, y1, x2, y2 = [float(m.group(i)) for i in range(2, 6)]
            box = [x1 * W / 1000, y1 * H / 1000, x2 * W / 1000, y2 * H / 1000]
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            raw.append(dict(name=lab, conf=1.0, box=[round(v, 1) for v in box], where="qwen"))
            stats["qwen_boxes"] += 1
            c = norm_label(lab)
            keep = False
            if c == 0:
                keep = any(inter(box, expand(p["box"], 0.15, W, H)) / max(1e-6, area(box)) >= 0.3 for p in persons)
            elif c == 1:
                for p in persons:
                    ph = p["box"][3] - p["box"][1]
                    r = 0.10 * ph
                    if area(box) < 0.2 * area(p["box"]) and any(
                            box[0] - r <= wx <= box[2] + r and box[1] - r <= wy <= box[3] + r for wx, wy in p["wrists"]):
                        keep = True
            if keep:
                labels.append(dict(cls=c, box=box, conf=1.0, name=lab))
            else:
                stats["rejected"] += 1
        labels = nms_keep(labels)
        name = f"{b['stem']}_f{b['fi']:06d}"
        cv2.imwrite(str(out / "images" / a.src / f"{name}.jpg"), fr, [cv2.IMWRITE_JPEG_QUALITY, 92])
        with open(out / "labels" / a.src / f"{name}.txt", "w") as fh:
            for d in labels:
                x1, y1, x2, y2 = d["box"]
                fh.write(f"{d['cls']} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}\n")
                stats["bag" if d["cls"] == 0 else "held_item"] += 1
        json.dump(dict(video=b["video"], frame=b["fi"], t=round(b["fi"] / b["fps"], 2), W=W, H=H, teacher="qwen3-vl-2b",
                       teacher_text=txt.strip()[:1500],
                       persons=[dict(box=[round(v, 1) for v in p["box"]], wrists=p["wrists"]) for p in persons],
                       labels=[dict(cls=d["cls"], name=d["name"]) for d in labels], teacher_raw=raw),
                  open(out / "meta" / a.src / f"{name}.json", "w"))
        stats["saved"] += 1

    batch, cur, cap = [], None, None
    for ji, (f, stem, fi, fps) in enumerate(jobs):
        if f != cur:
            if cap is not None:
                cap.release()
            cap, cur = cv2.VideoCapture(f), f
        if (out / "images" / a.src / f"{stem}_f{fi:06d}.jpg").exists():
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, fr = cap.read()
        if not ok:
            continue
        stats["frames"] += 1
        H, W = fr.shape[:2]
        rp = pose.predict(fr, imgsz=640, conf=0.35, device=0, verbose=False, classes=[0])[0]
        persons = []
        if rp.boxes is not None and len(rp.boxes):
            for bx, k in zip(rp.boxes.xyxy.cpu().numpy().tolist(), rp.keypoints.data.cpu().numpy()):
                persons.append(dict(box=bx, wrists=[k[j][:2].tolist() for j in (L_WR, R_WR) if k[j][2] > 0.3]))
        if not persons:
            continue
        s = a.long_side / max(W, H)
        small = cv2.resize(fr, (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA) if s < 1 else fr
        batch.append(dict(frame=fr, W=W, H=H, persons=persons, stem=stem, fi=fi, fps=fps, video=f,
                          pil=Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))))
        if len(batch) == a.batch:
            flush(batch)
            batch = []
            el = time.time() - t0
            print(f"[{ji + 1}/{len(jobs)}] {stats} {el:.0f}s ({el / max(1, stats['saved']):.2f}s/kadr)", flush=True)
    if batch:
        flush(batch)
    json.dump(stats, open(out / f"autolabel_{a.src}_stats.json", "w"), indent=1)
    print("DONE", stats, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
