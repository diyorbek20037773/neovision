"""Belgilangan kadrlardan train/val ro'yxati va data.yaml yasaydi.

Bo'lish VIDEO bo'yicha (bitta videoning kadrlari ham train, ham val'ga tushmasin — leakage bo'lmasin).
Havas'ning 4 ta real sinov videosi bu yerga umuman kirmaydi (ular faqat eval_real.py da).

  python train/build_dataset.py                  # pseudo + tasdiqlangan ('skip' tashlanadi)
  python train/build_dataset.py --only-reviewed  # faqat annotatorda tasdiqlanganlar
"""
import argparse, json, random, sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import CLASSES, DATA


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA / "neo_v1"))
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--only-reviewed", action="store_true")
    ap.add_argument("--max-empty-frac", type=float, default=0.35, help="belgisiz kadrlar ulushi chegarasi")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed)
    d = Path(a.data)
    rev = json.loads((d / "review.json").read_text()) if (d / "review.json").exists() else {}

    by_video = defaultdict(list)
    for img in sorted((d / "images").glob("*/*.jpg")):
        key = f"{img.parent.name}/{img.stem}"
        st = rev.get(key, "pseudo")
        if st == "skip" or (a.only_reviewed and st != "ok"):
            continue
        meta = d / "meta" / img.parent.name / f"{img.stem}.json"
        vid = json.loads(meta.read_text())["video"] if meta.exists() else img.stem
        by_video[(img.parent.name, vid)].append(img)

    train, val = [], []
    by_src = defaultdict(list)
    for (src, vid) in by_video:
        by_src[src].append(vid)
    for src, vids in by_src.items():
        random.shuffle(vids)
        nval = max(1, round(len(vids) * a.val_frac)) if len(vids) > 3 else 0
        for i, v in enumerate(vids):
            (val if i < nval else train).extend(by_video[(src, v)])

    def n_lab(p):
        t = d / "labels" / p.parent.name / f"{p.stem}.txt"
        return [int(l.split()[0]) for l in t.read_text().splitlines() if l.strip()] if t.exists() else []

    def cap_empty(items):
        pos = [p for p in items if n_lab(p)]
        neg = [p for p in items if not n_lab(p)]
        k = int(len(pos) * a.max_empty_frac / max(1e-6, 1 - a.max_empty_frac))
        random.shuffle(neg)
        return pos + neg[:k]

    train, val = cap_empty(train), cap_empty(val)
    (d / "splits").mkdir(exist_ok=True)
    (d / "splits" / "train.txt").write_text("\n".join(str(p.resolve()) for p in train) + "\n")
    (d / "splits" / "val.txt").write_text("\n".join(str(p.resolve()) for p in val) + "\n")
    yaml = (f"path: {d.resolve().as_posix()}\ntrain: splits/train.txt\nval: splits/val.txt\n"
            f"names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES)))
    (d / "data.yaml").write_text(yaml)

    def summary(items):
        c = defaultdict(int)
        for p in items:
            for k in n_lab(p):
                c[CLASSES[k]] += 1
        return dict(images=len(items), empty=sum(1 for p in items if not n_lab(p)), **c)

    s = dict(train=summary(train), val=summary(val), videos=len(by_video), reviewed=sum(1 for v in rev.values() if v == "ok"))
    (d / "dataset_summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
