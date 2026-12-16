"""HAND_TO_BAG filtrini solishtirish: --h2b-zone-margin har xil qiymatda.

Faqat asosiy (hizalangan) baholashda HAND_TO_BAG chiqqan videolarni qayta ishlaydi,
o'sha videoning hizalangan zonasi (<name>_zones.json) bilan. Boshqa videolarda filtr
signal qo'sha olmaydi (u faqat shartni qattiqlashtiradi), shuning uchun ular kerak emas.

Ishlatish:
  python train/experiments/h2b_margin_test.py --rows outputs/mnnit_eval/yoloe_aligned/rows.json \
      --zones-dir outputs/mnnit_eval/yoloe_aligned --margins 0.1,0.2 --out outputs/mnnit_eval/h2b_margin
"""
import argparse, csv, glob, json, subprocess, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from mnnit_eval import D  # noqa: E402

BASE = ["--bag-model", "models/yoloe-26l-seg-pf.pt", "--bag-classes", "auto",
        "--item-classes", "auto", "--bag-conf", "0.25", "--item-conf", "0.25"]


def video_path(name):
    cls = "Shoplifting" if name[0] == "S" else "Normal"
    return [p for p in glob.glob(f"{D}/{cls}/*.mp4") if p.endswith(f"({name[1:]}).mp4")][0]


def count(ev_csv, key="HAND_TO_BAG_AFTER_REACH"):
    if not Path(ev_csv).exists():
        return None
    with open(ev_csv, encoding="utf-8") as f:
        return sum(r["event"] == key for r in csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--zones-dir", required=True)
    ap.add_argument("--margins", default="0.1,0.2")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = [r for r in json.load(open(a.rows)) if r.get("used") and r.get("HAND_TO_BAG_AFTER_REACH", 0) > 0]
    margins = [float(x) for x in a.margins.split(",")]
    res = {}
    for r in rows:
        name = r["video"]
        res[name] = {"cls": r["cls"], "m0": r["HAND_TO_BAG_AFTER_REACH"]}
        for m in margins:
            od = Path(a.out) / f"m{m}" / name
            ev = od / "events.csv"
            if not ev.exists():
                cmd = [sys.executable, "pipeline/havas_pipeline.py", "--video", video_path(name),
                       "--config", str(Path(a.zones_dir) / f"{name}_zones.json"),
                       "--model", "models/yolo26s-pose.pt", "--out-dir", str(od), "--no-video", "--h2b-zone-margin", str(m)] + BASE
                subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            res[name][f"m{m}"] = count(ev)
        print(name, res[name], flush=True)
    json.dump(res, open(Path(a.out) / "margin_rows.json", "w"), indent=1)
    for cls in ("Shoplifting", "Normal"):
        vs = [v for v in res.values() if v["cls"] == cls]
        line = f"{cls}: base {len(vs)}"
        for m in margins:
            line += f" | margin {m}: {sum((v.get(f'm{m}') or 0) > 0 for v in vs)}"
        print(line)


if __name__ == "__main__":
    main()
