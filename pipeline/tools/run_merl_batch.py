"""T3: MERL test videolarining hammasida pipeline'ni ketma-ket ishga tushiradi (bitta GPU log ostida).
python run_merl_batch.py --videos-dir <dir with *_crop.mp4> --config <zones json> --model <pt> --out-root <dir>
Har video uchun: <out-root>/pipeline_merl_<vid>/events.json (video yozilmaydi)."""
import argparse
import glob
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PIPE = os.path.join(os.path.dirname(HERE), "havas_pipeline.py")

ap = argparse.ArgumentParser()
ap.add_argument("--videos-dir", required=True)
ap.add_argument("--config", required=True)
ap.add_argument("--model", default="yolo26s-pose.pt")
ap.add_argument("--out-root", required=True)
a = ap.parse_args()

vids = sorted(glob.glob(os.path.join(a.videos_dir, "*_crop.mp4")))
os.makedirs(a.out_root, exist_ok=True)
summary = []
t_all = time.time()
for v in vids:
    vid = os.path.basename(v).replace("_crop.mp4", "")
    out = os.path.join(a.out_root, f"pipeline_merl_{vid}")
    t0 = time.time()
    r = subprocess.run([sys.executable, PIPE, "--video", v, "--config", a.config, "--model", a.model,
                        "--out-dir", out, "--no-video"], capture_output=True, text=True)
    dt = time.time() - t0
    ok = r.returncode == 0 and os.path.exists(os.path.join(out, "events.json"))
    summary.append({"vid": vid, "ok": ok, "sec": round(dt, 1), "rc": r.returncode,
                    "err_tail": r.stderr[-400:] if not ok else ""})
    print(f"{vid} ok={ok} {dt:.1f}s", flush=True)
json.dump({"videos": summary, "total_sec": round(time.time() - t_all, 1)},
          open(os.path.join(a.out_root, "batch_summary.json"), "w"), indent=2)
print("DONE", flush=True)
