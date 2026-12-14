"""Mavjud zona JSON'idan issiq zona variantini yasaydi (3-bosqich, 2026-12-12).

python make_hot_config.py SRC.json DST.json --params-from ../zones_retail_cctv_hot.json [--hot nom1,nom2]
  --hot berilmasa, barcha shelf zonalari issiq deb belgilanadi.
  params (risk vaznlari, alert_requires_hot_exit) --params-from faylidan olinadi.
"""
import argparse
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("dst")
ap.add_argument("--params-from", required=True)
ap.add_argument("--hot", default="")
a = ap.parse_args()

cfg = json.loads(Path(a.src).read_text(encoding="utf-8"))
ref = json.loads(Path(a.params_from).read_text(encoding="utf-8"))
hot = {h.strip() for h in a.hot.split(",") if h.strip()}
for z in cfg["zones"]:
    if z["type"] == "shelf" and (not hot or z["name"] in hot):
        z["hot"] = True
params = dict(cfg.get("params", {}))
params.update(ref["params"])
cfg["params"] = params
cfg["_izoh"] = cfg.get("_izoh", "") + f" | Issiq variant: {a.params_from} params, hot={sorted(hot) or 'barcha shelf'}."
Path(a.dst).write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"yozildi: {a.dst}")
