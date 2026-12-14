"""Issiq zona sinovlari natijasini bitta markdown jadvalga yig'adi (3-bosqich).

python hotzone_report.py OUT_DIR1 OUT_DIR2 ... > ../../outputs/hotzone/summary.md
Har OUT_DIR ichida havas_pipeline.py yozgan tracks_summary.json bo'lishi kerak.
"""
import json
import statistics
import sys
from pathlib import Path

rows = []
for d in sys.argv[1:]:
    p = Path(d) / "tracks_summary.json"
    if not p.exists():
        rows.append(f"| {Path(d).name} | fayl yo'q | | | | | | |")
        continue
    js = json.loads(p.read_text(encoding="utf-8"))
    run, tracks = js["run"], js["tracks"]
    ec = run.get("event_counts", {})
    t2e = [t["hot_take_to_exit_s"] for t in tracks if t.get("hot_take_to_exit_s") is not None]
    t2e_s = f"{min(t2e):.1f}–{max(t2e):.1f} (median {statistics.median(t2e):.1f}, n={len(t2e)})" if t2e else "—"
    rows.append("| {name} | {alerts} | {pre} | {hot} | {h2b} | {bag} | {t2e} | {ms} / {bms} |".format(
        name=Path(d).name, alerts=len(run.get("alerts", [])), pre=len(run.get("prealerts", [])),
        hot=ec.get("HOT_ZONE_TAKE", 0), h2b=ec.get("HAND_TO_BODY_AFTER_REACH", 0),
        bag=ec.get("HAND_TO_BAG_AFTER_REACH", 0), t2e=t2e_s,
        ms=run.get("median_ultralytics_ms_per_frame"), bms=run.get("median_bag_ms_per_frame")))

print("| Sinov | RISK_ALERT | PREALERT | HOT_ZONE_TAKE | HAND_TO_BODY | HAND_TO_BAG | Olish→eshik, s | ms/kadr pose / sumka |")
print("|---|---|---|---|---|---|---|---|")
print("\n".join(rows))
