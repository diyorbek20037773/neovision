"""T3: video bo'yicha klaster bootstrap (hodisalar bir video ichida bog'liq).
python merl_bootstrap.py <t3_merl_agg.json> <out.json>"""
import json, sys
import numpy as np
d = json.load(open(sys.argv[1])); pv = d["per_video"]
def stats(rows):
    ev = sum(r["events"] for r in rows); tp = sum(r["tp_events"] for r in rows)
    ep = sum(r["episodes"] for r in rows); hit = sum(r["hit_episodes"] for r in rows)
    return tp / ev if ev else float("nan"), hit / ep if ep else float("nan")
rng = np.random.default_rng(0)
out = {}
for name, rows in (("all_28", pv), ("without_27_1", [r for r in pv if r["video"] != "27_1"])):
    p, r = stats(rows)
    bs = np.array([stats([rows[i] for i in rng.integers(0, len(rows), len(rows))]) for _ in range(5000)])
    out[name] = {"videos": len(rows), "precision_event": round(p, 4), "recall_episode": round(r, 4),
                 "precision_boot95": [round(float(np.nanpercentile(bs[:, 0], q)), 4) for q in (2.5, 97.5)],
                 "recall_boot95": [round(float(np.nanpercentile(bs[:, 1], q)), 4) for q in (2.5, 97.5)],
                 "per_video_precision_min": round(min(x["tp_events"] / x["events"] for x in rows if x["events"]), 3),
                 "per_video_recall_range": [round(min(x["hit_episodes"] / x["episodes"] for x in rows), 3),
                                            round(max(x["hit_episodes"] / x["episodes"] for x in rows), 3)]}
json.dump(out, open(sys.argv[2], "w"), indent=1); print(json.dumps(out, indent=1))
