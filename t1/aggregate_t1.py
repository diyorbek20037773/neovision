"""T1: STG-NF seed natijalarini yig'ish. python aggregate_t1.py <outputs/t1 dir>"""
import glob, json, os, sys
import numpy as np
from sklearn.metrics import precision_recall_curve
rs = []
for f in sorted(glob.glob(os.path.join(sys.argv[1], "stgnf_seed*.json"))):
    d = json.load(open(f))
    z = np.load(f.replace(".json", ".npz"))
    y = 1 - z["gt_normal"]; s = -z["score_normality"]
    p, r, t = precision_recall_curve(y, s)
    d["max_precision_any_recall>=0.05"] = float(p[:-1][r[:-1] >= 0.05].max())
    # klip darajasi: klipda o'g'irlik bormi (xuddi alert kabi) - bu yerda kadrlar ketma-ket, klip chegarasi npz'da yo'q
    rs.append(d)
keys = ["auc_roc_reported_style", "auc_pr_normal_class_reported_style", "ap_abnormal", "max_precision_any_recall>=0.05"]
out = {"seeds": [r["seed"] for r in rs], "per_seed": rs}
for k in keys:
    v = np.array([r[k] for r in rs]); out[k] = {"mean": round(float(v.mean()), 4), "std": round(float(v.std(ddof=1)), 4) if len(v) > 1 else None,
                                                "min": round(float(v.min()), 4), "max": round(float(v.max()), 4)}
for p in ("0.5", "0.7", "0.9"):
    v = np.array([r["recall_at_precision"][p] for r in rs]); out["recall_at_precision_" + p] = {"mean": round(float(v.mean()), 4), "max": round(float(v.max()), 4)}
json.dump(out, open(os.path.join(sys.argv[1], "t1_summary.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "per_seed"}, indent=1))
for r in rs:
    print(r["seed"], round(r["auc_roc_reported_style"], 4), round(r["auc_pr_normal_class_reported_style"], 4), round(r["ap_abnormal"], 4), r["recall_at_precision"], round(r["max_precision_any_recall>=0.05"], 3))
