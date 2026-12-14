"""Benchmark JSON + GPU log + begona jarayon loglaridan markdown jadvallar.

python summarize.py <bench_dir> <log_dir> [sarlavha]
  bench_dir: *.json (masalan outputs\bench yoki outputs\bench_busy)
  log_dir:   gpu_log_<tag>.csv va foreign_<tag>.txt joylashgan papka
Har o'lchov "toza" (foreign_<tag>.txt bo'sh) yoki "band" deb belgilanadi; jadvalda mediana.
"""
import csv
import glob
import json
import os
import re
import statistics as stx
import sys
from collections import defaultdict


def gpu_stats(log_dir, tag):
    p = os.path.join(log_dir, f"gpu_log_{tag}.csv")
    if not os.path.exists(p):
        return None
    util, mem, clk = [], [], []
    with open(p, encoding="utf-8", errors="ignore") as f:
        r = csv.reader(f)
        next(r, None)
        for row in r:
            try:
                u = float(row[1].strip().rstrip("%").strip())
                mm = float(row[2].strip().split()[0])
                c = float(row[3].strip().split()[0]) if len(row) > 3 else None
            except (IndexError, ValueError):
                continue
            util.append(u)
            mem.append(mm)
            clk.append(c)
    if not util:
        return None
    act = [i for i, u in enumerate(util) if u > 0]
    ca = [clk[i] for i in act if clk[i] is not None]
    return {"util_max": max(util), "util_mean_active": stx.mean(util[i] for i in act) if act else 0.0,
            "mem_max": max(mem), "clk_mean_active": stx.mean(ca) if ca else None,
            "clk_max": max((c for c in clk if c is not None), default=None)}


def is_clean(log_dir, tag):
    p = os.path.join(log_dir, f"foreign_{tag}.txt")
    if not os.path.exists(p):
        return None  # noma'lum (eski o'lchov, monitor yo'q edi)
    return os.path.getsize(p) < 8


def agg_g(gs):
    gs = [g for g in gs if g]
    if not gs:
        return "- | - | -"
    um = max(g["util_max"] for g in gs)
    ua = stx.median(g["util_mean_active"] for g in gs)
    mm = max(g["mem_max"] for g in gs)
    ck = [g["clk_mean_active"] for g in gs if g["clk_mean_active"]]
    cm = max((g["clk_max"] for g in gs if g["clk_max"]), default=None)
    c = f"{stx.median(ck):.0f} / {cm:.0f}" if ck and cm else "-"
    return f"{um:.0f} / {ua:.0f} | {mm:.0f} | {c}"


def fmt_runs(vals, flags):
    return " / ".join(f"{v:.1f}{'' if f else '*'}" if f is not None else f"{v:.1f}?" for v, f in zip(vals, flags))


def main():
    bench_dir, log_dir = sys.argv[1], sys.argv[2]
    title = sys.argv[3] if len(sys.argv) > 3 else ""
    raw, single, multi = defaultdict(list), defaultdict(list), defaultdict(list)
    for p in sorted(glob.glob(os.path.join(bench_dir, "*.json"))):
        tag = os.path.splitext(os.path.basename(p))[0]
        d = json.load(open(p))
        key = re.sub(r"_r\d+$", "", tag)
        item = (d, gpu_stats(log_dir, tag), is_clean(log_dir, tag))
        if tag.startswith("raw_"):
            raw[key].append(item)
        elif "predict" in d:
            single[key].append(item)
        elif "streams" in d:
            multi[key].append(item)
    print(f"## {title}\n")
    print("Belgilar: qiymatdan keyin `*` = o'sha takrorda begona jarayon (GPU/CPU band) qayd etilgan; `?` = monitor yo'q.\n")

    print("### A. Faqat model forward (pre/post-processing'siz), kirish 384x640, FP16\n")
    print("| model | backend | batch | ms/kadr (takrorlar) | ms/kadr mediana | kadr/s mediana | GPU util max/o'rt(faol) % | GPU mem max MiB | SM MHz o'rt(faol)/max |")
    print("|---|---|---|---|---|---|---|---|---|")
    for k, runs in raw.items():
        n = len(runs[0][0]["results"])
        for i in range(n):
            r0 = runs[0][0]["results"][i]
            ms = [d["results"][i]["ms_per_frame"] for d, _, _ in runs]
            fl = [c for _, _, c in runs]
            print(f"| {runs[0][0]['model']} | {r0['backend'].split(' ')[0]} | {r0['batch']} | {fmt_runs(ms, fl)} | "
                  f"{stx.median(ms):.2f} | {1000 / stx.median(ms):.0f} | {agg_g([g for _, g, _ in runs])} |")

    print("\n### B. Bitta oqim: ultralytics predict()/track() (pre+infer+post), 720p kirish, FP16\n")
    print("| model | rejim | ms/kadr (takrorlar) | ms/kadr mediana | kadr/s mediana | inference ms mediana | GPU util max/o'rt(faol) % | GPU mem max MiB | SM MHz o'rt(faol)/max |")
    print("|---|---|---|---|---|---|---|---|---|")
    for k, runs in single.items():
        fl = [c for _, _, c in runs]
        gg = agg_g([g for _, g, _ in runs])
        for i, pr in enumerate(runs[0][0]["predict"]):
            ms = [d["predict"][i]["e2e_ms_per_frame"] for d, _, _ in runs]
            inf = [d["predict"][i]["speed_ms_per_image_median"]["inference"] for d, _, _ in runs]
            print(f"| {runs[0][0]['model']} | predict batch {pr['batch']} | {fmt_runs(ms, fl)} | {stx.median(ms):.2f} | "
                  f"{1000 / stx.median(ms):.0f} | {stx.median(inf):.2f} | {gg} |")
        ms = [d["track"]["e2e_ms_per_frame"] for d, _, _ in runs]
        inf = [d["track"]["speed_ms_median"]["inference"] for d, _, _ in runs]
        print(f"| {runs[0][0]['model']} | track batch 1 (BoT-SORT, GMC yo'q) | {fmt_runs(ms, fl)} | {stx.median(ms):.2f} | "
              f"{1000 / stx.median(ms):.0f} | {stx.median(inf):.2f} | {gg} |")

    print("\n### C. 14 oqim simulyatsiyasi (720p kadrlar xotiradan, FP16, har oqimga alohida tracker)\n")
    print("| model | batch | tracker | kadr/s (takrorlar) | kadr/s mediana | 140 kadr/s ga nisbatan (mediana) | det+pose ms/qadam | tracking ms/qadam | GPU util max/o'rt(faol) % | GPU mem max MiB | SM MHz o'rt(faol)/max |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for k, runs in multi.items():
        d0 = runs[0][0]
        fps = [d["throughput_fps"] for d, _, _ in runs]
        fl = [c for _, _, c in runs]
        det = stx.median(d["detect_pose_ms_per_step_mean"] for d, _, _ in runs)
        trk = stx.median(d["tracking_ms_per_step_mean"] for d, _, _ in runs)
        trn = "yo'q" if not d0.get("tracker") else f"BoT-SORT GMC={d0.get('gmc_method')}"
        print(f"| {d0['model']} | {d0['batch']} | {trn} | {fmt_runs(fps, fl)} | {stx.median(fps):.0f} | "
              f"x{stx.median(fps) / 140:.2f} | {det:.1f} | {trk:.1f} | {agg_g([g for _, g, _ in runs])} |")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
