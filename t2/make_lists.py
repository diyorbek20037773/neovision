"""T2 klip ro'yxatlari: path,label,group. python make_lists.py <hf_tcc_shoplifting dir> <merl dir> <out dir>"""
import csv, glob, os, sys
src, merl, out = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out, exist_ok=True)
def w(name, rows):
    with open(os.path.join(out, name), "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f); wr.writerow(["path", "label", "group"]); wr.writerows(rows)
    print(name, len(rows), "pos", sum(int(r[1]) for r in rows))
d = os.path.join(src, "DCSASS_Dataset"); rows = []
for name, _, lab in csv.reader(open(os.path.join(d, "Shoplifting.csv"), encoding="utf-8")):
    vid = name.rsplit("_", 1)[0]
    p = os.path.join(d, vid + ".mp4", name + ".mp4")
    if os.path.exists(p):
        rows.append([p, int(lab), vid])
w("dcsass.csv", rows)
d = os.path.join(src, "Shoplifting - MNNIT")
w("mnnit.csv", [[p, 1 if os.sep + "Shoplifting" + os.sep in p else 0, os.path.basename(p)]
                for p in sorted(glob.glob(os.path.join(d, "*", "*"))) if p.lower().endswith((".mp4", ".avi", ".mov"))])
d = os.path.join(src, "Shoplifting Dataset 2.0"); rows = []; rows_sl = []
for p in sorted(glob.glob(os.path.join(d, "*", "*"))):
    if not p.lower().endswith((".mp4", ".avi", ".mov")):
        continue
    cls = os.path.basename(os.path.dirname(p))
    if cls == "see and let":
        rows_sl.append([p, 0, cls])
    else:
        rows.append([p, 1 if cls == "shoplifting" else 0, cls])
w("sl2.csv", rows); w("sl2_seeandlet.csv", rows_sl)
w("merl.csv", [[p, 0, os.path.basename(p)] for p in sorted(glob.glob(os.path.join(merl, "*_crop.mp4")))])
