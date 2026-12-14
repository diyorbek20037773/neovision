"""PoseLift Drive fayllarini drive.usercontent.google.com/download orqali yuklaydi (gdown 'uc?id' bloklanganda).
python fetch_poselift_direct.py <listing.txt> <out_root>. Pickle_files o'tkazib yuboriladi."""
import os, sys, time, requests
listing, root = sys.argv[1], os.path.abspath(sys.argv[2])
S = requests.Session()
items = []
for line in open(listing, encoding="utf-8"):
    parts = line.strip().split(" ", 1)
    if len(parts) != 2 or len(parts[0]) < 20:
        continue
    fid, rel = parts[0], parts[1].replace("\\", "/")
    if rel.startswith("Pickle_files/"):
        continue
    items.append((rel, fid))
ok = fail = 0
for rel, fid in sorted(items):
    dst = os.path.abspath(os.path.join(root, rel))
    if not dst.startswith(root + os.sep):
        continue
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        continue
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    done = False
    for attempt in range(4):
        try:
            r = S.get("https://drive.usercontent.google.com/download",
                      params={"id": fid, "export": "download", "confirm": "t"}, timeout=120, stream=True)
            ct = r.headers.get("content-type", "")
            if r.status_code == 200 and "text/html" not in ct:
                tmp = dst + ".part"
                with open(tmp, "wb") as f:
                    for ch in r.iter_content(1 << 20):
                        f.write(ch)
                os.replace(tmp, dst); done = True; break
            print("bad", attempt, rel, r.status_code, ct, flush=True)
        except Exception as e:
            print("retry", attempt, rel, str(e)[:120], flush=True)
        time.sleep(10 * (attempt + 1))
    ok += done; fail += (not done)
    if not done:
        print("FAIL", rel, flush=True)
    time.sleep(0.3)
print("ok", ok, "fail", fail, flush=True)
