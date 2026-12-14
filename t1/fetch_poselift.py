"""PoseLift Drive papkasidan Pickle_files'dan BOSHQA hamma narsani yuklaydi (listing: id path).
python fetch_poselift.py <listing.txt> <out_root>. Avval kod (STG-NF/, Instructions.pdf), keyin Json_files.
Mavjud (bo'sh bo'lmagan) fayllar o'tkazib yuboriladi; har fayl orasida pauza, xatoda backoff."""
import os, sys, time, gdown
listing, root = sys.argv[1], os.path.abspath(sys.argv[2])
items = []
for line in open(listing, encoding="utf-8"):
    parts = line.strip().split(" ", 1)
    if len(parts) != 2 or len(parts[0]) < 20:
        continue
    fid, rel = parts[0], parts[1].replace("\\", "/")
    if rel.startswith("Pickle_files/"):
        continue
    items.append((0 if not rel.startswith("Json_files/") else 1, rel, fid))
items.sort()
ok = fail = 0
for _, rel, fid in items:
    dst = os.path.abspath(os.path.join(root, rel))
    if not dst.startswith(root + os.sep):
        print("SKIP traversal", rel, flush=True); continue
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        continue
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    done = False
    for attempt in range(4):
        try:
            r = gdown.download(id=fid, output=dst, quiet=True, use_cookies=False)
            if r and os.path.exists(dst) and os.path.getsize(dst) > 0:
                done = True; break
        except Exception as e:
            print("retry", attempt, rel, str(e)[:120], flush=True)
        time.sleep(15 * (attempt + 1))
    ok += done; fail += (not done)
    if not done:
        print("FAIL", rel, flush=True)
    time.sleep(1.0)
print("ok", ok, "fail", fail, flush=True)
