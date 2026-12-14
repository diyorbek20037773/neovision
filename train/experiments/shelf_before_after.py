# HOT_ZONE_TAKE paytidagi bilak joyi atrofida javonni "oldin" va "keyin" (odam u joyni to'smagan kadr) solishtirish.
import sys, csv, cv2, numpy as np
sys.path.insert(0, 'train')  # poc/ dan ishga tushiring
from eval_real import CASES
from ultralytics import YOLO
pose = YOLO('models/yolo26s-pose.pt')
def persons(fr):
    r = pose.predict(fr, imgsz=640, conf=0.3, device=0, verbose=False, classes=[0])[0]
    return [] if r.boxes is None else list(zip(r.boxes.xyxy.cpu().numpy(), r.keypoints.data.cpu().numpy()))
def frame(cap, fps, t):
    cap.set(1, int(t * fps)); ok, f = cap.read(); return f if ok else None
def free(ps, box):  # hech kim (kengaytirilgan) bu kvadratni to'smaydi
    x1, y1, x2, y2 = box
    for b, _ in ps:
        if not (b[2] < x1 or b[0] > x2 or b[3] < y1 or b[1] > y2): return False
    return True
tiles = []
for v, (path, t0, t1) in CASES.items():
    cap = cv2.VideoCapture(path); fps = cap.get(5); dur = cap.get(7) / fps
    ev = [r for r in csv.DictReader(open(f'outputs/real_yoloe/{v}/events.csv')) if r['event'] == 'HOT_ZONE_TAKE']
    for r in ev:
        t = float(r['t_sec']); side = r['detail'].split()[-1]
        f = frame(cap, fps, t); ps = persons(f)
        if not ps: continue
        b, k = max(ps, key=lambda p: (p[0][2] - p[0][0]) * (p[0][3] - p[0][1]))
        j = 9 if side == 'L' else 10
        wx, wy = k[j][:2]; s = 0.22 * (b[3] - b[1]); H, W = f.shape[:2]
        box = (int(max(0, wx - s)), int(max(0, wy - s)), int(min(W, wx + s)), int(min(H, wy + s)))
        before = after = None
        for tb in np.arange(t - 0.4, max(0, t - 6), -0.4):
            fb = frame(cap, fps, tb)
            if fb is not None and free(persons(fb), box): before = (tb, fb); break
        for ta in np.arange(t + 0.8, min(dur, t + 8), 0.4):
            fa = frame(cap, fps, ta)
            if fa is not None and free(persons(fa), box): after = (ta, fa); break
        x1, y1, x2, y2 = box
        def crop(fr): return cv2.resize(fr[y1:y2, x1:x2], (200, 200))
        if before is None or after is None:
            print(v, t, side, 'bo\'sh kadr topilmadi', 'oldin' if before is None else '', 'keyin' if after is None else ''); continue
        cb, ca = crop(before[1]), crop(after[1])
        d = float(np.mean(cv2.absdiff(cv2.GaussianBlur(cb, (5, 5), 0), cv2.GaussianBlur(ca, (5, 5), 0))))
        print(v, f"take {t}s {side}: oldin {before[0]:.1f}s, keyin {after[0]:.1f}s, farq {d:.1f}")
        lab = np.zeros((30, 400, 3), np.uint8); cv2.putText(lab, f"{v} {t}s {side} d={d:.1f}", (4, 22), 0, 0.65, (0, 255, 255), 2)
        tiles.append(np.vstack([lab, np.hstack([cb, ca])]))
while len(tiles) % 4: tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite('outputs/shelf_diff_sheet.jpg', np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]))
