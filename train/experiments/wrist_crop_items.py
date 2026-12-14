# Bilak atrofini kesib, YOLOE (faqat do'kon tovari sinflari) bilan tovar qidirish. Oynadan 3 s oldin -> 1 s keyin.
import sys, cv2, numpy as np, json
sys.path.insert(0, 'train')  # poc/ dan ishga tushiring
from eval_real import CASES
from common import is_retail_item
from ultralytics import YOLO
pose = YOLO('models/yolo26s-pose.pt'); ye = YOLO('models/yoloe-26l-seg-pf.pt')
item_ids = [i for i, n in ye.names.items() if is_retail_item(n)]
SIDE = float(sys.argv[1]) if len(sys.argv) > 1 else 0.35
tiles, rows = [], []
for v, (path, t0, t1) in CASES.items():
    cap = cv2.VideoCapture(path); fps = cap.get(5)
    for t in np.arange(max(0, t0 - 3), t1 + 1, 0.25):
        cap.set(1, int(t * fps)); ok, fr = cap.read()
        if not ok: continue
        H, W = fr.shape[:2]
        rp = pose.predict(fr, imgsz=640, conf=0.35, device=0, verbose=False, classes=[0])[0]
        if rp.boxes is None: continue
        for bx, k in zip(rp.boxes.xyxy.cpu().numpy(), rp.keypoints.data.cpu().numpy()):
            ph = bx[3] - bx[1]; s = int(SIDE * ph)
            for j, side in ((9, 'L'), (10, 'R')):
                if k[j][2] < 0.3: continue
                wx, wy = k[j][:2]
                x1, y1 = int(max(0, wx - s / 2)), int(max(0, wy - s / 2)); x2, y2 = int(min(W, wx + s / 2)), int(min(H, wy + s / 2))
                c = fr[y1:y2, x1:x2]
                if c.size == 0 or min(c.shape[:2]) < 16: continue
                r = ye.predict(c, imgsz=320, conf=0.15, device=0, verbose=False, classes=item_ids)[0]
                det = []
                cc = cv2.resize(c, (220, 220))
                sx, sy = 220 / c.shape[1], 220 / c.shape[0]
                for b, ci, p in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.int().tolist(), r.boxes.conf.tolist()):
                    if (b[2] - b[0]) * (b[3] - b[1]) > 0.6 * c.shape[0] * c.shape[1]: continue
                    det.append((ye.names[ci], round(p, 2)))
                    cv2.rectangle(cc, (int(b[0] * sx), int(b[1] * sy)), (int(b[2] * sx), int(b[3] * sy)), (0, 255, 0), 2)
                    cv2.putText(cc, f"{ye.names[ci][:12]} {p:.2f}", (int(b[0] * sx), max(12, int(b[1] * sy) - 3)), 0, 0.45, (0, 255, 0), 1)
                win = t0 <= t <= t1
                rows.append(dict(v=v, t=round(float(t), 2), wr=side, win=bool(win), det=det))
                if det:
                    cv2.putText(cc, f"{v} {t:.2f}{'*' if win else ''} {side}", (4, 212), 0, 0.5, (0, 255, 255), 2); tiles.append(cc)
json.dump(rows, open('outputs/wrist_crop_rows.json', 'w'))
for v in CASES:
    r = [x for x in rows if x['v'] == v]
    w = [x for x in r if x['win']]; nw = [x for x in r if not x['win']]
    print(v, 'oynada', sum(bool(x['det']) for x in w), '/', len(w), ' oynadan tashqari', sum(bool(x['det']) for x in nw), '/', len(nw))
print(len(tiles), 'topilmali bo\'lak')
tiles = tiles[:64]
while len(tiles) % 8: tiles.append(np.zeros((220, 220, 3), np.uint8))
if tiles: cv2.imwrite('outputs/wrist_crop_sheet.jpg', np.vstack([np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)]))
