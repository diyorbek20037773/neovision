# Har videodan 0.5 s qadam bilan kadr; model topgan ramkalar chiziladi; topilmali kadrlar kontakt varaqqa.
import sys, cv2, numpy as np
sys.path.insert(0, 'train')  # poc/ dan ishga tushiring
from eval_real import CASES
from ultralytics import YOLO
m = YOLO(sys.argv[1]); out = sys.argv[2]; conf = float(sys.argv[3]) if len(sys.argv) > 3 else 0.25
tiles = []
for v, (path, t0, t1) in CASES.items():
    cap = cv2.VideoCapture(path); fps = cap.get(5); n = int(cap.get(7)); dur = n / fps
    for t in np.arange(0.25, dur, 0.5):
        cap.set(1, int(t * fps)); ok, fr = cap.read()
        if not ok: continue
        r = m.predict(fr, imgsz=640, conf=conf, device=0, verbose=False)[0]
        if r.boxes is None or not len(r.boxes): continue
        for b, c, p in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.int().tolist(), r.boxes.conf.tolist()):
            col = (0, 0, 255) if c == 0 else (0, 255, 0)
            x1, y1, x2, y2 = map(int, b); cv2.rectangle(fr, (x1, y1), (x2, y2), col, 3)
            cv2.putText(fr, f"{'bag' if c == 0 else 'item'} {p:.2f}", (x1, max(20, y1 - 6)), 0, 0.9, col, 2)
        win = '*' if t0 <= t <= t1 else ''
        im = cv2.resize(fr, (400, int(400 * fr.shape[0] / fr.shape[1])))
        im = cv2.resize(im, (400, 300))
        cv2.putText(im, f"{v} {t:.1f}s{win}", (6, 24), 0, 0.8, (0, 255, 255), 2); tiles.append(im)
print(len(tiles), "kadr")
tiles = tiles[:48]
while len(tiles) % 6: tiles.append(np.zeros((300, 400, 3), np.uint8))
cv2.imwrite(out, np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)]))
