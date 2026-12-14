import sys,cv2,time,numpy as np
sys.path.insert(0,'train')  # poc/ dan ishga tushiring
from common import is_bag, is_item_candidate
from eval_real import CASES
from ultralytics import YOLO
m=YOLO('models/yoloe-26l-seg-pf.pt')
tiles=[]
for v,(path,t0,t1) in CASES.items():
    cap=cv2.VideoCapture(path); fps=cap.get(5)
    for t in np.linspace(t0,t1,4):
        cap.set(1,int(t*fps)); ok,fr=cap.read()
        if not ok: continue
        for sz in (640,960):
            s=time.time(); r=m.predict(fr,imgsz=sz,conf=0.15,device=0,verbose=False,half=True)[0]; dt=time.time()-s
            bags=[(r.names[int(c)],round(float(p),2)) for c,p in zip(r.boxes.cls,r.boxes.conf) if is_bag(r.names[int(c)])]
            print(v,round(t,1),sz,f"{dt*1000:.0f}ms","BAG:",bags[:5])
        im=fr.copy()
        for b,c,p in zip(r.boxes.xyxy.cpu().numpy(),r.boxes.cls,r.boxes.conf):
            n=r.names[int(c)]
            if is_bag(n): col=(0,0,255)
            elif is_item_candidate(n): col=(0,255,0)
            else: continue
            x1,y1,x2,y2=map(int,b); cv2.rectangle(im,(x1,y1),(x2,y2),col,2); cv2.putText(im,f"{n} {p:.2f}",(x1,max(12,y1-4)),0,0.5,col,2)
        tiles.append(cv2.resize(im,(480,270)))
rows=[np.hstack(tiles[i:i+4]) for i in range(0,len(tiles),4)]
cv2.imwrite('outputs/yoloe_real_sheet.jpg',np.vstack(rows))
