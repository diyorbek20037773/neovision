import cv2, json, re, sys, time, torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
M='downloads/hf_qwen3_vl_2b'
proc=AutoProcessor.from_pretrained(M); model=Qwen3VLForConditionalGeneration.from_pretrained(M,dtype=torch.float16).cuda().eval()
P=('Detect objects in this store CCTV image. Find (1) every bag carried or worn by a person: backpack, handbag, shoulder bag, '
   'shopping bag; (2) every product or item held in a person\'s hand. Output a JSON list, each element '
   '{"label": "bag" or "held_item", "bbox_2d": [x1, y1, x2, y2]}. Output [] if none.')
V='D:/myprojects/HAVAS/dashboard/real_shoplifting_cases/video_2026-12-12_14-40-'
import os; S='outputs/qwen_probe/'; os.makedirs(S, exist_ok=True)
for name,vid,t in [('v2',43,5.0),('v3',49,4.0),('v4',53,13.5),('v1',23,14.0)]:
    cap=cv2.VideoCapture(V+f'{vid}.mp4'); cap.set(cv2.CAP_PROP_POS_MSEC,t*1000); ok,fr=cap.read()
    H,W=fr.shape[:2]; im=Image.fromarray(cv2.cvtColor(fr,cv2.COLOR_BGR2RGB))
    msgs=[{"role":"user","content":[{"type":"image","image":im},{"type":"text","text":P}]}]
    inp=proc.apply_chat_template(msgs,tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors="pt").to(model.device)
    t0=time.time()
    with torch.no_grad(): o=model.generate(**inp,max_new_tokens=300,do_sample=False)
    txt=proc.batch_decode(o[:,inp['input_ids'].shape[1]:],skip_special_tokens=True)[0]
    print(name,f'{time.time()-t0:.1f}s',txt.replace('\n',' ')[:400])
    for m in re.finditer(r'"label":\s*"(\w+)",\s*"bbox_2d":\s*\[([\d\s,.]+)\]',txt):
        x1,y1,x2,y2=[float(v) for v in m.group(2).split(',')]
        x1,x2=x1*W/1000,x2*W/1000; y1,y2=y1*H/1000,y2*H/1000
        col=(61,200,255) if m.group(1)=='bag' else (212,230,42)
        cv2.rectangle(fr,(int(x1),int(y1)),(int(x2),int(y2)),col,3); cv2.putText(fr,m.group(1),(int(x1),int(y1)-5),0,0.8,col,2)
    cv2.imwrite(S+f'qwen_{name}.jpg',cv2.resize(fr,(W*480//max(W,H),H*480//max(W,H))))
