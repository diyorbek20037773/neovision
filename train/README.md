# Neo Vision — belgilash va o'qitish vositalari (`poc/train/`)

Maqsad: tayyor COCO modeli ko'rmagan ikkita narsani topadigan o'z detektorimiz.
- `0 bag`: sumka, ryukzak, paket, qo'l sumkasi (odamda).
- `1 held_item`: qo'ldagi kichik tovar (shokolad, banka, quti, shisha).

Pipeline'da yangi qoidalar bor, hozircha soya rejimida (risk qo'shmaydi):
- `ITEM_IN_HAND`: bilak yonida tovar ko'rindi.
- `ITEM_CONCEALED`: tovar qo'lda edi, keyin qo'l tanaga yoki sumkaga bordi.
- `ITEM_GONE_AFTER_CONCEAL`: shundan keyin qo'lda tovar ko'rinmayapti.

## Ish tartibi
```
# 1. Avtomatik belgilash (o'qituvchi: lokal Qwen3-VL-2B + pose filtri; faqat oflayn, alert yo'lida emas)
python train/autolabel_qwen.py --src havas_vitrina "D:/havas_export/vitrina/*.mp4" --per-video 20
#    yoki YOLOE-26 o'qituvchi (models/yoloe-26l-seg-pf.pt yuklangach):
python train/autolabel.py --src havas_vitrina "D:/havas_export/vitrina/*.mp4" --every 1.0

# 1b. Belgilarni Qwen bilan ikkinchi tekshirish (kesilgan ramka -> ha/yo'q; asl belgilar labels_raw/ da qoladi)
python train/verify_labels_qwen.py --data data/neo_v1 --thr-bag 0.6 --thr-item 0.85

# 2. Ko'z bilan tekshirish
python train/preview.py --data data/neo_v1 --src havas_vitrina --only-labeled --out preview.jpg

# 3. Annotatorda tuzatish (brauzer: http://127.0.0.1:8765, faqat lokal)
python train/annotator/server.py --data data/neo_v1
#    Sichqoncha bilan ramka chizish · 1/2 sinf · Del o'chirish · Enter tasdiqlash · S yaroqsiz

# 4. Dataset (video bo'yicha bo'lish, leakage yo'q) va o'qitish
python train/build_dataset.py                 # yoki --only-reviewed (faqat tasdiqlanganlar)
python train/train.py --epochs 40 --name neo_det_v3

# 5. 4 ta real videoda sinov (o'qitishda ishlatilmagan)
python train/eval_real.py --model runs/train/neo_det_v3/weights/best.pt

# 6. Pipeline'da
python pipeline/havas_pipeline.py ... --bag-model runs/train/neo_det_v3/weights/best.pt --bag-classes 0 --item-class 1
#    Hozircha eng yaxshisi — tayyor YOLOE-26l prompt-free (o'qitishsiz), faqat kerak bo'lganda ishlaydi:
python pipeline/havas_pipeline.py ... --bag-model models/yoloe-26l-seg-pf.pt --bag-classes auto --item-classes auto \
    --bag-conf 0.25 --item-conf 0.25 --bag-trigger
```

## Muhim
- Havas'ning o'z kamerasidan olingan yozuvlarsiz model Havas'da ishonchli ishlamaydi. Ochiq datalar boshqa do'konlardan va boshqa burchakdan olingan.
- O'qituvchi model ham xato qiladi:
  - MERL va Shoplifting 2.0 manbalarida "sumka" belgilari yaroqsiz chiqdi (savat, butun odam), shuning uchun olib tashlandi;
  - shu sababli annotatorda inson tekshiruvi shart.
- Fayllar: `data/neo_v1/` (images, labels, meta, review.json, splits, data.yaml), `runs/train/<name>/`.
