# Neo Vision — PoC

Do'konda yashirish harakatini mavjud CCTV kameralardan aniqlash bo'yicha isbot (PoC) kodi.
Alert faqat xatti-harakatga qarab beriladi: pose, zonalar va sumka/tovar detektori. Odamning tashqi ko'rinishi hisobga olinmaydi.
Alert yo'lida VLM yo'q. VLM (Qwen3-VL) faqat oflayn, o'qitish ma'lumotini belgilash uchun ishlatiladi.

**Holat:** prototip. Aniqlik hali isbotlanmagan: sinovlar oz sonli ochiq va real videolarda o'tkazilgan.

## Tuzilma
| Papka | Nima |
|---|---|
| `pipeline/` | Asosiy pipeline: YOLO26-pose + BoT-SORT → zona qoidalari → hodisalar va risk. Ixtiyoriy sumka/tovar detektori: COCO, o'z modelimiz yoki YOLOE-26 prompt-free, `--bag-trigger` bilan |
| `train/` | Avtomatik belgilash (Qwen3-VL / YOLOE o'qituvchi + pose filtri), Qwen bilan ikkinchi tekshiruv, lokal annotator (faqat 127.0.0.1), dataset, o'qitish, real videoda sinov. Qo'llanma: `train/README.md` |
| `bench/` | RTX 3050 6GB da tezlik o'lchovlari (decode, pose, ko'p oqim) |
| `reid/` | OSNet ReID va tracker sozlamalari sinovi |
| `t1/`, `t2/`, `t4/` | Muqobil yondashuvlar sinovi: STG-NF (pose anomaliya), VideoMAE, Qwen-VL |

## Yuklanmaydigan narsalar
`.gitignore` oq ro'yxat asosida ishlaydi: repoga faqat kod tushadi. Quyidagilar yuklanmaydi:
- videolar, kadrlar, datasetlar;
- model og'irliklari (`*.pt`);
- natijalar;
- kalitlar.

Kerakli modellar (Ultralytics `yolo26s-pose.pt`, `yolo26n.pt`, `yoloe-26l-seg-pf.pt`) `models/` papkasiga alohida yuklanadi.

## Muhit
Python 3.11+, `ultralytics` 8.4.x, `torch` (CUDA), `opencv-python`, `transformers` (faqat `train/autolabel_qwen.py` va `train/verify_labels_qwen.py` uchun).

## Uchinchi tomon kodi
`reid/osnet_model.py` — torchreid (MIT) dan olingan, manba fayl boshida ko'rsatilgan.
