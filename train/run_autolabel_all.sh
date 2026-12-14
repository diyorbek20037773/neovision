#!/bin/bash
# Barcha lokal manbalarni Qwen3-VL bilan belgilash (ketma-ket). Havas'ning 4 ta real sinov videosi KIRMAYDI.
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
D=downloads/hf_tcc_shoplifting
$PY train/autolabel_qwen.py --src mnnit "$D/Shoplifting - MNNIT/*/*.mp4" --per-video 3 --batch 6
$PY train/autolabel_qwen.py --src sd2 "$D/Shoplifting Dataset 2.0/*/*.mp4" --per-video 2 --batch 6
$PY train/autolabel_qwen.py --src merl "downloads/merl_shopping/*.mp4" --per-video 12 --batch 6
$PY train/autolabel_qwen.py --src dcsass "$D/DCSASS_Dataset/*/*.mp4" --per-video 1 --max-videos 100 --batch 6
$PY train/autolabel_qwen.py --src stock "downloads/stock/*.mp4" --per-video 2 --batch 6
echo ALL_DONE
