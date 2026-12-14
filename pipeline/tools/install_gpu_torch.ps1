# Neo Vision: PyTorch'ni CPU versiyasidan GPU (CUDA 12.8) versiyasiga almashtirish.
# Sabab (2026-12-12 tekshiruvi): o'rnatilgan torch 2.10.0+cpu, torch.cuda.is_available() = False.
# Drayver 576.52 CUDA 12.9 gacha qo'llaydi -> cu128 wheel mos. Alohida CUDA Toolkit KERAK EMAS:
# PyTorch wheel o'z CUDA/cuDNN kutubxonalarini olib keladi.
#
# Ishga tushirish (noutbuk zaryadga ulangan bo'lsin):
#   powershell -ExecutionPolicy Bypass -File D:\myprojects\HAVAS\poc\pipeline\tools\install_gpu_torch.ps1

$ErrorActionPreference = "Continue"
$poc = "D:\myprojects\HAVAS\poc"
$log = Join-Path $poc "outputs\gpu_install.log"
New-Item -ItemType Directory -Force (Join-Path $poc "outputs") | Out-Null

Write-Host "1) Hozirgi paketlar ro'yxati -> poc\env-before.txt"
python -m pip freeze | Out-File -Encoding utf8 (Join-Path $poc "env-before.txt")

Write-Host "2) CPU torch'ni olib tashlash"
python -m pip uninstall -y torch torchvision

Write-Host "3) cu128 torch o'rnatish (avval aniq versiya, bo'lmasa oxirgisi, bo'lmasa cu126)"
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
if ($LASTEXITCODE -ne 0) {
    Write-Host "   2.10.0+cu128 topilmadi, cu128 dagi oxirgi versiya sinaladi"
    python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
}
if ($LASTEXITCODE -ne 0) {
    Write-Host "   cu128 ishlamadi, cu126 sinaladi"
    python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
}

Write-Host "4) Tekshiruv"
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'GPU YO''Q')" 2>&1 | Tee-Object -FilePath $log

Write-Host "5) YOLO pose: CPU va GPU tezligi (bir xil rasm, 50 marta)"
$bench = @'
import time, numpy as np, torch
from ultralytics import YOLO
m = YOLO(r"D:\myprojects\HAVAS\poc\models\yolo26s-pose.pt")
img = (np.random.rand(720, 1280, 3) * 255).astype("uint8")
for dev in (["cpu", 0] if torch.cuda.is_available() else ["cpu"]):
    half = dev != "cpu"
    for _ in range(5):
        m.predict(img, device=dev, imgsz=640, half=half, verbose=False)
    t = time.perf_counter()
    for _ in range(50):
        m.predict(img, device=dev, imgsz=640, half=half, verbose=False)
    ms = (time.perf_counter() - t) / 50 * 1000
    print(f"device={dev} half={half}: {ms:.1f} ms/kadr ({1000/ms:.1f} fps)")
'@
$benchPath = Join-Path $env:TEMP "neo_gpu_bench.py"
$bench | Out-File -Encoding utf8 $benchPath
python $benchPath 2>&1 | Tee-Object -FilePath $log -Append

Write-Host "Tayyor. Natija: $log . Uni poc\RESULTS-gpu.md ga ko'chiring yoki Claude'ga ayting."
