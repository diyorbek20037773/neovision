# Uzoq (barqaror holat) 14 oqim o'lchovi: 600 qadam x 14 = 8400 kadr (~1 daqiqa), toza GPU kutiladi.
$ErrorActionPreference = "Continue"
$poc = "d:\myprojects\HAVAS\poc"
Set-Location "$poc\models"
$v1 = "$poc\downloads\ultralytics_assets\queue-management-compressed.mp4"
$v2 = "$poc\downloads\ultralytics_assets\People-counting-compressed.mp4"
$R = "$poc\bench\run_with_gpulog.ps1"
$W = "$poc\bench\wait_clean.ps1"
$static = "$poc\pipeline\botsort_static.yaml"
foreach ($m in @("yolo26n-pose", "yolo26s-pose")) {
  foreach ($bs in @(7, 14)) {
    $tag = "sustained_multi14_${m}_b$bs"
    $w = & $W -MaxMinutes 15
    Write-Output "=== $tag [$w]"
    & $R -Tag $tag "$poc\bench\bench_multistream.py" --videos $v1 $v2 --model "$m.pt" --streams 14 --batch $bs --steps 600 --tracker $static --out "$poc\outputs\bench_sustained\$tag.json"
  }
}
Write-Output "=== ALL DONE"
