# Toza benchmark: har o'lchovdan oldin wait_clean.ps1 (begona python/ffmpeg yo'q va GPU util ~0% 20 s davomida).
# Har o'lchov davomida begona jarayonlar foreign_<tag>.txt ga yoziladi (bo'sh = toza).
$ErrorActionPreference = "Continue"
$poc = "d:\myprojects\HAVAS\poc"
Set-Location "$poc\models"
$v1 = "$poc\downloads\ultralytics_assets\queue-management-compressed.mp4"
$v2 = "$poc\downloads\ultralytics_assets\People-counting-compressed.mp4"
$R = "$poc\bench\run_with_gpulog.ps1"
$W = "$poc\bench\wait_clean.ps1"
$B = "$poc\bench"
$O = "$poc\outputs\bench"
$static = "$poc\pipeline\botsort_static.yaml"

function Run-Clean([string]$tag, [string[]]$pyargs) {
  $w = & $W -MaxMinutes 15
  Write-Output "=== $tag  [$w]"
  & $R -Tag $tag @pyargs
}

foreach ($rep in 1..3) {
  foreach ($m in @("yolo26n-pose", "yolo26s-pose")) {
    Run-Clean "raw_${m}_r$rep" @("$B\bench_raw.py", "--name", $m, "--out", "$O\raw_${m}_r$rep.json")
    Run-Clean "single_${m}_r$rep" @("$B\bench_pose.py", "--video", $v1, "--model", "$m.pt", "--batch", "1", "4", "8", "16", "--iters", "300", "--track", "--tracker", $static, "--out", "$O\single_${m}_r$rep.json")
    foreach ($bs in @(7, 14)) {
      Run-Clean "multi14_${m}_b${bs}_r$rep" @("$B\bench_multistream.py", "--videos", $v1, $v2, "--model", "$m.pt", "--streams", "14", "--batch", "$bs", "--steps", "150", "--tracker", $static, "--out", "$O\multi14_${m}_b${bs}_r$rep.json")
    }
  }
}
foreach ($m in @("yolo26n-pose", "yolo26s-pose")) {
  Run-Clean "multi14_${m}_b14_gmc" @("$B\bench_multistream.py", "--videos", $v1, $v2, "--model", "$m.pt", "--streams", "14", "--batch", "14", "--steps", "100", "--tracker", "botsort.yaml", "--out", "$O\multi14_${m}_b14_gmc.json")
  Run-Clean "multi14_${m}_b14_notrack" @("$B\bench_multistream.py", "--videos", $v1, $v2, "--model", "$m.pt", "--streams", "14", "--batch", "14", "--steps", "150", "--no-track", "--out", "$O\multi14_${m}_b14_notrack.json")
}
Run-Clean "decode14" @("$B\bench_decode.py", "--src", "$poc\downloads\wikimedia_commons\retail_store_cctv_3mp.webm", "--workdir", "$poc\outputs\decode_test", "--out", "$O\decode14.json")
Write-Output "=== ALL DONE"
