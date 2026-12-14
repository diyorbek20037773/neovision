# Birlashgan test: fonda 14 ta ffmpeg real vaqtda (-re) 720p 10 fps H.264 ni CPU'da dekodlaydi,
# shu paytda 14 oqim inference+tracking o'lchanadi. (Dekodlangan kadrlar inference'ga uzatilmaydi —
# bu faqat CPU raqobatini taqlid qiladi.)
$ErrorActionPreference = "Continue"
$poc = "d:\myprojects\HAVAS\poc"
Set-Location "$poc\models"
$ff = & "$poc\.venv\Scripts\python.exe" -c "import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())"
$clip = "$poc\outputs\decode_test\cam720p10_h264.mp4"
$v1 = "$poc\downloads\ultralytics_assets\queue-management-compressed.mp4"
$v2 = "$poc\downloads\ultralytics_assets\People-counting-compressed.mp4"
$static = "$poc\pipeline\botsort_static.yaml"
$w = & "$poc\bench\wait_clean.ps1" -MaxMinutes 10
Write-Output "wait: $w"
foreach ($cfg in @(@("yolo26n-pose", 7), @("yolo26s-pose", 14))) {
  $m = $cfg[0]; $bs = $cfg[1]
  $procs = 1..14 | ForEach-Object { Start-Process -FilePath $ff -ArgumentList "-hide_banner -loglevel error -re -threads 1 -stream_loop -1 -i `"$clip`" -t 150 -f null -" -NoNewWindow -PassThru }
  Start-Sleep -Seconds 5
  Write-Output "=== combined_${m}_b$bs (14 ffmpeg CPU decoders running: $($procs.Count))"
  & "$poc\bench\run_with_gpulog.ps1" -Tag "combined_decode_multi14_${m}_b$bs" "$poc\bench\bench_multistream.py" --videos $v1 $v2 --model "$m.pt" --streams 14 --batch $bs --steps 400 --tracker $static --out "$poc\outputs\bench_combined\combined_decode_multi14_${m}_b$bs.json"
  $alive = ($procs | Where-Object { -not $_.HasExited }).Count
  Write-Output "ffmpeg still alive at end: $alive"
  $procs | ForEach-Object { if (-not $_.HasExited) { Stop-Process -Id $_.Id -Force } }
  Start-Sleep -Seconds 5
}
Write-Output "=== ALL DONE"
