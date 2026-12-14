# 3-bosqich: issiq zona sinovlari (2026-12-12). Har biri GPU log bilan.
# Ishga tushirish:  powershell -ExecutionPolicy Bypass -File d:\myprojects\HAVAS\poc\pipeline\run_hotzone_tests.ps1
# yolo26n.pt (sumka detektori) birinchi marta Ultralytics rasmiy GitHub release'dan avtomatik yuklanadi.
$ErrorActionPreference = "Continue"
$poc = "d:\myprojects\HAVAS\poc"
$py = "$poc\.venv\Scripts\python.exe"
$R = "$poc\bench\run_with_gpulog.ps1"
$P = "$poc\pipeline\havas_pipeline.py"
$O = "$poc\outputs\hotzone"
New-Item -ItemType Directory -Force $O | Out-Null
Set-Location "$poc\models"
$retail = "$poc\downloads\wikimedia_commons\retail_store_cctv_3mp.webm"
$hotcfg = "$poc\pipeline\zones_retail_cctv_hot.json"

# 1) Soxta alert sinovi: oddiy xaridorlar videosi (o'g'irlik yo'q). Eski qoida bilan 6 ta RISK_ALERT chiqqan edi.
Write-Output "=== retail: issiq zona qoidasi, sumka detektorisiz"
& $R -Tag hot_retail_nobag $P --video $retail --config $hotcfg --model yolo26s-pose.pt --out-dir "$O\retail_hot_nobag"
Write-Output "=== retail: issiq zona qoidasi + sumka detektori"
& $R -Tag hot_retail_bag $P --video $retail --config $hotcfg --model yolo26s-pose.pt --bag-model yolo26n.pt --out-dir "$O\retail_hot_bag"

# 2) Real o'g'irlik videolari: javonlar issiq deb belgilanadi. Eshik/kassa ko'rinmaydi -> faqat PREALERT va HAND_TO_BAG o'lchanadi.
$vids = @{ "v1" = "video_2026-12-12_14-40-23.mp4"; "v2" = "video_2026-12-12_14-40-43.mp4";
           "v3" = "video_2026-12-12_14-40-49.mp4"; "v4" = "video_2026-12-12_14-40-53.mp4" }
foreach ($k in ($vids.Keys | Sort-Object)) {
  & $py "$poc\pipeline\tools\make_hot_config.py" "$poc\outputs\real\zones_$k.json" "$O\zones_${k}_hot.json" --params-from $hotcfg
  Write-Output "=== real $k: issiq zona + sumka detektori"
  & $R -Tag "hot_real_$k" $P --video "D:\myprojects\HAVAS\dashboard\real_shoplifting_cases\$($vids[$k])" --config "$O\zones_${k}_hot.json" --model yolo26s-pose.pt --bag-model yolo26n.pt --out-dir "$O\real_$k"
}

# 3) Jadval
& $py "$poc\pipeline\tools\hotzone_report.py" "$poc\outputs\pipeline_retail_cctv" "$O\retail_hot_nobag" "$O\retail_hot_bag" "$O\real_v1" "$O\real_v2" "$O\real_v3" "$O\real_v4" | Out-File -Encoding utf8 "$O\summary.md"
Get-Content "$O\summary.md"
Write-Output "=== ALL DONE"
