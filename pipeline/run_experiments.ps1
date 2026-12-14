# Prototip pipeline tajribalari (har biri GPU log bilan).
$ErrorActionPreference = "Continue"
$poc = "d:\myprojects\HAVAS\poc"
Set-Location "$poc\models"
$R = "$poc\bench\run_with_gpulog.ps1"
$P = "$poc\pipeline\havas_pipeline.py"
$retail = "$poc\downloads\wikimedia_commons\retail_store_cctv_3mp.webm"

Write-Output "=== retail yolo26n-pose (video yozilmaydi)"
& $R -Tag pipeline_retail_yolo26n $P --video $retail --config "$poc\pipeline\zones_retail_cctv.json" --model yolo26n-pose.pt --out-dir "$poc\outputs\pipeline_retail_cctv_yolo26n" --no-video
Write-Output "=== retail yolo26s-pose + BoT-SORT ReID (video yoziladi)"
& $R -Tag pipeline_retail_yolo26s_reid $P --video $retail --config "$poc\pipeline\zones_retail_cctv.json" --model yolo26s-pose.pt --tracker "$poc\pipeline\botsort_static_reid.yaml" --out-dir "$poc\outputs\pipeline_retail_cctv_reid"
foreach ($v in @("27_1", "30_1")) {
  Write-Output "=== MERL $v yolo26s-pose"
  & $R -Tag "pipeline_merl_$v" $P --video "$poc\downloads\merl_shopping\${v}_crop.mp4" --config "$poc\pipeline\zones_merl_topdown.json" --model yolo26s-pose.pt --out-dir "$poc\outputs\pipeline_merl_$v"
  & "$poc\.venv\Scripts\python.exe" "$poc\pipeline\tools\eval_merl.py" "$poc\downloads\merl_shopping\labels\Labels_MERL_Shopping_Dataset\${v}_label.mat" "$poc\outputs\pipeline_merl_$v\events.json" | Out-File -Encoding utf8 "$poc\outputs\pipeline_merl_$v\eval.json"
}
Write-Output "=== ALL DONE"

