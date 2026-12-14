# 1-bosqich benchmarklari (toza yugurish: boshqa og'ir jarayon yo'q). Har biri alohida GPU log bilan.
$ErrorActionPreference = "Continue"
$poc = "d:\myprojects\HAVAS\poc"
Set-Location "$poc\models"
$v1 = "$poc\downloads\ultralytics_assets\queue-management-compressed.mp4"
$v2 = "$poc\downloads\ultralytics_assets\People-counting-compressed.mp4"
$R = "$poc\bench\run_with_gpulog.ps1"
$B = "$poc\bench"
$O = "$poc\outputs\bench"
$static = "$poc\pipeline\botsort_static.yaml"

foreach ($m in @("yolo26n-pose", "yolo26s-pose")) {
  Write-Output "=== raw forward $m"
  & $R -Tag "raw_$m" "$B\bench_raw.py" --name $m --out "$O\raw_$m.json"
  foreach ($rep in 1..2) {
    Write-Output "=== single-stream $m rep$rep"
    & $R -Tag "single_${m}_r$rep" "$B\bench_pose.py" --video $v1 --model "$m.pt" --batch 1 4 8 16 --iters 400 --track --tracker $static --out "$O\single_${m}_r$rep.json"
  }
  foreach ($rep in 1..3) {
    foreach ($bs in @(7, 14)) {
      Write-Output "=== multistream 14x $m batch $bs rep$rep (botsort static)"
      & $R -Tag "multi14_${m}_b${bs}_r$rep" "$B\bench_multistream.py" --videos $v1 $v2 --model "$m.pt" --streams 14 --batch $bs --steps 150 --tracker $static --decode-test --out "$O\multi14_${m}_b${bs}_r$rep.json"
    }
  }
  Write-Output "=== multistream 14x $m batch 14 default botsort (GMC sparseOptFlow)"
  & $R -Tag "multi14_${m}_b14_gmc" "$B\bench_multistream.py" --videos $v1 $v2 --model "$m.pt" --streams 14 --batch 14 --steps 100 --tracker botsort.yaml --out "$O\multi14_${m}_b14_gmc.json"
  Write-Output "=== multistream 14x $m batch 14 no tracking"
  & $R -Tag "multi14_${m}_b14_notrack" "$B\bench_multistream.py" --videos $v1 $v2 --model "$m.pt" --streams 14 --batch 14 --steps 150 --no-track --out "$O\multi14_${m}_b14_notrack.json"
}
Write-Output "=== ALL DONE"
