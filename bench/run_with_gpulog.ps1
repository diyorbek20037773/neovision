# Ishlatish: run_with_gpulog.ps1 -Tag <nom> <python args...>
# 1) nvidia-smi ni har 500 ms da poc\outputs\gpu_log_<Tag>.csv ga yozadi.
# 2) "Begona" jarayonlarni (bench\ skriptlaridan boshqa python, ffmpeg) har 2 s da poc\outputs\foreign_<Tag>.txt ga yozadi.
#    Windows WDDM rejimida nvidia-smi --query-compute-apps jarayonlarni ko'rsatmaydi, shuning uchun shu usul.
#    Fayl bo'sh bo'lsa = o'lchov "toza", aks holda "band".
param([Parameter(Mandatory=$true)][string]$Tag, [Parameter(ValueFromRemainingArguments=$true)][string[]]$PyArgs)
$poc = "d:\myprojects\HAVAS\poc"
$log = "$poc\outputs\gpu_log_$Tag.csv"
$foreign = "$poc\outputs\foreign_$Tag.txt"
Set-Content -Path $foreign -Value $null
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader | Out-File -Append -Encoding utf8 "$poc\outputs\compute_apps_$Tag.txt"
$smi = Start-Process -FilePath "nvidia-smi" -ArgumentList "--query-gpu=timestamp,utilization.gpu,memory.used,clocks.sm,power.draw,temperature.gpu,pstate --format=csv -lms 500" -RedirectStandardOutput $log -NoNewWindow -PassThru
$job = Start-Job -ArgumentList $foreign -ScriptBlock {
  param($out)
  while ($true) {
    Get-CimInstance Win32_Process | Where-Object {
      ($_.Name -match '^(python|ffmpeg)') -and ($_.CommandLine -notmatch '\\bench\\') -and ($_.CommandLine -notmatch 'imageio_ffmpeg.*-version')
    } | ForEach-Object { "$(Get-Date -Format HH:mm:ss) $($_.ProcessId) $($_.CommandLine)" } | Out-File -Append -Encoding utf8 $out
    Start-Sleep -Seconds 2
  }
}
Start-Sleep -Milliseconds 1500
& "$poc\.venv\Scripts\python.exe" @PyArgs
$code = $LASTEXITCODE
Start-Sleep -Milliseconds 1000
Stop-Process -Id $smi.Id -Force
Stop-Job $job; Remove-Job $job -Force
exit $code
