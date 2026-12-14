# Begona python/ffmpeg jarayonlari (bench\ dan tashqari) yo'qolguncha va GPU util 0% bo'lguncha kutadi.
# Shart ketma-ket 20 s bajarilishi kerak. Maksimal kutish: $MaxMinutes.
param([int]$MaxMinutes = 30)
$deadline = (Get-Date).AddMinutes($MaxMinutes)
$okSince = $null
while ((Get-Date) -lt $deadline) {
  $f = @(Get-CimInstance Win32_Process | Where-Object {
      ($_.Name -match '^(python|ffmpeg)') -and ($_.CommandLine -notmatch '\\bench\\') })
  $u = [int]((nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits) -replace '\s', '')
  if ($f.Count -eq 0 -and $u -le 2) {
    if (-not $okSince) { $okSince = Get-Date }
    if (((Get-Date) - $okSince).TotalSeconds -ge 20) { Write-Output "CLEAN $(Get-Date -Format HH:mm:ss)"; exit 0 }
  } else { $okSince = $null }
  Start-Sleep -Seconds 2
}
Write-Output "TIMEOUT: GPU/CPU hali band $(Get-Date -Format HH:mm:ss)"
exit 1
