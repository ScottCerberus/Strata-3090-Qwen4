# Stops the server start.ps1 started on this port, and only that one.
param([int]$Port = 8080)
$f = Join-Path $PSScriptRoot "running-$Port.pid"
if (-not (Test-Path -LiteralPath $f)) { Write-Host "Nothing was started on port $Port."; exit 0 }
$id = [int](Get-Content -LiteralPath $f); $p = Get-CimInstance Win32_Process -Filter "ProcessId=$id"
if ($p -and $p.CommandLine -and $p.CommandLine.Contains("$PSScriptRoot\control\")) { & taskkill /PID $id /T /F | Out-Null; Write-Host 'Stopped.' } else { Write-Host 'It was not running.' }
Remove-Item -LiteralPath $f
