# Makes the draft model (inco.pack, 539 MB) from the two files of https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2
#   .\make-draft.ps1 -Folder "D:\Models\DFlash2"      the folder with model.safetensors and config.json
param([Parameter(Mandatory = $true)][string]$Folder)
$ErrorActionPreference = 'Stop'
$m = Join-Path $Folder 'model.safetensors'; $c = Join-Path $Folder 'config.json'; $o = Join-Path $Folder 'inco.pack'
foreach ($f in $m, $c) { if (-not (Test-Path -LiteralPath $f)) { Write-Host "Missing: $f" -ForegroundColor Yellow; exit 1 } }
& "$PSScriptRoot\control\python\python.exe" "$PSScriptRoot\control\tools\dflash2_pack.py" $m $c $o
if ($LASTEXITCODE -ne 0) { Write-Host 'The draft model could not be made.' -ForegroundColor Yellow; exit 1 }
if ((Get-FileHash -LiteralPath $o -Algorithm SHA256).Hash -eq 'E0657C2FAD14119439AD0BA683306EA5A8B4B3F1B0D8082886CDC4CF305E21D6') { Write-Host "Done, and identical to the tested file: $o" -ForegroundColor Green }
else { Write-Host "Done, but it differs from the tested file (the download may be a newer version): $o" -ForegroundColor Yellow }
