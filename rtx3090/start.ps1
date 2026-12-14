# Starts Strata-3090-Qwen4 (an unofficial fork of Strata) on an RTX 3090.  Run setup.bat once first.
#   start.bat
# Options:
#   -Model NAME         which model, when several are set up (the last one used otherwise); setup.bat and README.md give the names
#   -Port 8080          the server's port
#   -Context 131072     the longest chat in tokens, up to 1048576 (very long chats are much slower, see README.md)
#   -Pictures cpu|gpu   read pictures; needs the picture file at setup.  gpu is quicker but takes VRAM from the model
#   -Lan -ApiKey KEY    let other PCs on the network use it; a key is required
param([string]$Model, [int]$Port = 8080, [ValidateRange(4096, 1048576)][int]$Context = 131072,
      [ValidateSet('off', 'cpu', 'gpu')][string]$Pictures = 'off', [switch]$Lan, [string]$ApiKey)
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$official = 'https://github.com/Niko1221/Strata'
function Stop-Start([string]$why) { Write-Host $why -ForegroundColor Yellow; exit 1 }

if (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) { Stop-Start "Port $Port is already in use. If that is this server, it is running: http://127.0.0.1:$Port. Otherwise pick another port with -Port." }

# ---- the model setup prepared, all of it in this folder
$prepared = Join-Path $root 'prepared'; $savedFile = Join-Path $root 'settings.json'
$have = @(Get-ChildItem -LiteralPath $prepared -Directory -ErrorAction SilentlyContinue | Where-Object { Test-Path -LiteralPath "$($_.FullName)\ready.json" } | ForEach-Object Name)
if (-not $have) { Stop-Start 'No model is set up yet. Download one from huggingface.co and run setup.bat (README.md has the links and steps).' }
if (-not $Model) {
    $last = if (Test-Path -LiteralPath $savedFile) { (Get-Content -LiteralPath $savedFile -Raw -Encoding UTF8 | ConvertFrom-Json).model }
    $Model = if ($have -contains $last) { $last } else { $have[0] }
}
if ($have -notcontains $Model) { Stop-Start "The model $Model is not set up. Put its files in the models folder and run setup.bat. Set up now: $($have -join ', ')" }
$src = Get-Content -LiteralPath "$prepared\$Model\ready.json" -Raw -Encoding UTF8 | ConvertFrom-Json
function Get-FullPath([string]$p) { if ([IO.Path]::IsPathRooted($p)) { $p } else { Join-Path $root $p } }
$native = "$prepared\$Model\trunk40.gguf"; $pack = "$prepared\$Model\pack"; $ple = Get-FullPath $src.part2
$profile40 = "$prepared\expert-profile.bin"; $Draft = "$prepared\inco.pack"
foreach ($f in $native, "$pack\tokenizer", $ple, $profile40, $Draft) { if (-not (Test-Path -LiteralPath $f)) { Stop-Start "This file is missing: $f`nRun setup.bat again." } }

# ---- the card
if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) { Stop-Start "No NVIDIA driver was found. This version is for the RTX 3090; for other cards use the original Strata: $official" }
$gpu = @(& nvidia-smi '--query-gpu=index,name,memory.used' '--format=csv,noheader,nounits' | ForEach-Object {
    $f = $_ -split ',\s*'; [pscustomobject]@{ Index = [int]$f[0]; Name = $f[1].Trim(); Used = $f[2] -as [int] } } |
    Where-Object { $_.Name -match '^NVIDIA GeForce RTX 3090( Ti)?$' } | Sort-Object Used)[0]
if (-not $gpu) { Stop-Start "No RTX 3090 or RTX 3090 Ti was found. For other cards use the original Strata, which is tuned for them: $official" }
if ($gpu.Name -like '*Ti') { Write-Host 'Note: the RTX 3090 Ti is expected to work but has not been tested.' }
if ($gpu.Used -gt 1500) { Stop-Start "The $($gpu.Name) already has $($gpu.Used) MiB in use. Close the program that is using it first." }
if ($Lan -and -not $ApiKey) { Stop-Start 'With -Lan, anyone on the network could use the server. Set a key too: -Lan -ApiKey "your-key"' }

# ---- the run config
$opt = @('--vram-reserve-mib', $(if ($Pictures -eq 'gpu') { '700' } else { '512' }), '--spec', '8', '--draft-conf', '0.35', '--short-read', '128', '--conversation-cache-slots', '16', '--lookup-max-t', '16')
$run = @('--pack', $pack, '--native', $native, '--native-dense-gguf', $native, '--ple-gguf', $ple, '--expert-profile', $profile40)
$run += @('--expert-cache', 'auto', '--prefill', '4096', '--kv', 'int8', '--max-context', "$Context", '--suffix-draft', '3', '--kv-grow') + $opt
$logs = Join-Path $root 'logs'; New-Item -ItemType Directory -Force $logs | Out-Null
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$cfg = [ordered]@{
    exe = "$root\engine\strata.exe"; args = $run; cwd = "$root\control"; tokenizer = "$pack\tokenizer"; model_name = $src.name; arch = 'qwen4exp_q4_lite'
    lib_dirs = @(); port = $Port; gpu = $gpu.Index; gpus_asked = $true; effort = 'off'; thinking = 'off'
    env = [ordered]@{ STRATA_DF_PLE = '1'; STRATA_PARK_ASYNC = '1'; STRATA_IDLE_PARK = '1'; STRATA_CKPT_ASYNC = '1'; STRATA_CKPT_GATHER = '1'; STRATA_MERGE_FIRST = '1'; STRATA_READ_NARROW = '1' }
    drafting = 'dflash2'; dflash2 = [ordered]@{ pack = $Draft; tap = 'block-input' }; user_args = $opt; log = "$logs\$stamp.engine.log" }
if ($Pictures -ne 'off') {
    if (-not $src.pictures) { Stop-Start 'The picture file was not there at setup. Put mmproj-BF16.gguf in the models folder and run setup.bat again.' }
    $mmproj = Get-FullPath $src.pictures
    if (-not (Test-Path -LiteralPath $mmproj)) { Stop-Start "This file is missing: $mmproj" }
    $cfg.vision = [ordered]@{ exe = "$root\engine\strata-vision.exe"; mmproj = $mmproj; model = $native; gpu = ($Pictures -eq 'gpu') }
    if ($Pictures -eq 'cpu') { $cfg.vision.max_tokens = 300; $cfg.vision.threads = [Math]::Min(8, [Environment]::ProcessorCount) }
}
$runFile = Join-Path $root "running-$Port.json"; $utf8 = New-Object Text.UTF8Encoding $false
[IO.File]::WriteAllText($runFile, ($cfg | ConvertTo-Json -Depth 8), $utf8)

# ---- start, and wait until it answers
$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'; $env:PYTHONUTF8 = '1'; $env:PYTHONNOUSERSITE = '1'
# what Strata keeps per user and its temporary files go into this folder too, apart from any other Strata on this PC
$data = Join-Path $root 'data'; foreach ($d in 'Local', 'Roaming', 'Temp') { New-Item -ItemType Directory -Force "$data\$d" | Out-Null }
$mine = @{ LOCALAPPDATA = "$data\Local"; APPDATA = "$data\Roaming"; TEMP = "$data\Temp"; TMP = "$data\Temp"; STRATA_API_KEY = $ApiKey
           STRATA_DATA_DIR = ''; STRATA_HOME = ''; STRATA_SETTINGS_FILE = ''; STRATA_INSTALL_DIR = ''; STRATA_PROFILE_DIR = ''; STRATA_RUNTIME_DIR = ''; STRATA_STATE_DIR = '' }
$before = @{}; foreach ($k in $mine.Keys) { $before[$k] = [Environment]::GetEnvironmentVariable($k); [Environment]::SetEnvironmentVariable($k, $mine[$k]) }
$hostIp = if ($Lan) { '0.0.0.0' } else { '127.0.0.1' }
$p = Start-Process -FilePath "$root\control\python\python.exe" -WorkingDirectory "$root\control" -WindowStyle Hidden -PassThru `
     -ArgumentList @("`"$root\control\serve\server.py`"", '--engine', 'strata', '--config', "`"$runFile`"", '--port', $Port, '--host', $hostIp) `
     -RedirectStandardOutput "$logs\$stamp.out.log" -RedirectStandardError "$logs\$stamp.err.log"
foreach ($k in $before.Keys) { [Environment]::SetEnvironmentVariable($k, $before[$k]) }
Set-Content -LiteralPath (Join-Path $root "running-$Port.pid") $p.Id
Write-Host "Loading $($src.title) on the $($gpu.Name); this usually takes about a minute..."
$ok = $false
foreach ($i in 1..300) {
    if ($p.HasExited) { break }
    try { $h = Invoke-RestMethod "http://127.0.0.1:$Port/health" -TimeoutSec 3; if ($h.loaded) { $ok = $true; break } } catch { }
    Start-Sleep -Seconds 1
}
if (-not $ok) {
    Write-Host 'It did not start. The last lines of its log:' -ForegroundColor Yellow
    Get-Content "$logs\$stamp.out.log", "$logs\$stamp.err.log", "$logs\$stamp.engine.log" -Tail 8 -ErrorAction SilentlyContinue
    & "$root\stop.ps1" -Port $Port; exit 1
}
[IO.File]::WriteAllText($savedFile, (@{ model = $Model } | ConvertTo-Json), $utf8)
$line = Select-String -LiteralPath "$logs\$stamp.engine.log" -Pattern 'streaming kernels' | Select-Object -First 1
if ($line) { Write-Host ($line.Line -replace '^strata: ', '' -replace ' \(file \d+ bytes.*$', '') }
Write-Host "Ready: http://127.0.0.1:$Port    (stop it with stop.bat$(if ($Port -ne 8080) { " -Port $Port" }))" -ForegroundColor Green
