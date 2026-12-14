# Starts Strata-3090-Qwen4 (an unofficial fork of Strata) on an RTX 3090.
#
# First start: name the draft model made by make-draft.ps1.  The model itself is found where Strata's own setup put it.
#   .\start.ps1 -Draft "D:\Models\DFlash2\inco.pack"
# Later starts remember it:
#   .\start.ps1
# Options:
#   -Config FILE        the run config Strata's setup wrote (strata-qwen4-....json), when it is not found or there are several
#   -Port 8080          the server's port
#   -Context 131072     the longest chat in tokens, up to 1048576 (very long chats are much slower, see README.md)
#   -Pictures cpu|gpu   read pictures; needs a config that setup made with pictures on.  gpu is quicker but takes VRAM from the model
#   -Lan -ApiKey KEY    let other PCs on the network use it; a key is required
param([string]$Config, [string]$Draft, [int]$Port = 8080, [ValidateRange(4096, 1048576)][int]$Context = 131072,
      [ValidateSet('off', 'cpu', 'gpu')][string]$Pictures = 'off', [switch]$Lan, [string]$ApiKey)
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$official = 'https://github.com/Niko1221/Strata'
function Stop-Start([string]$why) { Write-Host $why -ForegroundColor Yellow; exit 1 }

# the two tested models, by the size of their prepared file (the engine checks the contents too)
$tested = @{ 19922402432 = 'Unsloth UD-IQ4_XS'; 16127163712 = 'ISTA-DASLab GSQ-RCO IQ3_S' }

if (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) { Stop-Start "Port $Port is already in use. If that is this server, it is running: http://127.0.0.1:$Port. Otherwise pick another port with -Port." }

# ---- the card
if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) { Stop-Start "No NVIDIA driver was found. This version is for the RTX 3090; for other cards use the original Strata: $official" }
$gpu = @(& nvidia-smi '--query-gpu=index,name,memory.used' '--format=csv,noheader,nounits' | ForEach-Object {
    $f = $_ -split ',\s*'; [pscustomobject]@{ Index = [int]$f[0]; Name = $f[1].Trim(); Used = $f[2] -as [int] } } |
    Where-Object { $_.Name -match '^NVIDIA GeForce RTX 3090( Ti)?$' } | Sort-Object Used)[0]
if (-not $gpu) { Stop-Start "No RTX 3090 or RTX 3090 Ti was found. For other cards use the original Strata, which is tuned for them: $official" }
if ($gpu.Name -like '*Ti') { Write-Host 'Note: the RTX 3090 Ti is expected to work but has not been tested.' }
if ($gpu.Used -gt 1500) { Stop-Start "The $($gpu.Name) already has $($gpu.Used) MiB in use. Close the program that is using it first." }
if ($Lan -and -not $ApiKey) { Stop-Start 'With -Lan, anyone on the network could use the server. Set a key too: -Lan -ApiKey "your-key"' }

# ---- the model and the draft model: from this start, or remembered from the last one
$savedFile = Join-Path $root 'settings.json'; $saved = $null
if (Test-Path -LiteralPath $savedFile) { $saved = Get-Content -LiteralPath $savedFile -Raw -Encoding UTF8 | ConvertFrom-Json }
if (-not $Config -and $saved) { $Config = $saved.config }
if (-not $Draft -and $saved) { $Draft = $saved.draft }
if (-not $Config) {   # the tested models among what Strata's setup installed
    $found = @(Get-ChildItem "$env:LOCALAPPDATA\Strata\install\strata-qwen4-35b-a3b-*.json" -ErrorAction SilentlyContinue | Where-Object {
        try { $x = @((Get-Content -LiteralPath $_.FullName -Raw -Encoding UTF8 | ConvertFrom-Json).args); $i = [array]::IndexOf($x, '--native')
              $i -ge 0 -and (Test-Path -LiteralPath $x[$i + 1]) -and $tested.ContainsKey((Get-Item -LiteralPath $x[$i + 1]).Length) } catch { $false } })
    if ($found.Count -eq 1) { $Config = $found[0].FullName }
    elseif ($found.Count -gt 1) { Stop-Start "Both tested models are installed. Choose one with -Config:`n  $($found.FullName -join "`n  ")" }
    else { Stop-Start 'Neither tested model was found. Install Qwen4-35B-A3B UD-IQ4_XS or GSQ-RCO-IQ3_S with the original Strata first (README.md has the steps), or name its run config with -Config.' }
}
if (-not (Test-Path -LiteralPath $Config -PathType Leaf)) { Stop-Start "The run config was not found: $Config" }
if (-not $Draft) { Stop-Start 'The draft model is missing. Make it with make-draft.ps1 (see README.md), then add -Draft <inco.pack>.' }
if (-not (Test-Path -LiteralPath $Draft -PathType Leaf)) { Stop-Start "The draft model was not found: $Draft" }
$Config = (Resolve-Path -LiteralPath $Config).ProviderPath; $Draft = (Resolve-Path -LiteralPath $Draft).ProviderPath
$src = Get-Content -LiteralPath $Config -Raw -Encoding UTF8 | ConvertFrom-Json
$a = @($src.args)
$base = if ($src.cwd -and (Test-Path -LiteralPath $src.cwd)) { $src.cwd } else { Split-Path -Parent $Config }
function Get-FullPath([string]$p) { if ([IO.Path]::IsPathRooted($p)) { $p } else { [IO.Path]::GetFullPath((Join-Path $base $p)) } }
function Get-Arg([string]$name) { $i = [array]::IndexOf($a, $name); if ($i -ge 0 -and $i + 1 -lt $a.Count) { Get-FullPath ([string]$a[$i + 1]) } }
$native = Get-Arg '--native'; $pack = Get-Arg '--pack'; $ple = Get-Arg '--ple-gguf'; $profile40 = Get-Arg '--expert-profile'
if (-not ($native -and $pack -and $ple) -or $src.arch -ne 'qwen4exp_q4_lite') { Stop-Start "This config is not a Qwen4-35B-A3B GGUF model. Set up Unsloth UD-IQ4_XS or ISTA-DASLab GSQ-RCO-IQ3_S with Strata. For other models use the original: $official" }
foreach ($p in @($native, $pack, $ple, $profile40, (Get-FullPath $src.tokenizer)) | Where-Object { $_ }) { if (-not (Test-Path -LiteralPath $p)) { Stop-Start "The config names a file that is missing: $p`nRun Strata's setup for this model again." } }
$name = $tested[(Get-Item -LiteralPath $native).Length]
if (-not $name) { Write-Host 'Note: this is not one of the two tested models, so the faster kernels stay off.' -ForegroundColor Yellow }

# ---- the run config
$opt = @('--vram-reserve-mib', $(if ($Pictures -eq 'gpu') { '700' } else { '512' }), '--spec', '8', '--draft-conf', '0.35', '--short-read', '128', '--conversation-cache-slots', '16', '--lookup-max-t', '16')
$run = @('--pack', $pack, '--native', $native, '--native-dense-gguf', $native, '--ple-gguf', $ple)
if ($profile40) { $run += @('--expert-profile', $profile40) }
$run += @('--expert-cache', 'auto', '--prefill', '4096', '--kv', 'int8', '--max-context', "$Context", '--suffix-draft', '3', '--kv-grow') + $opt
$logs = Join-Path $root 'logs'; New-Item -ItemType Directory -Force $logs | Out-Null
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$cfg = [ordered]@{
    exe = "$root\engine\strata.exe"; args = $run; cwd = "$root\control"; tokenizer = (Get-FullPath $src.tokenizer); model_name = $src.model_name; arch = $src.arch
    lib_dirs = @(); port = $Port; gpu = $gpu.Index; gpus_asked = $true; effort = 'off'; thinking = 'off'
    env = [ordered]@{ STRATA_DF_PLE = '1'; STRATA_PARK_ASYNC = '1'; STRATA_IDLE_PARK = '1'; STRATA_CKPT_ASYNC = '1'; STRATA_CKPT_GATHER = '1'; STRATA_MERGE_FIRST = '1'; STRATA_READ_NARROW = '1' }
    drafting = 'dflash2'; dflash2 = [ordered]@{ pack = $Draft; tap = 'block-input' }; user_args = $opt; log = "$logs\$stamp.engine.log" }
if ($Pictures -ne 'off') {
    if (-not $src.vision.mmproj) { Stop-Start 'This model was set up without pictures. Run Strata''s setup again with pictures on.' }
    $cfg.vision = [ordered]@{ exe = "$root\engine\strata-vision.exe"; mmproj = (Get-FullPath $src.vision.mmproj); model = (Get-FullPath $src.vision.model); gpu = ($Pictures -eq 'gpu') }
    if ($Pictures -eq 'cpu') { foreach ($k in 'max_tokens', 'threads') { if ($src.vision.$k) { $cfg.vision[$k] = $src.vision.$k } } }
}
$runFile = Join-Path $root "running-$Port.json"; $utf8 = New-Object Text.UTF8Encoding $false
[IO.File]::WriteAllText($runFile, ($cfg | ConvertTo-Json -Depth 8), $utf8)

# ---- start, and wait until it answers
$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'; $env:PYTHONUTF8 = '1'; $env:PYTHONNOUSERSITE = '1'
$before = $env:STRATA_API_KEY; if ($ApiKey) { $env:STRATA_API_KEY = $ApiKey }
$hostIp = if ($Lan) { '0.0.0.0' } else { '127.0.0.1' }
$p = Start-Process -FilePath "$root\control\python\python.exe" -WorkingDirectory "$root\control" -WindowStyle Hidden -PassThru `
     -ArgumentList @("`"$root\control\serve\server.py`"", '--engine', 'strata', '--config', "`"$runFile`"", '--port', $Port, '--host', $hostIp) `
     -RedirectStandardOutput "$logs\$stamp.out.log" -RedirectStandardError "$logs\$stamp.err.log"
$env:STRATA_API_KEY = $before
Set-Content -LiteralPath (Join-Path $root "running-$Port.pid") $p.Id
Write-Host "Loading $($src.model_name) on the $($gpu.Name); this usually takes about a minute..."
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
[IO.File]::WriteAllText($savedFile, ([ordered]@{ config = $Config; draft = $Draft } | ConvertTo-Json), $utf8)
$line = Select-String -LiteralPath "$logs\$stamp.engine.log" -Pattern 'streaming kernels' | Select-Object -First 1
if ($line) { Write-Host ($line.Line -replace '^strata: ', '' -replace ' \(file \d+ bytes.*$', '') }
Write-Host "Ready: http://127.0.0.1:$Port    (stop it with .\stop.ps1$(if ($Port -ne 8080) { " -Port $Port" }))" -ForegroundColor Green
