# Windows launcher for WSL2 Holo inference, its visual gateway and shared CPU ASR.
[CmdletBinding()]
param(
    [ValidateSet("Status", "Start", "Stop", "Virtual", "Real")][string]$Action = "Status",
    [string]$Python = ".openskydive\b-venv\Scripts\python.exe",
    [ValidateSet("Vllm", "Sglang")][string]$Engine = "Vllm",
    [switch]$Remote,
    [switch]$ShareSettings
)
$ErrorActionPreference = "Stop"
if ($ShareSettings -and !$Remote) {
    throw "Use -ShareSettings only with -Remote -Action Real."
}
if ($Remote -and $Action -ne "Real") {
    throw "Use -Remote only with -Action Real."
}
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..")).Path
$state = Join-Path $root ".openskydive\continuous"
$kind = $Engine.ToLowerInvariant()
$engineArgs = @("--distribution", "Ubuntu", "--exec", "bash", "examples/serve_holo.sh", $kind)
$enginePort, $gatewayPort, $otherPort = if ($kind -eq "sglang") { 30000, 17886, 8000 } else { 8000, 17884, 30000 }
$logName = if ($kind -eq "sglang") { "engine-sglang" } else { "engine" }
$gateway = Join-Path $PSScriptRoot "continuous.ps1"

function Test-HoloReady {
    try {
        $models = Invoke-RestMethod -Uri "http://127.0.0.1:$enginePort/v1/models" -TimeoutSec 3 -MaximumRedirection 0
        return "holo-3.1-4b" -in $models.data.id
    } catch {
        return $false
    }
}

function Start-HoloEngine {
    $status = & wsl.exe @engineArgs --status
    if ($LASTEXITCODE -ne 0) { throw "Cannot check Holo in WSL Ubuntu." }
    if ($status -notmatch "^Holo $Engine running") {
        $listeners = [Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners()
        if (($listeners | Where-Object Port -EQ $enginePort) -or (Test-HoloReady)) {
            throw "Port $enginePort is already in use outside this launcher."
        }
        if ($listeners | Where-Object Port -In 17880, $otherPort) {
            throw "Stop the other GPU worker on 17880 or $otherPort before starting Holo."
        }
        New-Item -ItemType Directory -Force -Path $state | Out-Null
        $process = Start-Process -FilePath wsl.exe -ArgumentList $engineArgs -WorkingDirectory $root `
            -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $state "$logName.out.log") `
            -RedirectStandardError (Join-Path $state "$logName.err.log")
    }
    $deadline = (Get-Date).AddMinutes(6)
    do {
        if ($process -and $process.HasExited) { throw "$Engine exited. Check $state\$logName.err.log" }
        if (Test-HoloReady) { return }
        Start-Sleep -Seconds 1
    } while ((Get-Date) -lt $deadline)
    throw "Holo is not ready. Check $state\$logName.err.log"
}

function Start-HoloClient {
    $clientName = if ($Action -eq "Real") { "real-client-holo-$kind" }
        elseif ($kind -eq "sglang") { "test-client-holo-sglang" }
        else { "test-client-holo" }
    $client = Join-Path $root ".openskydive\$clientName"
    $daemonPort = if ($Action -eq "Real") { $gatewayPort + 4 } else { $gatewayPort + 1 }
    $listeners = [Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners()
    if ($listeners | Where-Object Port -EQ $daemonPort) {
        throw "Close the other client on $daemonPort before launching this desktop."
    }
    $file = Join-Path $client "config.json"
    if (!(Test-Path -LiteralPath $file)) {
        New-Item -ItemType Directory -Force -Path $client | Out-Null
        $settings = @{
            gateway_url = "ws://127.0.0.1:$gatewayPort/gateway/v1/ws"
            gateway_profile = "continuous"
            realtime = $true
            policy = "guide"
            voice_input = "stream"
            stt_base_url = "http://127.0.0.1:17881"
            voice_auto_send = $false
            vision_only = $true
            local_fast_commands = $false
            memory_enabled = $false
            monitor = "off"
            fps = 4
        }
        [System.IO.File]::WriteAllText($file, ($settings | ConvertTo-Json), [System.Text.UTF8Encoding]::new($false))
    }
    $env:OPENSKYDIVE_HOME = $client
    $env:OPENSKYDIVE_PYTHON = (Resolve-Path -LiteralPath $Python).Path
    $env:OPENSKYDIVE_DAEMON_HOST = "127.0.0.1"
    $env:OPENSKYDIVE_DAEMON_PORT = "$daemonPort"
    $env:OPENSKYDIVE_REALTIME = $null
    $env:OPENSKYDIVE_HUD_ALLOW_CAPTURE = $null
    $env:OPENSKYDIVE_OVERLAY_ALLOW_CAPTURE = $null
    $env:OPENSKYDIVE_SETTINGS_ALLOW_CAPTURE = $null
    $env:OPENSKYDIVE_AUTO_SPAWN = "1"
    $env:OPENSKYDIVE_GATEWAY_TOKEN = $null
    $env:OPENSKYDIVE_GATEWAY_URL = $null
    $env:OPENSKYDIVE_PROVIDER = $null
    $env:VITE_DEV_SERVER_URL = $null
    $env:HF_HUB_OFFLINE = "1"
    $env:TRANSFORMERS_OFFLINE = "1"
    $env:PYTHONUTF8 = "1"
    $scriptName = if ($Remote) {
        Write-Warning "Remote capture can include the orb, transcripts, approvals and annotations in screen shares and model frames."
        $env:OPENSKYDIVE_OVERLAY_ALLOW_CAPTURE = "1"
        if ($ShareSettings) {
            Write-Warning "Settings are visible to remote viewers and screen capture for this launch."
            $env:OPENSKYDIVE_SETTINGS_ALLOW_CAPTURE = "1"
        }
        "start:remote:vision"
    } elseif ($Action -eq "Real") { "start:vision" } else { "start:virtual" }
    & npm.cmd --prefix desktop run $scriptName
    if ($LASTEXITCODE -ne 0) { throw "$Action desktop failed to start." }
}

$restore = @{}
Push-Location -LiteralPath $root
try {
    foreach ($key in @("OPENSKYDIVE_HOME", "OPENSKYDIVE_PYTHON", "OPENSKYDIVE_DAEMON_HOST",
        "OPENSKYDIVE_DAEMON_PORT", "OPENSKYDIVE_AUTO_SPAWN", "OPENSKYDIVE_GATEWAY_TOKEN",
        "OPENSKYDIVE_GATEWAY_URL", "OPENSKYDIVE_PROVIDER", "VITE_DEV_SERVER_URL",
        "OPENSKYDIVE_REALTIME", "OPENSKYDIVE_HUD_ALLOW_CAPTURE", "OPENSKYDIVE_OVERLAY_ALLOW_CAPTURE",
        "OPENSKYDIVE_SETTINGS_ALLOW_CAPTURE",
        "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "PYTHONUTF8", "OMP_NUM_THREADS", "MKL_NUM_THREADS")) {
        $restore[$key] = [Environment]::GetEnvironmentVariable($key)
    }
    if ($Action -eq "Virtual") {
        Start-HoloClient
    } elseif ($Action -eq "Stop") {
        & $gateway -Action Stop -Service $Engine -Python $Python
        & wsl.exe @engineArgs --stop
        if ($LASTEXITCODE -ne 0) { throw "Could not stop the managed WSL engine." }
        Write-Output "Shared ASR is unchanged. Stop it separately when unused."
    } else {
        $serviceAction = if ($Action -eq "Real") { "Start" } else { $Action }
        if ($serviceAction -eq "Start") {
            $env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = "6"
            Start-HoloEngine
        }
        & wsl.exe @engineArgs --status
        if ($LASTEXITCODE -ne 0) { throw "Could not check the managed WSL engine." }
        Write-Output "Holo model ready on $enginePort = $(Test-HoloReady)"
        & $gateway -Action $serviceAction -Service $Engine -Python $Python
        & $gateway -Action $serviceAction -Service Asr -Python $Python
        if ($Action -eq "Real") { Start-HoloClient }
    }
} finally {
    foreach ($key in $restore.Keys) { [Environment]::SetEnvironmentVariable($key, $restore[$key]) }
    Pop-Location
}
