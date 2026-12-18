# Windows loopback deployment for a visual policy and a separate ASR service.
# Download the weights once before using Start. No desktop or microphone access.
[CmdletBinding()]
param(
    [ValidateSet("Status", "Start", "Stop")][string]$Action = "Status",
    [ValidateSet("Both", "Omni", "Asr", "Vllm", "Sglang")][string]$Service = "Both",
    [string]$Python = ".openskydive\b-venv\Scripts\python.exe",
    [string]$Model = ".openskydive\models\Qwen2.5-Omni-3B",
    [string]$Adapter = ".openskydive\models\openskydive-omni-3b-lora-v2",
    [ValidateRange(65536, 2359296)][int]$ImageMaxPixels = 262144,
    [switch]$Compact
)

$ErrorActionPreference = "Stop"
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..")).Path
$state = Join-Path $root ".openskydive\continuous"
$ports = [ordered]@{ Asr = 17881; Omni = 17880 }
# "Both" retains the original Omni + ASR pair. Never start two GPU policies.
if ($Service -eq "Vllm") { $ports = [ordered]@{ Vllm = 17884 } }
if ($Service -eq "Sglang") { $ports = [ordered]@{ Sglang = 17886 } }

function Get-LocalHealth([int]$Port) {
    try {
        return Invoke-RestMethod -Uri "http://127.0.0.1:$Port/gateway/v1/health" -TimeoutSec 3 -MaximumRedirection 0
    } catch {
        return $null
    }
}

function Get-LocalGateway([string]$Name, [int]$Port) {
    $record = Join-Path $state "$Name.json"
    if (!(Test-Path -LiteralPath $record)) { return }
    $expected = Get-Content -LiteralPath $record -Raw | ConvertFrom-Json
    $listener = Get-NetTCPConnection -State Listen -LocalAddress "127.0.0.1" -LocalPort $Port -ErrorAction SilentlyContinue
    if (!$listener -or $listener.OwningProcess -ne $expected.id) { return }
    $proc = Get-Process -Id $listener.OwningProcess -ErrorAction Stop
    if ($proc.StartTime.ToUniversalTime().Ticks.ToString() -ne $expected.started) { return }
    $details = Get-CimInstance Win32_Process -Filter "ProcessId = $($proc.Id)"
    if ($details.CommandLine.Contains("openskydive gateway --host 127.0.0.1 --port $Port ")) { return $proc }
}

function Start-LocalGateway([string]$Name, [int]$Port) {
    $busy = [Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners()
    if ($busy | Where-Object Port -EQ $Port) { throw "Port $Port is in use. Run Status first." }
    $exe = (Resolve-Path -LiteralPath $Python).Path
    $params = @("-B", "-u", "-m", "openskydive", "gateway", "--host", "127.0.0.1", "--port", $Port)
    if ($Name -eq "Omni") {
        $base = (Resolve-Path -LiteralPath $Model).Path
        $lora = (Resolve-Path -LiteralPath $Adapter).Path
        $params += @("--provider", "local-omni", "--model", ('"{0}"' -f $base),
            "--adapter", ('"{0}"' -f $lora), "--kv-mode", "prefix", "--image-max-pixels", $ImageMaxPixels)
        if ($Service -eq "Omni" -and $env:OPENSKYDIVE_GATEWAY_STT_BACKEND -eq "sensevoice") {
            $params += @("--stt-backend", "sensevoice")
        } else {
            $params += "--no-stt"
        }
        if ($Compact) { $params += "--compact" }
    } elseif ($Name -eq "Vllm") {
        $params += @("--provider", "vllm", "--no-stt")
    } elseif ($Name -eq "Sglang") {
        $params += @("--provider", "sglang", "--sglang-format", "holo", "--model", "holo-3.1-4b",
            "--base-url", "http://127.0.0.1:30000/v1", "--no-stt")
    } else {
        $params += @("--stt-only", "--stt-backend", "sensevoice")
    }
    $params += "--preload"
    $log = Join-Path $state "$Name.err.log"
    $launcher = Start-Process -FilePath $exe -ArgumentList $params -WindowStyle Hidden -PassThru `
        -WorkingDirectory $root -RedirectStandardOutput (Join-Path $state "$Name.out.log") -RedirectStandardError $log
    $deadline = (Get-Date).AddMinutes(4)
    do {
        if ($launcher.HasExited) { throw "$Name exited during startup. Check $log" }
        $health = Get-LocalHealth $Port
        if ($health.ok) {
            $listener = Get-NetTCPConnection -State Listen -LocalAddress "127.0.0.1" -LocalPort $Port
            $details = Get-CimInstance Win32_Process -Filter "ProcessId = $($listener.OwningProcess)"
            # Windows venv launchers may spawn a child process for the actual server.
            if ($launcher.Id -notin @($details.ProcessId, $details.ParentProcessId)) {
                throw "Unexpected process on port $Port."
            }
            $proc = Get-Process -Id $details.ProcessId
            $record = @{ id = $proc.Id; started = $proc.StartTime.ToUniversalTime().Ticks.ToString() }
            $record | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $state "$Name.json") -Encoding UTF8
            return
        }
        Start-Sleep -Milliseconds 600
    } while ((Get-Date) -lt $deadline)
    throw "Timed out waiting for $Name. Check $log"
}

$environment = @{
    HF_HUB_OFFLINE = "1"
    TRANSFORMERS_OFFLINE = "1"
    HF_HUB_DISABLE_PROGRESS_BARS = "1"
    PYTHONUTF8 = "1"
    OPENSKYDIVE_HOME = $state
    OPENSKYDIVE_OMNI_WIDE_DECODER = $(if ($env:OPENSKYDIVE_OMNI_WIDE_DECODER -eq "0") { "0" } else { "1" })
    OPENSKYDIVE_OMNI_COMPACT = $(if ($Compact) { "1" } else { "0" })
    OPENSKYDIVE_OMNI_4BIT = "1"
    OPENSKYDIVE_GATEWAY_STT_URL = ""
}
if (!$env:OPENSKYDIVE_SHERPA_DIR) {
    $environment.OPENSKYDIVE_SHERPA_DIR = Join-Path $HOME ".openskydive\models\sherpa-onnx"
}
$restore = @{}
Push-Location -LiteralPath $root
try {
    if ($Action -eq "Start") {
        New-Item -ItemType Directory -Force -Path $state | Out-Null
        foreach ($key in $environment.Keys) {
            $restore[$key] = [Environment]::GetEnvironmentVariable($key)
            [Environment]::SetEnvironmentVariable($key, $environment[$key])
        }
    }
    foreach ($name in $ports.Keys) {
        if ($Service -notin @("Both", $name)) { continue }
        $port = $ports[$name]
        $server = Get-LocalGateway $name $port
        if ($Action -eq "Start" -and !$server) {
            Start-LocalGateway $name $port
            $server = Get-LocalGateway $name $port
        }
        if (!$server) {
            Write-Output "$name ($port) is not running under this launcher."
            continue
        }
        $health = Get-LocalHealth $port
        if (!$health.ok) { throw "Can't check $name on port $port." }
        if ($Action -eq "Start" -and $Service -eq "Omni" -and $env:OPENSKYDIVE_GATEWAY_STT_BACKEND -eq "sensevoice" -and
            (!$health.stt_streaming -or $health.stt_backend -notlike "sherpa-onnx:sensevoice-*")) {
            throw "The running gateway has no streaming SenseVoice service. Check Status before restarting it."
        }
        if ($Action -eq "Stop") {
            if ($health.active_sessions -ne 0 -or $health.active_audio_requests -ne 0) {
                throw "$name is in use. Close active sessions and speech requests first."
            }
            Stop-Process -InputObject $server -ErrorAction Stop
            $null = $server.WaitForExit(10000)
            Write-Output "Stopped $name ($port)."
        } else {
            [pscustomobject]@{
                Service = $name; Port = $port; Process = $server.Id; Sessions = $health.active_sessions
                ASR = $health.stt_streaming; Video = $health.live_vision; NativeAudio = $health.incremental_audio
            }
        }
    }
} finally {
    foreach ($key in $restore.Keys) { [Environment]::SetEnvironmentVariable($key, $restore[$key]) }
    Pop-Location
}
