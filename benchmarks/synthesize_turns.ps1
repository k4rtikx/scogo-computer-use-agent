# Render only the public virtual task instructions, without recording or playback.
[CmdletBinding()]
param(
    [string]$Python = "python",
    [string]$Output = ".openskydive\turn-voice"
)

$ErrorActionPreference = "Stop"
Push-Location (Join-Path $PSScriptRoot "..")
try {
    $text = & $Python -B -c "import json; from benchmarks.turn_smoke import CASES, VARIANTS; print(json.dumps([c[0] for c in CASES + VARIANTS], ensure_ascii=True))"
    if ($LASTEXITCODE -ne 0) { throw "Could not read the public instructions." }
    $cases = $text | ConvertFrom-Json
    Add-Type -AssemblyName System.Speech
    $synth = [System.Speech.Synthesis.SpeechSynthesizer]::new()
    try {
        $format = [System.Speech.AudioFormat.SpeechAudioFormatInfo]::new(16000, "Sixteen", "Mono")
        $root = (New-Item -ItemType Directory -Force -Path $Output).FullName
        for ($i = 0; $i -lt $cases.Count; $i++) {
            $wav = Join-Path $root ("{0:D2}.wav" -f ($i + 1))
            if (Test-Path -LiteralPath $wav) { throw "File exists. Choose a fresh output directory." }
            $speaker = if ($cases[$i] -match "[\u4e00-\u9fff]") { "Huihui" } else { "Zira" }
            $synth.SelectVoice("Microsoft $speaker Desktop")
            $synth.SetOutputToWaveFile($wav, $format)
            $synth.Speak($cases[$i])
            $synth.SetOutputToNull()
        }
        Write-Output "Created $($cases.Count) synthetic instructions in $root."
    } finally {
        $synth.Dispose()
    }
} finally {
    Pop-Location
}
