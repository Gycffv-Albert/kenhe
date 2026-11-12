param(
    [string]$PythonExe = "",
    [double]$DurationSeconds = 0,
    [string]$StopAt = "15:30",
    [double]$Capital = 10000000,
    [string]$QmtIp = "",
    [string]$QmtPort = "",
    [ValidateSet("queue", "touch", "immediate")]
    [string]$ExecutionMode = "queue",
    [string]$OutputDir = "runtime_output\qmt_nohedge",
    [string]$ConfigFile = ""
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

if (-not $ConfigFile) {
    $ConfigFile = Join-Path $Root "config\qmt.local.psd1"
}
if (Test-Path $ConfigFile) {
    $Local = Import-PowerShellDataFile -Path $ConfigFile
    if (-not $PythonExe -and $Local.PythonExe) { $PythonExe = [string]$Local.PythonExe }
    if (-not $QmtIp -and $Local.QmtIp) { $QmtIp = [string]$Local.QmtIp }
    if (-not $QmtPort -and $Local.QmtPort) { $QmtPort = [string]$Local.QmtPort }
}
if (-not $QmtIp) { $QmtIp = "127.0.0.1" }
if (-not $QmtPort) { $QmtPort = "58610" }

$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONPATH = Join-Path $Root "src"

$Arguments = @(
    "-m", "mm159981_runtime", "qmt-nohedge",
    "--capital", "$Capital",
    "--execution-mode", $ExecutionMode,
    "--qmt-ip", $QmtIp,
    "--qmt-port", "$QmtPort",
    "--stop-at", $StopAt,
    "--output", $OutputDir
)
if ($DurationSeconds -gt 0) {
    $Arguments += @("--duration-seconds", "$DurationSeconds")
}
if ($PythonExe) {
    & $PythonExe @Arguments
} else {
    py -3 @Arguments
}
exit $LASTEXITCODE
