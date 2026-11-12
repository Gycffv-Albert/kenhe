param(
    [string]$QmtPath = "",
    [string]$StockAccount = "",
    [string]$PythonExe = "",
    [double]$DurationSeconds = 0,
    [string]$StopAt = "15:30",
    [double]$Capital = 10000000,
    [string]$QmtIp = "",
    [string]$QmtPort = "",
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
    if (-not $QmtPath -and $Local.QmtPath) { $QmtPath = [string]$Local.QmtPath }
    if (-not $StockAccount -and $Local.StockAccount) { $StockAccount = [string]$Local.StockAccount }
    if (-not $PythonExe -and $Local.PythonExe) { $PythonExe = [string]$Local.PythonExe }
    if (-not $QmtIp -and $Local.QmtIp) { $QmtIp = [string]$Local.QmtIp }
    if (-not $QmtPort -and $Local.QmtPort) { $QmtPort = [string]$Local.QmtPort }
}
if (-not $QmtPath) {
    throw "QmtPath 未配置：请在 config\qmt.local.psd1 填写或传 -QmtPath"
}
if (-not $StockAccount) {
    throw "StockAccount 未配置：请在 config\qmt.local.psd1 填写或传 -StockAccount"
}
if (-not $QmtIp) { $QmtIp = "127.0.0.1" }
if (-not $QmtPort) { $QmtPort = "58610" }
if (-not (Test-Path $QmtPath)) {
    throw "QmtPath 不存在：$QmtPath"
}

$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONPATH = Join-Path $Root "src"

Write-Host "QmtPath=$QmtPath StockAccount=$StockAccount QmtIp=$QmtIp QmtPort=$QmtPort"
Write-Warning "This mode sends real QMT stock orders. Press Ctrl+C to abort within 5 seconds."
Start-Sleep -Seconds 5

$Arguments = @(
    "-m", "mm159981_runtime", "qmt-nohedge-live",
    "--qmt-path", $QmtPath,
    "--stock-account", $StockAccount,
    "--live-confirm", "I_UNDERSTAND_LIVE_TRADING",
    "--capital", "$Capital",
    "--qmt-ip", $QmtIp,
    "--qmt-port", $QmtPort,
    "--stop-at", $StopAt,
    "--output", "runtime_output\qmt_nohedge_live"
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
