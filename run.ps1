if ((Get-Location).Path -ne $PSScriptRoot) {
    throw "请先进入项目目录 $PSScriptRoot"
}

$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw '找不到项目虚拟环境，请在项目目录执行 uv sync --locked。'
}

& $python -m etfmm qmt-nohedge-live --live-confirm I_UNDERSTAND_LIVE_TRADING @args
