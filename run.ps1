[CmdletBinding(DefaultParameterSetName = 'Trade')]
param(
    [Parameter(ParameterSetName = 'Trade', Position = 0)][string]$Code = '',
    [Parameter(ParameterSetName = 'Trade', Position = 1)][string]$Mode = '',
    [Parameter(ParameterSetName = 'Maintenance', Mandatory = $true)][switch]$Maintenance,
    [Parameter(ParameterSetName = 'Maintenance', Position = 0)][string]$Command = '',
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$Rest = @()
)

$projectRoot = $PSScriptRoot

function Get-QmtPython {
    param([string]$Root)

    $localPython = Join-Path $Root '.venv\Scripts\python.exe'
    if (Test-Path -LiteralPath $localPython -PathType Leaf) {
        return $localPython
    }

    $pythonCommand = Get-Command python.exe -CommandType Application -ErrorAction SilentlyContinue |
        Select-Object -First 1
    if ($null -eq $pythonCommand) {
        throw '找不到 Python。请先安装 Python 3.13，再运行部署目录中的 setup.cmd。'
    }
    return $pythonCommand.Source
}

function Invoke-QmtConsole {
    param([string]$Root, [scriptblock]$Action)

    $utf8 = [Text.UTF8Encoding]::new($false)
    $previousInput = [Console]::InputEncoding
    $previousOutput = [Console]::OutputEncoding
    $previousEnvironment = @{}
    $settings = @{
        PYTHONPATH = (Join-Path $Root 'src')
        PYTHONUTF8 = '1'
        PYTHONIOENCODING = 'utf-8'
        PYTHONUNBUFFERED = '1'
    }
    $oldPythonPath = [Environment]::GetEnvironmentVariable('PYTHONPATH', 'Process')
    if ($oldPythonPath) {
        $settings.PYTHONPATH += [IO.Path]::PathSeparator + $oldPythonPath
    }
    foreach ($name in $settings.Keys) {
        $previousEnvironment[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
    }

    Push-Location -LiteralPath $Root -ErrorAction Stop
    try {
        [Console]::InputEncoding = $utf8
        [Console]::OutputEncoding = $utf8
        $OutputEncoding = $utf8
        foreach ($name in $settings.Keys) {
            [Environment]::SetEnvironmentVariable($name, $settings[$name], 'Process')
        }
        & $Action
    }
    finally {
        foreach ($name in $previousEnvironment.Keys) {
            [Environment]::SetEnvironmentVariable($name, $previousEnvironment[$name], 'Process')
        }
        [Console]::InputEncoding = $previousInput
        [Console]::OutputEncoding = $previousOutput
        Pop-Location
    }
}

function Invoke-QmtTrade {
    param([string]$Code, [string]$Mode, [string[]]$Options)

    $usage = @'
MiniQMT 做市控制台

  .\run.ps1 159980             实盘启动，提交真实委托
  .\run.ps1 159980 check       自检行情和账户连接
  .\run.ps1 159980 probe       查看几拍目标报价
  .\run.ps1 159980 status      查看运行状态
  .\run.ps1 159980 log         查看最近日志，支持 --tail 40
  .\run.ps1 159980 stop        停止报价并撤单，保留持仓
  .\run.ps1 159980 panic       停报价，确认撤单后提交清仓委托

已配置的标的为 159981、159980、159985。维护命令见 .\qmt.cmd --help。
'@

    if ($Code -in @('', 'help', '-h', '--help') -or $Mode -in @('help', '-h', '--help')) {
        Write-Output $usage
        $global:LASTEXITCODE = 0
        return
    }

    if ($Code -notmatch '^[0-9]{6}$') {
        Write-Output "证券代码格式不正确，请输入六位数字。当前输入 $Code"
        $global:LASTEXITCODE = 2
        return
    }

    $selectedMode = if ($Mode) { $Mode.ToLowerInvariant() } else { 'live' }
    $pythonArgs = switch ($selectedMode) {
        'live' { @('run', $Code, '--live'); break }
        { $_ -in @('check', 'probe', 'status', 'log', 'stop', 'panic') } {
            @($selectedMode, $Code)
            break
        }
    }
    if (-not $pythonArgs) {
        Write-Output "无法识别运行模式 $Mode"
        Write-Output $usage
        $global:LASTEXITCODE = 2
        return
    }

    $pythonPath = Get-QmtPython $projectRoot
    & $pythonPath -m qmtmm.live @pythonArgs @Options
}

function Invoke-QmtMaintenance {
    param([string]$Command, [string[]]$Options)

    $usage = @'
MiniQMT 部署和维护

  qmt.cmd setup            安装当前目录的 Python 环境
  qmt.cmd fetch 159980 20  下载最近 20 个交易日的 Tick
  qmt.cmd params 159980    重新推导研究参数
  qmt.cmd report 159980    生成回测分析报告
  qmt.cmd check 159980     自检行情和账户连接
  qmt.cmd probe 159980     查看目标报价
  qmt.cmd live 159980      实盘启动
  qmt.cmd status 159980    查看状态
  qmt.cmd log 159980       查看日志
  qmt.cmd stop 159980      停止报价并撤单，保留持仓
  qmt.cmd panic 159980     停报价，确认撤单后提交清仓委托
'@

    $selected = $Command.ToLowerInvariant()
    switch ($selected) {
        { $_ -in @('help', '--help', '-h', '') } {
            Write-Output $usage
            $global:LASTEXITCODE = 0
            break
        }
        { $_ -in @('check', 'probe', 'live', 'status', 'log', 'stop', 'panic') } {
            if ($Options.Count -eq 0) {
                Write-Output $usage
                $global:LASTEXITCODE = 2
                break
            }
            $code = $Options[0]
            $extra = @($Options | Select-Object -Skip 1)
            Invoke-QmtTrade $code $selected $extra
            break
        }
        'setup' {
            $uv = Get-Command uv.exe -CommandType Application -ErrorAction SilentlyContinue |
                Select-Object -First 1
            Write-Output '正在为此部署目录安装 Python 依赖。'
            if ($uv) {
                & $uv.Source sync --locked --no-dev @Options
            }
            else {
                $pythonPath = Get-QmtPython $projectRoot
                $localPython = Join-Path $projectRoot '.venv\Scripts\python.exe'
                if (-not (Test-Path -LiteralPath $localPython -PathType Leaf)) {
                    & $pythonPath -m venv .venv
                    if ($LASTEXITCODE -ne 0) { break }
                }
                & $localPython -m pip install -r requirements.txt @Options
            }
            if ($LASTEXITCODE -eq 0) {
                Write-Output '依赖安装完成。部署步骤见 部署说明.txt。'
            }
            break
        }
        'fetch' {
            if ($Options.Count -eq 0 -or $Options[0] -notmatch '^[0-9]{6}$') {
                Write-Output '用法  qmt.cmd fetch 159980 20'
                $global:LASTEXITCODE = 2
                break
            }
            $code = $Options[0]
            $market = if ($code -match '^11|^6') { 'SH' } else { 'SZ' }
            $extra = @($Options | Select-Object -Skip 1)
            if ($extra.Count -gt 0 -and $extra[0] -match '^[0-9]+$') {
                $extra = @('--days', $extra[0]) + @($extra | Select-Object -Skip 1)
            }
            $pythonPath = Get-QmtPython $projectRoot
            & $pythonPath 'tools/download_ticks.py' --code "$code.$market" --out-dir "data/$code/ticks" @extra
            break
        }
        { $_ -in @('params', 'report') } {
            $tool = if ($selected -eq 'params') { 'tools/derive_params.py' } else { 'tools/quantstats_report.py' }
            $pythonPath = Get-QmtPython $projectRoot
            & $pythonPath $tool @Options
            break
        }
        default {
            Write-Output "无法识别维护命令 $Command"
            Write-Output $usage
            $global:LASTEXITCODE = 2
            break
        }
    }
}

try {
    Invoke-QmtConsole $projectRoot {
        if ($Maintenance) {
            Invoke-QmtMaintenance $Command $Rest
        }
        else {
            Invoke-QmtTrade $Code $Mode $Rest
        }
    }
    exit $LASTEXITCODE
}
catch {
    Write-Host ("操作失败。 " + $_.Exception.Message) -ForegroundColor Red
    exit 1
}
