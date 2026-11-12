# etfmm — MiniQMT 单腿 ETF 做市（固定金额上限版）

`etfmm`（ETF market-making）是 JoinQuant 兼容的 ETF 做市运行时。默认标的为 159981.SZ，由外部 Python 使用 `xtquant.xtdata` 订阅行情，券商委托入口使用 `XtQuantTrader` 连接股票账户。

普通做市买单和卖单的单笔上限为 5,000 元，按限价乘份数计算。普通委托按 100 份向下取整，可用资金、可卖数量、库存余量和风控可能进一步缩小委托。

ETF 持仓硬上限为 100,000 元。策略从上限中扣除持仓市值和未成交买单。持仓按买卖一档中价估算，挂单按中价和委托价的较高值计入额度。价格跳变或成交回报延迟可能使市值短暂超过阈值。原 5% 权益尺度用于库存偏斜计算。

超过硬上限时进入退出流程。确认旧挂单已处理后，清仓单按当前可卖份数一次提交。行情停更期间等有效报价，已处于退出状态时在行情恢复首个有效 Tick 继续清仓。

启动日志应显示 `max_inventory_notional=100000.00 max_order_notional=5000.00 exit_notional_cap=OFF`。

## 环境管理

项目由 `uv` 管理依赖和虚拟环境，需要 Python 3.11 或更高版本：

```powershell
uv sync --dev
uv run etfmm --help
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

命令行入口同时支持 `uv run etfmm ...` 和 `uv run python -m etfmm ...`。Typer 子命令包括 `replay`、`qmt-paper`、`qmt-nohedge`、`qmt-nohedge-live`、`qmt-live` 和 `check`。

## 配置

参数集中在 `config/settings.yaml`（入库），本机专属内容写在 `config/settings.local.yaml`（不入库，模板见 `config/settings.local.example.yaml`）。优先级从低到高：`settings.yaml` → `--config` 指定文件 → `settings.local.yaml` → 命令行参数。配置由 `pydantic` 校验，越界或类型错误在启动时直接报错。

```yaml
# config/settings.local.yaml
qmt:
  ip: 127.0.0.1
  port: 58610
  path: E:\zx_qmt\中信证券QMT交易终端_pc1\userdata_mini
  stock_account: "5216389"
```

| 段 | 内容 |
| --- | --- |
| `runtime` | 资金、撮合模式、输出目录、日志目录、交易时段、行情停滞阈值 |
| `qmt` | xtdata 地址、`userdata_mini` 路径、股票/期货账号 |
| `broker` | 费率、保证金率、成交量占比、整手、最小变动价位、合约乘数 |
| `feed` | 回放涨跌停倍数、结算价取数窗口 |
| `dashboard` | PnL 页面开关、监听地址、端口和刷新周期 |
| `strategy` | 做市参数：单笔/持仓上限、报价、风控、逆选和调度时点 |

`strategy` 段在加载策略模块前注入 `CFG`，费率、整手和最小变动价位由 `broker` 段统一提供，不再有两套默认值。

日志统一写入 `runtime.log_dir`（默认 `.logs/`）：控制台同步输出，`strategy_log.txt` 追加落盘。成交、委托、记录和 `summary.json` 仍写在 `runtime.output_dir`（默认 `runtime_output/`）。`runtime_output/` 与 `.logs/` 均不入库。

## PnL 网页监控

QMT 模拟和实盘命令默认启动本地 PnL 监控页，启动日志会输出 `DASHBOARD_READY` 地址：

```text
http://127.0.0.1:8765/
```

页面实时展示日内与累计 PnL、权益曲线、盘口、持仓库存、风险状态、活动委托和最近日志。监控服务在后台线程中运行，端口占用或页面服务异常只记录错误，不会中止交易。

监听地址和端口在 `config/settings.yaml` 的 `dashboard` 段配置。临时改端口可用 `--dashboard-port 8765`，关闭页面可用 `--no-dashboard`。

## QMT 启动

先登录 MiniQMT（中信证券 QMT 交易终端，`E:\zx_qmt\中信证券QMT交易终端_pc1\bin.x64\XtItClient.exe`）。`qmt.path` 指向 xttrader 连接的 `userdata_mini` 目录，`qmt.stock_account` 填券商资金账号。

首次使用时，把本项目以 editable 方式安装到 QMT 使用的解释器；`xtquant` 仍由 MiniQMT 客户端提供，不放入 PyPI 依赖：

```powershell
uv pip install --python $PythonExe -e .
& $PythonExe -m etfmm check
```

之后通过同一个 QMT 解释器运行子命令，未指定的参数一律取自 YAML：

```powershell
& $PythonExe -m etfmm qmt-nohedge --capital 100000 --duration-seconds 60
& $PythonExe -m etfmm qmt-nohedge-live --live-confirm I_UNDERSTAND_LIVE_TRADING --capital 100000 --duration-seconds 60
```

常用覆盖参数：`--config`、`--capital`、`--duration-seconds`、`--stop-at`、`--execution-mode`、`--qmt-ip`、`--qmt-port`、`--output`；实盘另有 `--qmt-path`、`--stock-account`；QMT 行情命令支持 `--dashboard-port` 与 `--no-dashboard`。省略 `--duration-seconds` 时运行到 `runtime.stop_at`（默认 15:30）。

模拟入口接收 QMT 行情并使用本地模拟账户，`--capital` 指定模拟权益。券商委托入口读取所填 QMT 股票账户的可用资金和可卖数量，使用同一套固定金额上限。

券商委托入口会向指定账户提交和撤销委托。适配器按账户查询委托，退出或行情停滞时可能撤销账户中其他挂单，也会处理已有的 159981 持仓。请使用策略专用账户，先用模拟入口核对参数和行情。

已完成离线参数、下单数量及订单保护验证。本机 `5216389` 账户已验证 xttrader 连接与资产查询（`connect=0`、`subscribe=0`）。实际下单和成交回报仍需在交易时段核对。
