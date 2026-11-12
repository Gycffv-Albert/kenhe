# etfmm — MiniQMT 单腿 ETF 做市运行时

`etfmm` 是一个 JoinQuant 风格的 Tick 事件引擎，加上 MiniQMT（迅投 `xtquant`）行情与委托适配层，用来在本地运行单腿 ETF 做市策略。默认标的为 159981.SZ，策略实现在 `src/etfmm/strategy_nohedge.py`（`CODE_VERSION=159981_NO_HEDGE_QMT_V12_UNCAPPED_EXIT`）。

运行时由四块组成：

| 模块 | 职责 |
| --- | --- |
| 事件引擎 `engine.py` | 驱动 Tick、定时任务与交易日边界，向策略提供 `g` / `log` / `order` 等 JoinQuant 兼容全局 |
| 行情源 `feeds.py` | `QmtFeed` 订阅 MiniQMT 实时 Tick；`ReplayFeed` 回放本地 parquet/csv/jsonl |
| 交易适配 `brokers.py` | `PaperBroker` 本地撮合；`XtQuantBroker` 连接券商账户下单撤单 |
| 策略 `strategy_nohedge.py` | ETF 单腿做市：报价、库存、退出流程、逆向选择保护 |

## 功能一览

- **被动双边报价**：以盘口微价 EMA 作为公允价，叠加库存偏斜得到保留价，买价不高于买一、卖价不低于卖一，只做盘口外的被动挂单。
- **单笔 5,000 元上限**：数量按 `min(5000 / 限价, max_quote_shares)` 反算，再按 100 份向下取整；可用资金、可卖数量、库存额度只会进一步缩小委托。
- **100,000 元持仓硬顶**：额度从上限中扣除 `持仓股数 × 中价` 与未成交买单占用（按剩余量 × `max(中价, 委托价)` 计），超过即强制转为只减仓。
- **一次清仓**：退出阶段先撤旧挂单，再按可卖数量一次性提交卖单，不受 5,000 元上限约束（`exit_notional_cap=OFF`）。
- **多层止损**：当日亏损 0.25%、峰值回撤 1.25%、持仓浮亏 50bp 持续 30 秒、隔夜库存，均可触发只减仓。
- **逆向选择保护**：成交后 markout 统计 + 盘口失衡 + 订单流（OFI）联合判断，先加宽报价、再缩小规模、最后暂停单边。
- **行情与订单自愈**：行情陈旧即撤单不报价，策略层与引擎层双看门狗，订单查询连续失败后停止报价。
- **本地 PnL 监控台**：内置 HTTP 服务，实时展示损益、权益曲线、盘口、库存、风险状态与挂单。
- **配置分层校验**：`pydantic` 强类型配置，`settings.yaml` → `--config` → `settings.local.yaml` → 命令行四级合并。

启动日志会打印当前生效的两道金额约束：

```text
STRATEGY_START 策略启动 ... max_inventory_notional=100000.00 max_order_notional=5000.00 exit_notional_cap=OFF
```

## 目录结构

```text
config/
  settings.yaml                 默认配置（入库）
  settings.local.example.yaml   本机配置模板
  settings.local.yaml           本机配置（不入库）
src/etfmm/
  cli.py                        Typer 子命令
  settings.py                   pydantic 配置模型与合并
  engine.py                     JoinQuant 兼容事件引擎
  feeds.py                      ReplayFeed / QmtFeed
  brokers.py                    PaperBroker / XtQuantBroker
  strategy_nohedge.py           单腿 ETF 做市策略
  dashboard.py, web/            本地 PnL 监控台
  models.py, symbols.py         数据模型与代码格式转换
tests/                          CLI / 配置 / 监控台冒烟测试
```

## 快速开始

需要 Python 3.13 或更高版本，依赖与虚拟环境由 `uv` 管理：

```powershell
uv sync --dev
uv run etfmm --help
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run pyrefly check
```

入口同时支持 `uv run etfmm ...` 与 `uv run python -m etfmm ...`。

## 命令

| 命令 | 行情 | 账户 | 说明 |
| --- | --- | --- | --- |
| `replay` | 本地 Tick 文件 | 模拟 | 需 `--data-dir`；支持 `.parquet` / `.csv` / `.jsonl` |
| `qmt-paper` | QMT | 模拟 | 本地模拟账户，使用 `--capital` 作为初始权益 |
| `qmt-nohedge` | QMT | 模拟 | 单腿做市主入口，无需 PCF |
| `account-monitor` | QMT | 只读真实账户 | 自动打开监控页，不下单、不撤单 |
| `qmt-nohedge-live` | QMT | 实盘 | 提交 ETF 股票委托，需确认口令 |
| `qmt-live` | QMT | 实盘 | 股票 + 期货委托 |
| `check` | QMT | — | 检查 xtdata 连接与 ETF Tick 可用性，输出 JSON |

`replay`、`qmt-paper`、`qmt-live` 在构造引擎时会校验 PCF 与合约元数据文件是否存在。仓库未附带 `data/159981_pcf.csv` 与 `data/159981_contract_metadata.csv`，且当前只有 ETF 单腿策略实现，因此**实际可用入口是 `qmt-nohedge`、`qmt-nohedge-live` 与 `check`**；若已备好这两份 CSV，用 `--pcf` / `--metadata` 指向即可。

常用选项：

| 选项 | 作用 |
| --- | --- |
| `--config` | 追加一份 YAML 配置（低于 `settings.local.yaml`、高于 `settings.yaml`） |
| `--strategy` | 替换 JoinQuant 兼容策略模块路径 |
| `--capital` | 模拟账户初始资金，或实盘上报权益 |
| `--output` | 结果文件目录；缺省与日志目录 `runtime.log_dir` 相同 |
| `--execution-mode` | 模拟撮合模式：`queue` / `touch` / `immediate` |
| `--duration-seconds` | 运行指定秒数后停止；缺省运行到 `runtime.stop_at` |
| `--stop-at` | 本地停止时间，`HH:MM` 或 `HH:MM:SS` |
| `--qmt-ip` / `--qmt-port` | MiniQMT 行情服务地址与端口 |
| `--qmt-path` / `--stock-account` | 实盘 `userdata_mini` 目录与股票资金账号 |
| `--dashboard/--no-dashboard`、`--dashboard-host`、`--dashboard-port` | 控制本地监控台 |
| `--live-confirm` | 实盘确认口令 `I_UNDERSTAND_LIVE_TRADING` |

### 接入 MiniQMT

先登录 MiniQMT 客户端，`qmt.path` 指向 xttrader 连接的 `userdata_mini` 目录，`qmt.stock_account` 填券商资金账号。把本项目安装到 MiniQMT 使用的解释器（`xtquant` 作为依赖从 PyPI 安装，已声明在 `pyproject.toml`）：

```powershell
uv pip install --python $PythonExe -e .
& $PythonExe -m etfmm check
& $PythonExe -m etfmm qmt-nohedge --capital 100000 --duration-seconds 60
& $PythonExe -m etfmm qmt-nohedge-live --live-confirm I_UNDERSTAND_LIVE_TRADING --capital 100000 --duration-seconds 60
```

`qmt-nohedge` 只读行情、用本地模拟账户撮合；`qmt-nohedge-live` 读取所填账户的可用资金与可卖数量，并按同一套固定金额上限提交真实委托。

> 实盘适配器按账户查询委托，退出或行情停滞时可能撤销账户内其它挂单，也会接管已有的 159981 持仓。请使用策略专用账户，先用模拟入口核对参数与行情。

## 策略机制

### 报价模型

1. 预处理 Tick：双边有效盘口（`bid > 0` 且 `ask >= bid`）直接入缓存；单边盘口（涨跌停）与停牌 Tick 也入缓存用于风控观测，缺失边记 0（此时只撤单、不报价），缺失最新价时用双边中价或存留边，同时记录成交量、涨跌停与停牌标记。
2. 公允价：微价 `micro = (bid × ask_volume + ask × bid_volume) / (bid_volume + ask_volume)`，再按指数平滑 `fair = (1 - α) × fair + α × micro`（`fair_ema_alpha`，默认 0.05）。
3. 库存偏斜：`skew_scale_qty` 取 `inventory_skew_reference_fraction`（默认 5%）权益对应的股数，保留价 `reservation = fair × (1 - inventory_skew_bps × ratio × 1e-4)`，`ratio = (持仓 - 目标库存) / skew_scale_qty`。
4. 半价差：`half = max(etf_tick, price × (fee_rate + minimum_edge_bps × half_spread_factor × 1e-4))`，手续费全额计入，只有最小边际利润被 `half_spread_factor` 缩放。
5. 报价：`买价 = floor(min(reservation - half, 买一))`，`卖价 = ceil(max(reservation + half, 卖一))`，再夹取涨跌停区间。买价从不高于买一、卖价从不低于卖一，因此始终是盘口外的被动单。

`5%` 权益在这里只是偏斜尺度，不再作为库存软上限（启动日志 `soft_inventory=OFF`）；唯一的库存硬约束是 100,000 元市值。

### 金额与数量约束

| 约束 | 实现 |
| --- | --- |
| 单笔金额 | `qty = min(int(max_order_notional / 限价), max_quote_shares)`，最终按 `etf_lot`（100 份）向下取整 |
| 可用资金 | 买入数量再取 `min(qty, 可用资金 / (限价 × (1 + 费率)))`，整手取整 |
| 可卖数量 | 卖出数量取 `min(qty, 可卖数量)` |
| 库存额度 | `max_inventory_notional - 持仓 × 中价 - Σ(未成交买单剩余 × max(中价, 委托价))`，为负时禁止买入 |
| 持仓硬顶 | 持仓市值（按中价）超过 100,000 元即打 `ETF_INVENTORY_HARD_BREACH`，立即只减仓 |

`max_quote_shares` 默认 30,000 份，只有价格低于约 0.167 元时才会先于金额上限生效。任何一道约束把数量压到 0 都会记一条 `ETF_QUOTE_SKIP`，并说明原因（`lot_rounding`、`max_qty_zero` 等）。

价格跳变或成交回报延迟仍可能让市值短暂越过阈值，此时以退出流程兜底。

### 退出与止损

触发只减仓后，策略停止新报价，转入清仓：

| 触发条件 | 关键日志 | 当日能否自动恢复 |
| --- | --- | --- |
| 持仓市值超 100,000 元 | `ETF_INVENTORY_HARD_BREACH` | 否 |
| 权益跌破日初的 `daily_loss_fraction`（0.25%） | `ETF_DAY_STOP` | 否 |
| 权益较峰值回撤超 `drawdown_fraction`（1.25%） | `ETF_DRAWDOWN_STOP` | 否 |
| 持仓浮亏超 `position_stop_bps`（50bp）且持续 30 秒 | `ETF_POSITION_STOP_ARMED` → `ETF_POSITION_STOP` | 是，清仓后解除 |
| 11:25 午间退出窗口 | `ETF_BREAK_EXIT` | 是，下午窗口恢复 |
| 14:45 尾盘退出窗口 | `ETF_CLOSE_EXIT` | 否 |
| 日初存在隔夜库存 | `ETF_CARRY_INVENTORY` | 否，全天只减仓 |

清仓单的执行规则：

- 先撤掉活动委托；撤单需距上次撤单超过 `cancel_wait_seconds`（0.5 秒）、挂单存活超过 `exit_order_ttl_seconds`（1.5 秒），撤单尝试达 3 次升级为 `ETF_EXIT_CANCEL_ESCALATE`。
- 订单查询不可用时只等待（`ETF_EXIT_WAIT_ORDER_QUERY`），不提交新委托；无行情、停牌或行情陈旧时等有效 Tick（`ETF_EXIT_WAIT_QUOTE`）。
- 清仓单数量为 `min(持仓, 可卖)`，价格取 `买一 - exit_limit_ticks × etf_tick` 并向下取整，不受 5,000 元上限与整手规则限制；被拒绝记 `ETF_EXIT_REJECT`，成交归零后记 `ETF_EXIT_COMPLETE`。
- 退出状态下决策间隔缩短为 `exit_process_interval_seconds`（0.25 秒）；行情恢复后的首个有效 Tick 会继续清仓（`FEED_RECOVERED`）。

### 逆向选择保护

开关为 `adverse_selection_enabled`，默认开启，三个层次依次收紧：

1. **加宽**：实时与历史 markout 按年龄衰减加权，风险超过 `adverse_markout_warn_bps`（4bp）后线性加宽，最多 `adverse_markout_max_widen_ticks`（3 档）。
2. **缩量**：规模系数 `max(adverse_size_floor, 1 - (1 - floor) × risk / pause_bps)`，最低缩到 1/4。
3. **暂停**：风险达 `adverse_markout_pause_bps`（8bp）、趋势反向超过 `trend_pause_bps`（15bp），或盘口失衡（阈值 0.5）叠加 OFI（阈值 2.0，30 秒窗口）且 markout 达 4bp 时，暂停对应方向报价。

markout 观察点为成交后 1/3/9/30/60 秒，参与统计最近 50 笔成交；状态变化记 `ADVERSE_STATE_CHANGE`，周期诊断记 `ADVERSE_SELECTION`。

### 时段与调度

| 时间 | 动作 |
| --- | --- |
| 09:00 | 引擎切换交易日，调用 `before_trading_start` |
| 09:10 | 盘前准备：重置状态、重新订阅行情 |
| 09:15–11:30 / 13:00–15:00 | 连续交易时段 |
| 09:31–11:25 / 13:31–14:45 | 允许报价的窗口，窗口外只撤单 |
| 09:16–11:30 / 13:01–15:00 | 行情看门狗分钟网格 |
| 11:25 / 14:45 | 午间与尾盘退出窗口 |
| 14:55 | 撤销全部挂单 |
| 15:30 | 日终回调（`after_trading_end`、日终记录） |
| 15:31 | `hard_stop`，实盘循环强制退出，避免跨日持仓 |

窗口外决策会记 `ETF_SESSION_CLOSED` / `ETF_QUOTE_WINDOW_CLOSED` 并撤单，不会残留报价。

### 故障自愈

- **行情陈旧**：最新 Tick 超过 `quote_max_age_seconds`（4 秒）、停牌或缺失时，撤单并停止报价（`ETF_QUOTE_UNAVAILABLE`）。
- **策略层看门狗**：定时比对最后 Tick 时间，判定停滞即按 `watchdog_cancel_retry_seconds` 重试撤单（`FEED_WATCHDOG_STALL`）；开盘静默期（`open_silence_until`）内不误判。
- **引擎层看门狗**：实盘循环中超过 `feed_stall_seconds`（5 秒）无 Tick，撤全部委托并按 1 秒重试，恢复后由 `_process_tick` 记 `FEED_WATCHDOG_RECOVERED`。
- **订单查询失败**：连续 `order_query_failure_limit`（3 次）失败即视为状态未知，停止报价（`ETF_ORDER_QUERY_BLOCK`），恢复后记 `ETF_ORDER_QUERY_RECOVERED`。
- **持仓快照过期**：实盘持仓查询成功时间超过 `position_refresh_seconds`（5 秒）时拒绝下单（`QMT_ORDER_BLOCKED_STALE_POSITIONS`）。
- **委托可见性**：已提交但尚未出现在查询结果中的委托，在 `order_visibility_seconds`（5 秒）内仍视为活动，避免重复下单。

## 配置

参数集中在 `config/settings.yaml`（入库），本机专属内容写在 `config/settings.local.yaml`（不入库，模板见 `config/settings.local.example.yaml`）：

```yaml
# config/settings.local.yaml
qmt:
  ip: 127.0.0.1
  port: 58610
  path: E:\zx_qmt\中信证券QMT交易终端_pc1\userdata_mini
  stock_account: "资金账号"
```

合并优先级从低到高为：`settings.yaml` → `--config` 指定文件（亦可用环境变量 `ETFMM_CONFIG`）→ `settings.local.yaml` → 命令行参数。相对路径一律相对项目根目录解析，配置由 `pydantic` 校验，越界或类型错误在启动时报错。

| 段 | 内容 |
| --- | --- |
| `runtime` | 初始资金、撮合模式、输出与日志目录、交易日/收盘/硬停止时间、行情停滞阈值 |
| `qmt` | xtdata 地址与端口、`userdata_mini` 路径、股票与期货账号 |
| `broker` | 费率、整手、最小变动价位、成交量占比、滑点、委托状态码、期货保证金与合约参数 |
| `feed` | 回放标的过滤、涨跌停估算倍数、结算价取数时点 |
| `dashboard` | 监控台开关、监听地址与端口、刷新周期、曲线点数、日志条数 |
| `strategy` | 做市参数：金额上限、报价、库存偏斜、风控、逆向选择、调度时点 |

两点需要注意：

- `broker` 段的 `fee_rate`、`etf_tick`、`etf_lot` 会覆盖策略 `CFG` 中的同名参数，费率与规格只有一处来源。
- `strategy` 段允许额外键并原样透传给 `CFG`（方便临时调参），键名写错不会报错；其它五段都是 `extra="forbid"`，拼错即启动失败。

## PnL 监控台

`qmt-nohedge`、`qmt-nohedge-live` 与 `qmt-paper`、`qmt-live` 默认启动本地监控页，并在交易开始后自动用系统默认浏览器打开页面。启动日志输出 `DASHBOARD_READY` 与地址：

```text
http://127.0.0.1:8765/
```

页面分区：日内与累计 PnL、账户权益、最大回撤、PnL 曲线（可切日内/本次运行）、盘口与策略公允价、持仓与库存额度进度、执行保护状态、活动委托、最近日志。前端按 `dashboard_refresh_seconds`（默认 1 秒）轮询 `/api/snapshot`，页面隐藏时自动降频到 5 秒以上。

| 路由 | 内容 |
| --- | --- |
| `GET /`、`/index.html` | 监控页 |
| `GET /assets/dashboard.css`、`/assets/dashboard.js` | 静态资源 |
| `GET /api/snapshot` | 引擎快照 JSON |
| `GET /api/health` | `{"ok": true}` |

服务在后台线程运行，端口占用或静态资源异常只记 `DASHBOARD_START_FAILED`，不会中止交易。临时改端口用 `--dashboard-port`，关闭页面用 `--no-dashboard`；如需保留页面但不自动开浏览器，将 `dashboard.open_browser` 设为 `false`。

只看真实账户、不启动交易时使用：

```powershell
etfmm account-monitor
```

该入口只查询真实 QMT 账户的权益、持仓、委托和成交并刷新页面。运行层会强制拦截 `order`、`order_target` 与 `cancel_order`，不会向券商提交委托。

## 运行输出

- 日志：控制台同步输出，并追加写入 `runtime.log_dir`（默认 `.logs/strategy_log.txt`）。
- 结果：写入 `runtime.output_dir`，默认与 `runtime.log_dir` 相同（即 `.logs/`），可用 `--output` 分离
  - `fills.csv`：成交明细（本地模拟账户记录完整，实盘以券商成交查询为准）
  - `orders.csv`：委托事件（`SUBMIT` / `FILL` / `CANCEL` 等）
  - `records.csv`：周期性策略指标（持仓、公允价、趋势、权益、库存市值、退出状态、逆向选择风险）
  - `summary.json`：运行模式、策略版本、起止权益、总收益率、成交笔数、持仓快照

`.logs/` 不入库；用 `--output` 指向项目内其它目录时，该目录需自行加入 `.gitignore`。

查看警告或错误时，先看首行。`记录位置` 指打出日志的文件、行号和函数，`出错位置` 指 Python 异常实际抛出的位置。运行异常会给出失败阶段、原因和处理结果，完整堆栈附在下一行。券商委托或撤单错误回报会带上委托编号、错误码和券商原文。

例如，`RUNTIME_TICK_FAILED | 阶段=读取行情队列 | 处理=主循环继续 | 异常=OSError: 行情队列读取失败` 表示本轮读取行情失败，进程仍在运行。`RUNTIME_START_FAILED` 表示启动中止，`RUNTIME_FAILED` 表示运行异常终止，`RUNTIME_INTERRUPTED` 表示手动中断。

常用日志标签：

| 标签 | 含义 |
| --- | --- |
| `STRATEGY_START` / `MODEL_READY` | 启动参数、模型就绪 |
| `ETF_QUOTE` / `ETF_QUOTE_SKIP` / `ETF_QUOTE_CAP` | 报价提交、跳过原因、触发金额或额度上限 |
| `ETF_DIAG` | 30 秒一次的策略诊断（公允价、偏斜、保留价、半价差、目标报价） |
| `ETF_FILL` | 成交回报（含价差捕获 bp） |
| `ETF_EXIT` / `ETF_EXIT_COMPLETE` / `ETF_EXIT_BLOCKED` | 清仓提交、完成、受阻 |
| `ETF_DAY_STOP` / `ETF_DRAWDOWN_STOP` / `ETF_POSITION_STOP` | 止损触发 |
| `FEED_WATCHDOG_STALL` / `FEED_RECOVERED` | 行情停滞与恢复 |
| `ADVERSE_SELECTION` / `ADVERSE_STATE_CHANGE` | 逆向选择诊断与状态切换 |

## 开发

```powershell
uv run pytest
uv run ruff check .
uv run ruff format .
uv run pyrefly check
```

类型检查由 `pyrefly` 负责，配置在 `pyproject.toml` 的 `[tool.pyrefly]`：默认使用 `strict` 预设，检查 `src/etfmm` 与 `tests`。策略模块 `strategy_nohedge.py` 依赖运行时注入的 `g` / `log` / `order` 等 JoinQuant 全局对象，静态分析无法解析，因此从检查范围中排除。

现有测试集中在 CLI 参数校验、配置合并与监控台接口，属于冒烟级覆盖；报价、风控与退出流程尚未有自动化测试，改动后建议先用 `qmt-nohedge` 加 `--duration-seconds` 做实盘行情下的短时验证。

## 已知限制

- 仓库只有 ETF 单腿策略，没有对冲策略实现；`replay`、`qmt-paper`、`qmt-live` 因缺少 PCF/合约元数据文件无法直接启动（见上文命令说明）。
- 实盘成交明细依赖 `query_stock_trades`，查询失败时退回按委托成交量增量估算，`fills.csv` 可能不完整。
- 回放模式下涨跌停价由最新价乘 `limit_up_multiplier` / `limit_down_multiplier` 估算，停牌标记恒为 `False`，与真实盘口存在差异。
- 本地模拟账户不做 T+1 限制，可卖数量始终等于总持仓，与真实账户规则不同。
- 实盘适配器会处理账户内已有的 159981 委托与持仓，务必使用策略专用账户。
- 回放只扫描 `--data-dir` 一层目录，文件名需匹配 `feed.replay_symbols`（默认 `159981`）或 `feed.replay_products`。
