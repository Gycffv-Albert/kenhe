# 159981 MiniQMT 单腿 ETF 固定金额上限版

由外部 Python 使用 `xtquant.xtdata` 订阅 159981.SZ，券商委托入口使用 `XtQuantTrader` 连接股票账户。

普通做市买单和卖单的单笔上限为 5,000 元，按限价乘份数计算。普通委托按 100 份向下取整，可用资金、可卖数量、库存余量和风控可能进一步缩小委托。

ETF 持仓硬上限为 100,000 元。策略从上限中扣除持仓市值和未成交买单。持仓按买卖一档中价估算，挂单按中价和委托价的较高值计入额度。价格跳变或成交回报延迟可能使市值短暂超过阈值。原 5% 权益尺度用于库存偏斜计算。

超过硬上限时进入退出流程。确认旧挂单已处理后，清仓单按当前可卖份数一次提交。行情停更期间等有效报价，已处于退出状态时在行情恢复首个有效 Tick 继续清仓。

启动日志应显示 `max_inventory_notional=100000.00 max_order_notional=5000.00 exit_notional_cap=OFF`。

## 启动

先登录 MiniQMT（中信证券 QMT 交易终端，`E:\zx_qmt\中信证券QMT交易终端_pc1\bin.x64\XtItClient.exe`）。本机 QMT 路径与资金账号写在 `config\qmt.local.psd1`（不入库，模板见 `config\qmt.example.psd1`）：

```powershell
# config\qmt.local.psd1
@{
    QmtPath      = 'E:\zx_qmt\中信证券QMT交易终端_pc1\userdata_mini'
    StockAccount = '5216389'
    PythonExe    = 'C:\Users\yh\AppData\Local\Programs\Python\Python313\python.exe'
    QmtIp        = '127.0.0.1'
    QmtPort      = 58610
}
```

`QmtPath` 是 xttrader 连接用的 `userdata_mini` 目录，`StockAccount` 是券商资金账号，`PythonExe` 是含 `xtquant` 的解释器。两个入口脚本会自动读取该配置，命令行参数优先，`-ConfigFile` 可指定其它配置文件。

```powershell
& $PythonExe -m pip install -r requirements-qmt.txt
.\scripts\run_qmt_nohedge.ps1 -Capital 100000 -DurationSeconds 60       # QMT 行情 + 本地模拟账户
.\scripts\run_qmt_nohedge_live.ps1 -Capital 100000 -DurationSeconds 60  # QMT 行情 + 实盘委托
```

模拟入口接收 QMT 行情并使用本地模拟账户，`-Capital` 指定模拟权益。券商委托入口读取所填 QMT 股票账户的可用资金和可卖数量，使用同一套固定金额上限。

券商委托入口会向指定账户提交和撤销委托。适配器按账户查询委托，退出或行情停滞时可能撤销账户中其他挂单，也会处理已有的 159981 持仓。请使用策略专用账户，先用模拟入口核对参数和行情。

已完成离线参数、下单数量及订单保护验证。本机 `5216389` 账户已验证 xttrader 连接与资产查询（`connect=0`、`subscribe=0`）。实际下单和成交回报仍需在交易时段核对。
