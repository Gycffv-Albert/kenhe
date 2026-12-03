# qmtmm.l1 — L1 快照做市

基于一档/多档 tick 快照的 ETF 做市策略。四个层彼此解耦，换数据只改读取口径，
其余模块只吃 `DayBook` 里的 numpy 数组。

```
data.py        快照读取与口径统一（去重、剔集合竞价、多档校验、盘口质检）
     │
fill_prob.py   成交概率：KM 生存曲线 + Poisson GLM 估 λ(δ)=A·e^(−κδ)、折损率 ρ
signals.py     信号：微价格、多档不平衡、OFI、主动流劈分 → ridge 预测未来 n 期变动
     │
as_l1.py       AS 定价：保留价 + 半价差 + 库存偏移 + 取整/不穿价/参与率约束
     │
backtest_l1.py 撮合：触价 + ρ 抽样、maker/taker 费、markout 分解、清仓
     │
strategy.py    ★ 门面：标定 → 报价 → 回测 → 存盘（实盘只需要这一个类）
config.py      ★ 全部可调参数，支持 JSON 往返
```

## 快速开始

```python
from qmtmm.l1 import MarketMaker, StrategyConfig, spec_for
from qmtmm.l1.data import load_period

spec = spec_for("159981")
books = load_period("data/159981/ticks", spec)

# 标定（6 天窗口 ≈ 24 小时行情，每天 4 小时）
mm = MarketMaker.calibrate(spec, books, StrategyConfig(struct_days=6, short_days=6))
mm.save("models/159981.json")

# 回测
result = mm.backtest(books[-5:])
print(result.total_pnl, result.fills, result.capture_mean)

# 实盘：每 3 秒喂一个快照
from qmtmm.l1 import Snapshot
mm = MarketMaker.load("models/159981.json")
mm.update(Snapshot(ts=1.79e9, bid=1.920, ask=1.921, bid_vol=5400, ask_vol=3200))
quote = mm.quote(position=120.0, sellable_lots=120.0)
# quote.bid_price / ask_price 为 None 表示该边不报
```

命令行（研究用，输出 CSV + 文本报告）：

```bash
python -m qmtmm.l1 --symbol 159981 --source replay --walk-forward
python -m qmtmm.l1 --symbol all --source auto
```

## 关键参数与取值依据

| 参数 | 默认 | 依据 |
|---|---|---|
| `signal_alpha` | 1.0 | 信号输出已是 tick 单位的预测，实测校准良好（预测 −0.34 → 实际 −0.39），不需要打折 |
| `ira` | 1.0 | 持仓到 `target_lots` 时报价中心偏半个价差 |
| `target_lots` | 200 | G 的锚点应锚在目标仓位，不是持仓上限（锚上限会被规模稀释） |
| `max_participation` | 0.3 | 单笔不超过对手档挂量三成；不设会让回测严重高估 |
| `hold_snapshots` | 20 | 撤单主要由价格变动触发，这个上限只拦“价格不动排队尾” |
| `flat_at_close` | True | 隔夜跳空是回测里最大的单笔亏损来源 |
| `struct_days` | 6 | κ 的日间变异：4 天 15.6% → 12 天 7.6%；6 天在稳定与时效之间 |
| `short_days` | 6 | 信号 IC 在 6 天窗口已有 0.21~0.30，更长没有增益 |

## 回测口径的三层

```
全样本（一次性拟合跑全程）  有未来函数，只能做敏感性上界
walk-forward（逐日重拟合）  参数干净，但仍含“参数选择偏差”
再乘 ρ 折扣                 撮合假设（无排队位置、无冲击）也打掉，用于预算
```

汇报用 walk-forward，做预算再打 ρ 折扣，**不要引用全样本数字当预期**。

## 目录

```
src/qmtmm/l1/
  __init__.py     公开 API（MarketMaker / StrategyConfig / Snapshot / spec_for）
  config.py       参数 dataclass，JSON 往返
  strategy.py     门面：calibrate / quote / backtest / walk_forward / save / load
  data.py         快照读取、口径统一、盘口质检
  fill_prob.py    成交概率模型
  signals.py      信号与马尔可夫状态表
  as_l1.py        AS 报价引擎
  backtest_l1.py  撮合与绩效
  params.py       α、β 标定
  policy.py       报价参数网格搜索与 λ 检验
  gp_l1.py        GP 原型（价差马尔可夫链 + 策略迭代）
  __main__.py     命令行入口
tests/l1/         264 个单测
tools/            下载、体检、一键标定、λ 检验
```

## 已知限制

- **撮合乐观**：只有触价 + ρ 抽样，没有排队位置、没有冲击成本。真实成交率取决于你的
  队列位置和系统延迟。
- **数据要求**：至少 20 个交易日；盘口质检要求“成交打在盘口上”的比例 >70%、“成交落在
  价差内”低于 5%（转债 20%）。
- **股票不支持**：卖出要缴千分之一印花税，当前只有对称费率。
