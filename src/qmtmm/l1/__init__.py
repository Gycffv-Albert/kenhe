"""L1 快照做市：数据口径、成交概率、信号、AS 定价、回测与实盘门面。

对外只需要两个名字：

- :class:`~qmtmm.l1.strategy.MarketMaker`：标定 → 报价 → 回测 → 存盘。
- :class:`~qmtmm.l1.config.StrategyConfig`：全部可调参数，可序列化成 JSON。

典型的实盘用法::

    from qmtmm.l1 import MarketMaker, StrategyConfig, Snapshot

    mm = MarketMaker.calibrate(spec, books, StrategyConfig(struct_days=6))
    mm.save("models/159981.json")

    mm = MarketMaker.load("models/159981.json")
    mm.update(Snapshot(ts=..., bid=1.92, ask=1.921, bid_vol=5400, ask_vol=3200))
    quote = mm.quote(position=120.0, sellable_lots=120.0)

底层模块仍可单独使用（``data`` / ``fill_prob`` / ``signals`` / ``as_l1`` /
``backtest_l1``），它们只依赖 numpy 数组，不依赖这个门面。
"""

from __future__ import annotations

from qmtmm.l1 import as_l1, backtest_l1, data, fill_prob, gp_l1, params, policy, signals
from qmtmm.l1.config import StrategyConfig
from qmtmm.l1.data import DayBook, InstrumentSpec, infer_spec, spec_for
from qmtmm.l1.strategy import MarketMaker, Snapshot, snapshot_from_book

__all__ = [
    "MarketMaker",
    "Snapshot",
    "snapshot_from_book",
    "StrategyConfig",
    "DayBook",
    "InstrumentSpec",
    "infer_spec",
    "spec_for",
    "as_l1",
    "backtest_l1",
    "data",
    "fill_prob",
    "gp_l1",
    "params",
    "policy",
    "signals",
]

__version__ = "0.2.0"
