"""用 quantstats 生成业绩分析 HTML。

口径说明：
- 逐日独立回测（每日空仓入场、尾盘清仓），当日 PnL 即当日盈亏。
- 日收益率 = 当日 PnL / 资金占用，占用取该标的推荐配置下的 peak_lots × 一手市值。
- 拆出趋势项：把做市净收入和持仓损益分别累加，看收益到底由哪一端驱动。
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import dataclasses

import pandas as pd

from qmtmm.l1 import MarketMaker, StrategyConfig, spec_for
from qmtmm.l1.data import load_period


def daily_curve(symbol: str, params: dict | None, window: tuple[int, int] | None = None):
    """逐日回测，返回 (日期, 做市净, 持仓, 总PnL, 峰值手数, 一手市值)。

    Args:
        symbol: 六位代码。
        params: 参数覆盖，来自 derived_params.json。
        window: 起止日期切片，``None`` 用全部交易日。
    """
    spec = spec_for(symbol)
    books = load_period(f"data/{symbol}/ticks", spec)
    if window:
        books = books[window[0]:window[1]]
    if not books:
        raise SystemExit(f"{symbol} 没有数据")

    unit = float(books[-1].mid[-1]) * spec.lot

    # 逐日滚动标定，与结论页、derive_params 保持同一口径（样本外）。
    # 用全样本标定会让模型"看过"回测那段行情，做市净虚高约 70%。
    warmup, train = 12, 15
    w = min(warmup, len(books) - 3)
    rows = []
    for index in range(w, len(books)):
        history = books[max(0, index - train):index]
        base = MarketMaker.calibrate(
            spec, history,
            StrategyConfig(struct_days=len(history), short_days=min(5, len(history))),
        )
        cfg = dataclasses.replace(
            base.config,
            ira=float(params.get("ira", base.config.ira)) if params else base.config.ira,
            target_lots=float(params.get("target_lots", base.config.target_lots)) if params else base.config.target_lots,
            hold_snapshots=int(params.get("hold_snapshots", base.config.hold_snapshots)) if params else base.config.hold_snapshots,
            reprice_ticks=int(params.get("reprice_ticks", base.config.reprice_ticks)) if params else base.config.reprice_ticks,
            signal_alpha=float(params.get("signal_alpha", base.config.signal_alpha)) if params else base.config.signal_alpha,
            max_participation=float(params.get("max_participation", base.config.max_participation)) if params else base.config.max_participation,
            order_value=float(params["order_value"]) if params and params.get("order_value") else base.config.order_value,
            eod_reduce_minutes=float(params.get("eod_reduce_minutes", base.config.eod_reduce_minutes)) if params else base.config.eod_reduce_minutes,
            eod_bid_scale=float(params.get("eod_bid_scale", base.config.eod_bid_scale)) if params else base.config.eod_bid_scale,
        )
        mm = MarketMaker(spec, cfg, base.fill_model, base.signal_model,
                         base.median_spread_ticks, base.beta, base.alpha)
        book = books[index]
        result = mm.backtest([book])
        rows.append(
            {
                "day": pd.Timestamp(book.day),
                "market": result.spread_income_yuan - result.fee_total,
                "inventory": result.inventory_pnl,
                "total": result.total_pnl,
                "peak": float(np.max(np.abs(result.position))),
            }
        )
    frame = pd.DataFrame(rows).set_index("day").sort_index()
    frame["unit"] = unit
    return frame


def to_returns(frame: pd.DataFrame, capital: float) -> pd.Series:
    """日收益率序列。"""
    series = frame["total"] / capital
    series.index = pd.to_datetime(frame.index)
    series.name = "L1 MM"
    return series


def build(symbol: str, params: dict | None, out: Path, capital: float | None = None) -> dict:
    """跑一条标的并写出 HTML。"""
    import quantstats as qs

    frame = daily_curve(symbol, params)
    unit = float(frame["unit"].iloc[0])
    if capital is None:
        capital = float(frame["peak"].max()) * unit * 1.15
    rets = to_returns(frame, capital)

    out.parent.mkdir(parents=True, exist_ok=True)
    qs.reports.html(
        rets,
        output=str(out),
        title=f"L1 Market Making · {symbol}",
        download_filename=str(out),
        periods_per_year=250,
    )

    market = frame["market"] / capital
    inv = frame["inventory"] / capital
    summary = {
        "symbol": symbol,
        "days": int(len(frame)),
        "start": str(frame.index[0].date()),
        "end": str(frame.index[-1].date()),
        "capital": round(capital, 2),
        "total_pnl": round(float(frame["total"].sum()), 2),
        "market_pnl": round(float(frame["market"].sum()), 2),
        "inventory_pnl": round(float(frame["inventory"].sum()), 2),
        "cum_return": round(float(rets.sum()) * 100, 3),
        "market_return": round(float(market.sum()) * 100, 3),
        "inventory_return": round(float(inv.sum()) * 100, 3),
        "win_days": int((frame["total"] > 0).sum()),
        "max_dd": round(float(qs.stats.max_drawdown(rets)) * 100, 3),
        "sharpe": round(float(qs.stats.sharpe(rets, periods=250)), 2),
        "sortino": round(float(qs.stats.sortino(rets, periods=250)), 2),
        "vol_ann": round(float(qs.stats.volatility(rets, periods=250)) * 100, 2),
        "output": str(out),
    }
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="quantstats 业绩分析")
    parser.add_argument("symbols", nargs="*", default=["159981", "159980"])
    parser.add_argument("--params", default="reports/derived_params.json")
    parser.add_argument("--out-dir", default="reports")
    args = parser.parse_args()

    params_all = {}
    path = Path(args.params)
    if path.exists():
        params_all = json.loads(path.read_text(encoding="utf-8"))

    summaries = []
    for symbol in args.symbols:
        out = Path(args.out_dir) / f"quantstats_{symbol}.html"
        info = build(symbol, params_all.get(symbol), out)
        summaries.append(info)
        print(
            f"{symbol}  {info['days']:3d}天  {info['start']}~{info['end']}  "
            f"本金{info['capital']/1e4:6.1f}万  总PnL{info['total_pnl']:+8.0f}  "
            f"做市{info['market_pnl']:+8.0f}  持仓{info['inventory_pnl']:+7.0f}  "
            f"累计{info['cum_return']:+6.2f}%  夏普{info['sharpe']:5.2f}  "
            f"最大回撤{info['max_dd']:6.2f}%"
        )

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    (Path(args.out_dir) / "quantstats_summary.json").write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
