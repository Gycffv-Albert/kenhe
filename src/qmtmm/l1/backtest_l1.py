"""回测层：在 L1 快照上撮合 AS 报价，并把盈亏拆成价差与 markout。

撮合规则写死，不留“中价穿过就算成交”的作弊口子：

1. 挂单在快照 ``k`` 挂出，最早在 ``k+1`` 参与撮合；
2. 买单被“卖一跌到我的价”或“有成交打在我不高于我的价”触发（卖单对称），
   这叫**触价**；
3. 触价不等于成交，按 ``ρ = 折损率 × ρ_scale`` 抽一次伯努利；ρ 按报价
   相对盘口的位置分三档（改进价 / 排队价 / 深度价），由 ``queue_alpha``
   与盘口量再修正；
4. 单层模式的报价目标不变就保留挂单和队列位置，只有目标价变化才撤单重报；
   多层模式的老单另按 ``hold_snapshots`` 轮换——同价撤单重挂会把排队位置
   永远排到队尾，是明显的低估。

每笔成交都记两个数：``capture``（成交价相对当时中价占了多少 tick）和
``markout``（之后 1/5/20 个快照中价朝不利方向走了多少）。两者相加就是
这笔做市的净边际；``capture`` 高但 ``markout`` 更负，说明在被逆向选择。
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field

import numpy as np

from qmtmm.l1.as_l1 import ASQuoter
from qmtmm.l1.data import DayBook
from qmtmm.l1.fill_prob import FillModel, queue_rho

# 默认 markout 观察窗（快照数）
MARKOUT_HORIZONS = (1, 5, 20)

# ρ 敏感性扫描的缩放系数
RHO_SCALES = (0.2, 0.4, 0.6, 0.8, 1.0)

# 插队系数的经验区间：用队列消耗分解标定得到 0.70~0.80
ALPHA_BAND = (0.70, 0.75, 0.80)


@dataclass
class BacktestConfig:
    """回测参数。

    Attributes:
        initial_lots: 日初持仓（手），做市需要底仓才能双边报价。
        hold_snapshots: 多层挂单的最长存活快照数，默认 20 拍。单层模式不按
            时间撤掉同价挂单，以保留队列优先级；目标价变化仍会立即触发撤单。
        reprice_ticks: 目标价变化至少多少个 tick 才撤单重报，默认 2。
        rho_scale: 折损率全局缩放，用于敏感性分析。
        taker_fee: 主动成交费率。
        maker_fee: 被动成交费率。
        queue_alpha: 排队插队系数，进 ``queue_rho``。实测 0.70~0.80，
            默认取中值 0.75；敏感性扫描见 ``ALPHA_BAND``。
        markout_horizons: markout 观察窗。
        t_plus_one: 是否 T+1。
        flat_at_close: 是否在尾盘清仓（不留隔夜仓），默认开启。隔夜跳空是
            ETF 回测里最大的单笔亏损来源（实测 24 天里 -1,542 元），不清仓
            等于每天白送一次方向敞口。
        flatten_minutes: 收盘前多少分钟开始清仓，默认 0——最后一个快照一次清完。
        flatten_passive: 清仓时挂在对手价等待成交（True），还是直接按对手价砸（False）。
            被动模式下只有本拍成交价打到卖一才成交，最后一个快照强制吃单。
            实测两个 ETF 都是"最后一刻"优于"提前 5 分钟"（159981 +1,772 vs
            +1,399、159980 +616 vs +301），因为提前清会放弃尾盘仍有价值的
            做市机会。设成正数则按当日快照间隔折算成拍数、分批平仓，用于
            尾盘流动性不足、一次清不完的场景。
        flatten_window: 直接指定清仓窗口的快照数，大于 0 时优先于
            ``flatten_minutes``（测试与特殊场景用）。
        seed: 随机种子，保证 ρ 抽样可复现。
        max_orders: 同时存活的挂单上限（双边各一）。
    """

    initial_lots: float = 0.0
    hold_snapshots: int = 20
    reprice_ticks: int = 2
    rho_scale: float = 1.0
    taker_fee: float = 0.0001
    maker_fee: float = 0.0001
    queue_alpha: float = 0.75
    markout_horizons: tuple[int, ...] = MARKOUT_HORIZONS
    t_plus_one: bool = False
    flat_at_close: bool = True
    flatten_minutes: float = 0.0
    flatten_window: int = 0
    flatten_passive: bool = False
    # 每边允许同时在场的最多挂单数。>1 时老单不再因价格变动被撤，只按时间过期，
    # 新单按 quote_interval 补挂，等价于"老单守队列 + 新单跟价"的阶梯挂单。
    max_open_per_side: int = 1
    quote_interval: int = 0
    seed: int = 13

    def window_snapshots(self, median_dt: float) -> int:
        """把"提前几分钟"折算成快照数。

        Args:
            median_dt: 当日快照间隔中位数（秒）。

        Returns:
            清仓窗口拍数；0 表示只在最后一拍清。

        Raises:
            ValueError: ``flatten_minutes`` 为负或 ``median_dt`` 非正。
        """
        if self.flatten_window > 0:
            return int(self.flatten_window)
        if self.flatten_minutes < 0:
            raise ValueError(f"flatten_minutes 不能为负，收到 {self.flatten_minutes}")
        if self.flatten_minutes == 0:
            return 0
        if median_dt <= 0:
            raise ValueError(f"快照间隔必须为正，收到 {median_dt}")
        return max(1, int(round(self.flatten_minutes * 60.0 / median_dt)))

@dataclass
class Fill:
    """一笔成交。

    Attributes:
        day: 交易日。
        index: 快照下标。
        side: ``"buy"`` 或 ``"sell"``。
        price: 成交价。
        lots: 成交量（手）。
        mid_fill: 成交时的中间价。
        mid_place: 挂单时的中间价。
        capture_ticks: 成交价相对**成交时**中价的优势（tick），即真正吃到的半价差。
        pre_fill_ticks: 挂单到成交之间中价的不利漂移（tick，按方向调整）。
        markout: ``{窗口: 中价变动（tick，按方向调整）}``。
        fee: 手续费（元）。
        tier: 报价档位，``improve`` / ``join`` / ``deep``。
        wait_snapshots: 从挂出到成交的快照数，用来验证"存活越久 markout 越差"。
    """

    day: str
    index: int
    side: str
    price: float
    lots: float
    mid_fill: float
    mid_place: float
    capture_ticks: float
    pre_fill_ticks: float
    markout: dict[int, float]
    fee: float
    tier: str
    wait_snapshots: int = 0


@dataclass
class BacktestResult:
    """单次回测的汇总。

    Attributes:
        symbol: 证券代码。
        label: 本次运行的标签（例如 ``rho=0.6``）。
        total_pnl: 总盈亏（元）。
        realized_pnl: 已实现盈亏（元）。
        unrealized_pnl: 期末持仓的浮动盈亏（元）。
        fills: 成交笔数。
        quotes: 报价次数（单边计）。
        fill_rate: 成交笔数 / 报价次数。
        capture_mean: 平均价差捕获（tick），按成交时中价计。
        pre_fill_mean: 挂单到成交的平均不利漂移（tick）。
        markout_mean: 各窗口平均 markout（tick）。
        edge_mean: capture 与 20 期 markout 之和（tick）。
        spread_income_per_hour: 每小时价差收入（tick·手/小时）。
        fee_total: 手续费合计（元）。
        pnl_gross: 未扣手续费的盈亏（元）。
        spread_income_yuan: 价差收入折成金额（元）。
        inventory_pnl: 库存市值变动（元），``total + fee − spread_income``。
        inventory_ticks_per_fill: 库存漂移摊到每手成交上的成本（tick），
            这是"吃到的价差"之外真正的隐性成本。
        overnight_pnl: 隔夜跳空的盈亏（元），是 inventory_pnl 的一部分。
        flatten_cost: 尾盘清仓付出的成本（元，含手续费），不含在价差收入里。
        placed_orders: 挂单次数（含重报）。
        cancelled_orders: 撤单次数（价格变动重报 + 超过存活期）。
        cancel_rate: 撤单率 = 撤单次数 / 挂单次数。
        markout_median: 各窗口中位数 markout（tick）。
        mean_abs_position: 平均绝对持仓（手）。
        max_abs_position: 最大绝对持仓（手）。
        half_life_seconds: 持仓回归半衰期（秒），无回归时为 inf。
        ir: 按日盈亏算的信息比率（年化）。
        per_day: 逐日明细。
        equity: 拼接后的权益曲线（元）。
        position: 拼接后的持仓曲线（手）。
        clipped_share: 半价差被市场价差截断的报价占比。
        trades: 成交明细。
    """

    symbol: str
    label: str
    total_pnl: float
    realized_pnl: float
    unrealized_pnl: float
    fills: int
    quotes: int
    fill_rate: float
    capture_mean: float
    pre_fill_mean: float
    markout_mean: dict[int, float]
    edge_mean: float
    spread_income_per_hour: float
    fee_total: float
    pnl_gross: float
    spread_income_yuan: float
    inventory_pnl: float
    inventory_ticks_per_fill: float
    overnight_pnl: float
    flatten_cost: float
    placed_orders: int
    cancelled_orders: int
    cancel_rate: float
    markout_median: dict[int, float]
    mean_abs_position: float
    max_abs_position: float
    half_life_seconds: float
    ir: float
    per_day: list[dict[str, float]] = field(default_factory=list)
    equity: np.ndarray = field(default_factory=lambda: np.zeros(0))
    position: np.ndarray = field(default_factory=lambda: np.zeros(0))
    clipped_share: float = 0.0
    trades: list[Fill] = field(default_factory=list)

    def summary(self) -> dict[str, float | str]:
        """压成一行，便于写 CSV。"""
        row: dict[str, float | str] = {
            "symbol": self.symbol,
            "label": self.label,
            "total_pnl": self.total_pnl,
            "realized_pnl": self.realized_pnl,
            "unrealized_pnl": self.unrealized_pnl,
            "fills": float(self.fills),
            "quotes": float(self.quotes),
            "fill_rate": self.fill_rate,
            "capture_ticks": self.capture_mean,
            "pre_fill_ticks": self.pre_fill_mean,
            "edge_ticks": self.edge_mean,
            "spread_income_per_hour": self.spread_income_per_hour,
            "fee_total": self.fee_total,
            "pnl_gross": self.pnl_gross,
            "spread_income_yuan": self.spread_income_yuan,
            "inventory_pnl": self.inventory_pnl,
            "inventory_ticks_per_fill": self.inventory_ticks_per_fill,
            "overnight_pnl": self.overnight_pnl,
            "flatten_cost": self.flatten_cost,
            "placed_orders": self.placed_orders,
            "cancelled_orders": self.cancelled_orders,
            "cancel_rate": self.cancel_rate,
            "mean_abs_position": self.mean_abs_position,
            "max_abs_position": self.max_abs_position,
            "half_life_seconds": self.half_life_seconds,
            "ir": self.ir,
            "clipped_share": self.clipped_share,
        }
        for horizon, value in self.markout_mean.items():
            row[f"markout_{horizon}"] = value
        return row


@dataclass
class _Order:
    """在场挂单。"""

    side: str
    price: float
    lots: float
    place_index: int
    tier: str
    mid_place: float


def _tier(side: str, price: float, best_bid: float, best_ask: float, tick: float) -> str:
    """按报价相对盘口的位置分档。"""
    if side == "buy":
        edge = round((best_bid - price) / tick)
    else:
        edge = round((price - best_ask) / tick)
    if edge >= 1:
        return "improve"
    if edge >= 0:
        return "join"
    return "deep"


def _hit(side: str, price: float, book: DayBook, index: int) -> bool:
    """触价判断：盘口穿价，或本区间有成交打在我的价上。"""
    traded = book.volume[index] > 0 and book.last[index] > 0
    if side == "buy":
        if book.ask[index] <= price + 1e-12:
            return True
        return bool(traded and book.last[index] <= price + 1e-12)
    if book.bid[index] >= price - 1e-12:
        return True
    return bool(traded and book.last[index] >= price - 1e-12)


class Backtester:
    """在快照序列上跑 AS 报价器。"""

    def __init__(
        self,
        quoter: ASQuoter,
        fill_model: FillModel,
        config: BacktestConfig | None = None,
        tick: float = 0.001,
        lot_size: int = 100,
    ) -> None:
        """初始化回测器。

        Args:
            quoter: AS 报价器。
            fill_model: 成交概率模型，用于深度档的 ρ。
            config: 回测参数。
            tick: 最小变动价位。
            lot_size: 一手对应的份数/张数。
        """
        self.quoter = quoter
        self.fill_model = fill_model
        self.config = config or BacktestConfig()
        self.tick = tick
        self.lot_size = lot_size

    def run(self, books: list[DayBook], label: str = "") -> BacktestResult:
        """跑完一段交易日。

        Args:
            books: 交易日列表。
            label: 结果标签。

        Returns:
            汇总结果。
        """
        config = self.config
        rng = np.random.default_rng(config.seed)
        position = config.initial_lots
        sellable = config.initial_lots
        cash = 0.0
        equity_curve: list[float] = []
        position_curve: list[float] = []
        trades: list[Fill] = []
        per_day: list[dict[str, float]] = []
        quotes = 0
        clipped = 0
        fee_total = 0.0
        initial_equity = 0.0
        first = True
        carry_mid: float | None = None
        overnight_pnl = 0.0
        flatten_cost = 0.0
        placed_orders = 0
        cancelled_orders = 0

        for book in books:
            n = book.n
            if n < 10:
                continue
            # 隔夜持仓按上一日收盘中价计价，隔夜跳空的盈亏算进当天，
            # 这样逐日盈亏之和才等于总盈亏。
            start_mid = float(book.mid[0]) if carry_mid is None else carry_mid
            if carry_mid is not None:
                overnight_pnl += position * (float(book.mid[0]) - carry_mid) * self.lot_size
            day_start_equity = cash + position * start_mid * self.lot_size
            day_start_position = position
            # 隔夜持仓在开盘后全部可卖（T+1 只限制"当日买入"的部分）
            sellable = max(position, 0.0)
            orders: list[_Order] = []
            day_trades: list[Fill] = []
            day_quotes = 0
            window = config.window_snapshots(float(np.median(book.dt)))
            flat = config.flat_at_close or window > 0
            flatten_start = max(0, n - window) if window > 0 else n - 1

            for index in range(n):
                mid = float(book.mid[index])
                best_bid = float(book.bid[index])
                best_ask = float(book.ask[index])

                # 1) 先结算已有挂单在本快照的触价
                survivors: list[_Order] = []
                for order in orders:
                    if index <= order.place_index:
                        survivors.append(order)
                        continue
                    if _hit(order.side, order.price, book, index):
                        # 盘口量单位已经是"手"，直接和我的报单量比（不要再除 lot_size）
                        front = float(
                            book.bid_vol[index] if order.side == "buy" else book.ask_vol[index]
                        )
                        # 改进价在队首，排队位置无关；排队价/深度价还受"我的量
                        # 占前面排队的比例"约束，取两者较小值。
                        tier_rho = (
                            self.fill_model.rho_improve
                            if order.tier == "improve"
                            else (
                                self.fill_model.rho_join
                                if order.tier == "join"
                                else self.fill_model.rho_deep
                            )
                        )
                        if order.tier == "improve":
                            base = tier_rho
                        else:
                            base = min(
                                tier_rho,
                                queue_rho(order.lots, front, config.queue_alpha),
                            )
                        rho = min(1.0, max(0.0, base * config.rho_scale))
                        if rng.random() < rho:
                            trade = self._make_fill(book, index, order)
                            cash += (
                                -trade.price * trade.lots * self.lot_size - trade.fee
                                if order.side == "buy"
                                else trade.price * trade.lots * self.lot_size - trade.fee
                            )
                            fee_total += trade.fee
                            if order.side == "buy":
                                position += order.lots
                                if not config.t_plus_one:
                                    sellable += order.lots
                            else:
                                position -= order.lots
                                sellable -= order.lots
                            trades.append(trade)
                            day_trades.append(trade)
                            continue
                    if (
                        config.max_open_per_side > 1
                        and index - order.place_index >= config.hold_snapshots
                    ):
                        cancelled_orders += 1
                        continue
                    survivors.append(order)
                orders = survivors

                # 2) 目标报价：进入清仓窗口后停止做市，只减不加
                in_flatten = flat and index >= flatten_start
                if in_flatten:
                    desired: dict[str, tuple[float | None, float]] = {}
                else:
                    quote = self.quoter.quote(
                        book, index, position, sellable_lots=max(sellable, 0.0)
                    )
                    quoted_sides = int(quote.bid_price is not None) + int(
                        quote.ask_price is not None
                    )
                    clipped += int(quote.clipped) * quoted_sides
                    day_quotes += quoted_sides
                    desired = {
                        "buy": (quote.bid_price, quote.bid_lots),
                        "sell": (quote.ask_price, quote.ask_lots),
                    }

                # 3) 对齐挂单
                # 单层模式（max_open_per_side=1）：价格不变保留队列位置，变了才撤单重报。
                # 阶梯模式（>1）：老单不因价格变动被撤，只按 hold_snapshots 过期，
                #   新单每 quote_interval 拍补挂，形成"老单守队列 + 新单跟价"的多层结构。
                layered = config.max_open_per_side > 1
                kept: list[_Order] = []
                for order in orders:
                    if order.side not in desired:
                        continue
                    price, lots = desired[order.side]
                    if price is None or lots <= 0:
                        continue
                    if layered:
                        kept.append(order)
                        continue
                    if abs(price - order.price) < self.tick / 2.0:
                        kept.append(order)
                    elif abs(price - order.price) >= config.reprice_ticks * self.tick:
                        cancelled_orders += 1
                        placed_orders += 1
                        kept.append(
                            _Order(
                                side=order.side,
                                price=price,
                                lots=lots,
                                place_index=index,
                                tier=_tier(order.side, price, best_bid, best_ask, self.tick),
                                mid_place=mid,
                            )
                        )
                    else:
                        kept.append(order)

                counts: dict[str, int] = {}
                for order in kept:
                    counts[order.side] = counts.get(order.side, 0) + 1
                can_add = (
                    not layered
                    or config.quote_interval <= 0
                    or index % config.quote_interval == 0
                )
                for side, (price, lots) in desired.items():
                    if not can_add:
                        break
                    if counts.get(side, 0) >= config.max_open_per_side:
                        continue
                    if price is None or lots <= 0 or index + 1 >= n:
                        continue
                    placed_orders += 1
                    kept.append(
                        _Order(
                            side=side,
                            price=price,
                            lots=lots,
                            place_index=index,
                            tier=_tier(side, price, best_bid, best_ask, self.tick),
                            mid_place=mid,
                        )
                    )
                    counts[side] = counts.get(side, 0) + 1
                orders = kept

                # 尾盘清仓：按对手价打掉，留下的是 taker 成本而不是隔夜跳空。
                # 进入窗口后按剩余快照数分摊，避免把全部仓位砸在最后一个快照上。
                if in_flatten and abs(position) > 1e-9:
                    side = "sell" if position > 0 else "buy"
                    qty = self._flatten_lots(
                        book, index, abs(position), side, max(sellable, 0.0)
                    )
                    if qty > 0:
                        last_snapshot = index >= n - 1
                        passive = self.config.flatten_passive and not last_snapshot
                        if passive:
                            # 挂在对手价等买盘打上来：本拍成交价没到这一档就不算成交，
                            # 下一拍重挂最新价。最后一个快照无论成交与否都强制吃单。
                            price = best_ask if side == "sell" else best_bid
                            last_px = float(book.last[index])
                            hit = book.volume[index] > 0 and (
                                (side == "sell" and last_px >= price - 1e-12)
                                or (side == "buy" and last_px <= price + 1e-12)
                            )
                            if not hit:
                                qty = 0.0
                        else:
                            price = best_bid if side == "sell" else best_ask
                    if qty > 0:
                        trade = self._make_flatten_fill(book, index, side, price, qty)
                        if side == "sell":
                            cash += price * qty * self.lot_size - trade.fee
                            position -= qty
                            sellable -= qty
                        else:
                            cash -= price * qty * self.lot_size + trade.fee
                            position += qty
                        if abs(position) < 1e-9:
                            position = 0.0
                        fee_total += trade.fee
                        flatten_cost += (
                            -trade.capture_ticks * qty * self.lot_size * self.tick
                            + trade.fee
                        )
                        trades.append(trade)
                        day_trades.append(trade)

                equity = cash + position * mid * self.lot_size
                if first:
                    initial_equity = equity
                    first = False
                equity_curve.append(equity)
                position_curve.append(position)

            day_end_equity = cash + position * book.mid[-1] * self.lot_size
            carry_mid = float(book.mid[-1])
            pnl = day_end_equity - day_start_equity
            per_day.append(
                {
                    "day": float(book.day.replace("-", "")),
                    "pnl": float(pnl),
                    "fills": float(len(day_trades)),
                    "quotes": float(day_quotes),
                    "end_position": float(position),
                    "start_position": float(day_start_position),
                    "turnover": float(sum(trade.lots for trade in day_trades)),
                }
            )
            quotes += day_quotes

        equity_array = np.array(equity_curve)
        position_array = np.array(position_curve)
        total_pnl = float(equity_array[-1] - initial_equity) if len(equity_array) else 0.0
        # 已实现 = 总盈亏 − 期末持仓市值；不能直接用 cash，它含底仓买入的现金流
        unrealized = float(
            position * (books[-1].mid[-1] if books else 0.0) * self.lot_size
        )
        realized = float(total_pnl - unrealized)
        # 清仓单是 taker，成本和方向都与做市单不同，单独统计，不混进价差均值
        market_trades = [trade for trade in trades if trade.tier != "flatten"]
        capture = [trade.capture_ticks for trade in market_trades]
        pre_fill = [trade.pre_fill_ticks for trade in market_trades]
        markout_mean: dict[int, float] = {}
        for horizon in self.config.markout_horizons:
            values = [trade.markout.get(horizon, 0.0) for trade in market_trades]
            markout_mean[horizon] = float(np.mean(values)) if values else 0.0
        markout_median: dict[int, float] = {}
        for horizon in self.config.markout_horizons:
            values = [trade.markout.get(horizon, 0.0) for trade in market_trades]
            markout_median[horizon] = float(np.median(values)) if values else 0.0
        edge = (
            float(np.mean([trade.capture_ticks for trade in market_trades]))
            if market_trades
            else 0.0
        )
        edge += markout_mean.get(20, 0.0)
        hours = sum(book.hours for book in books)
        spread_income_yuan = float(
            np.sum([trade.capture_ticks * trade.lots for trade in market_trades])
            * self.lot_size
            * self.tick
        )
        pnl_values = np.array([row["pnl"] for row in per_day]) if per_day else np.zeros(1)
        ir = (
            float(pnl_values.mean() / pnl_values.std() * math.sqrt(252))
            if len(pnl_values) > 1 and pnl_values.std() > 0
            else 0.0
        )
        return BacktestResult(
            symbol=books[0].symbol if books else "",
            label=label,
            total_pnl=total_pnl,
            realized_pnl=realized,
            unrealized_pnl=unrealized,
            fills=len(market_trades),
            quotes=quotes,
            fill_rate=len(trades) / quotes if quotes else 0.0,
            capture_mean=float(np.mean(capture)) if capture else 0.0,
            pre_fill_mean=float(np.mean(pre_fill)) if pre_fill else 0.0,
            markout_mean=markout_mean,
            edge_mean=edge,
            spread_income_per_hour=float(
                np.sum([trade.capture_ticks * trade.lots for trade in market_trades])
                / max(hours, 1e-9)
            ),
            fee_total=fee_total,
            pnl_gross=total_pnl + fee_total,
            spread_income_yuan=spread_income_yuan,
            inventory_pnl=total_pnl + fee_total - spread_income_yuan,
            overnight_pnl=overnight_pnl,
            inventory_ticks_per_fill=float(
                (total_pnl + fee_total - spread_income_yuan)
                / max(sum(trade.lots for trade in market_trades) * self.lot_size * self.tick, 1e-9)
            ),
            flatten_cost=flatten_cost,
            placed_orders=placed_orders,
            cancelled_orders=cancelled_orders,
            cancel_rate=cancelled_orders / placed_orders if placed_orders else 0.0,
            markout_median=markout_median,
            mean_abs_position=float(np.mean(np.abs(position_array)))
            if len(position_array)
            else 0.0,
            max_abs_position=float(np.max(np.abs(position_array))) if len(position_array) else 0.0,
            half_life_seconds=_half_life(position_array, books),
            ir=ir,
            per_day=per_day,
            equity=equity_array,
            position=position_array,
            clipped_share=clipped / quotes if quotes else 0.0,
            trades=trades,
        )

    def _flatten_lots(
        self, book: DayBook, index: int, remaining: float, side: str, sellable_lots: float
    ) -> float:
        """窗口内每个快照应该平掉多少手。

        按剩余仓位除剩余快照数分摊；单笔不超过对手档可见量的一半，清不完
        留给下一个快照。最后一个快照兜底清完，保证不留隔夜仓。

        Args:
            book: 当日快照。
            index: 当前快照下标。
            remaining: 待平仓量（手，取绝对值）。
            side: ``"sell"`` 表示平多头，``"buy"`` 表示平空头。
            sellable_lots: 当前可卖量（手），T+1 下会约束平多头。

        Returns:
            本快照应平掉的手数，0 表示这一拍不动。
        """
        last = index >= book.n - 1
        qty = remaining if last else remaining / max(book.n - index, 1)
        if not last:
            visible = float(
                book.bid_vol[index] if side == "sell" else book.ask_vol[index]
            )
            qty = min(qty, max(visible / self.lot_size * 0.5, 0.0))
        if side == "sell":
            qty = min(qty, max(sellable_lots, 0.0))
        qty = min(qty, remaining)
        if qty < 1.0:
            qty = remaining if last else 0.0
        return float(max(qty, 0.0))

    def _make_flatten_fill(
        self, book: DayBook, index: int, side: str, price: float, lots: float
    ) -> Fill:
        """构造一笔清仓成交（taker），markout 记为 0，不参与做市统计。"""
        mid = float(book.mid[index])
        sign = 1.0 if side == "buy" else -1.0
        return Fill(
            day=book.day,
            index=index,
            side=side,
            price=price,
            lots=lots,
            mid_fill=mid,
            mid_place=mid,
            capture_ticks=float(sign * (mid - price) / self.tick),
            pre_fill_ticks=0.0,
            markout={horizon: 0.0 for horizon in self.config.markout_horizons},
            fee=float(price * lots * self.lot_size * self.config.taker_fee),
            tier="flatten",
            wait_snapshots=0,
        )

    def _make_fill(self, book: DayBook, index: int, order: _Order) -> Fill:
        """构造成交记录，并算好 capture 与 markout。

        capture 用**挂单时**的中价：报价挂出时就锁定了这点价差，用成交时的
        中价会把"价格已经走过来的距离"错算成价差收入。markout 也从挂单时
        的中价起算，于是 ``capture + markout`` 正好等于"若在观察窗末按中价
        平仓"的单笔净收益。
        """
        mid_place = order.mid_place
        mid_fill = float(book.mid[index])
        sign = 1.0 if order.side == "buy" else -1.0
        capture = sign * (mid_fill - order.price) / self.tick
        pre_fill = sign * (mid_fill - mid_place) / self.tick
        markout: dict[int, float] = {}
        for horizon in self.config.markout_horizons:
            target = min(index + horizon, book.n - 1)
            markout[horizon] = sign * (float(book.mid[target]) - mid_fill) / self.tick
        fee = order.price * order.lots * self.lot_size * self.config.maker_fee
        return Fill(
            day=book.day,
            index=index,
            side=order.side,
            price=order.price,
            lots=order.lots,
            mid_fill=mid_fill,
            mid_place=mid_place,
            capture_ticks=float(capture),
            pre_fill_ticks=float(pre_fill),
            markout=markout,
            fee=float(fee),
            tier=order.tier,
            wait_snapshots=int(index - order.place_index),
        )


def _half_life(position: np.ndarray, books: list[DayBook]) -> float:
    """用 AR(1) 系数估计持仓回归半衰期，单位秒。"""
    if len(position) < 10:
        return math.inf
    x = position[:-1]
    y = position[1:]
    if np.std(x) < 1e-9:
        return math.inf
    slope = float(np.cov(x, y, bias=True)[0, 1] / np.var(x))
    if not (0.0 < slope < 1.0):
        return math.inf
    dt = float(np.median(np.concatenate([book.dt for book in books]))) if books else 3.0
    return float(-math.log(2.0) / math.log(slope) * dt)


def sweep_rho(
    books: list[DayBook],
    quoter: ASQuoter,
    fill_model: FillModel,
    base: BacktestConfig,
    scales: tuple[float, ...] = RHO_SCALES,
    tick: float = 0.001,
    lot_size: int = 100,
) -> list[BacktestResult]:
    """扫描 ρ 缩放，输出“盈亏 vs ρ”曲线。

    Args:
        books: 交易日列表。
        quoter: 报价器。
        fill_model: 成交模型。
        base: 基础回测参数。
        scales: ρ 缩放网格。
        tick: 最小变动价位。
        lot_size: 每手份数。

    Returns:
        每个缩放系数一个结果。
    """
    results: list[BacktestResult] = []
    for scale in scales:
        config = dataclasses.replace(base, rho_scale=scale)
        backtester = Backtester(quoter, fill_model, config, tick=tick, lot_size=lot_size)
        results.append(backtester.run(books, label=f"rho_scale={scale:.1f}"))
    return results


def write_trades(trades: list[Fill], path: str) -> None:
    """把成交明细写成 CSV。"""
    import csv
    from pathlib import Path

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    horizons = sorted(trades[0].markout) if trades else []
    header = [
        "day",
        "index",
        "side",
        "price",
        "lots",
        "mid_fill",
        "mid_place",
        "capture_ticks",
        "pre_fill_ticks",
        *(f"markout_{h}" for h in horizons),
        "fee",
        "tier",
        "wait_snapshots",
    ]
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for trade in trades:
            writer.writerow(
                [
                    trade.day,
                    trade.index,
                    trade.side,
                    f"{trade.price:.4f}",
                    f"{trade.lots:.0f}",
                    f"{trade.mid_fill:.4f}",
                    f"{trade.mid_place:.4f}",
                    f"{trade.capture_ticks:.2f}",
                    f"{trade.pre_fill_ticks:.2f}",
                    *(f"{trade.markout.get(h, 0.0):.2f}" for h in horizons),
                    f"{trade.fee:.4f}",
                    trade.tier,
                    str(trade.wait_snapshots),
                ]
            )
