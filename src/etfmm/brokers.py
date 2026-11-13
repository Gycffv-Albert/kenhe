"""模拟账户与 QMT 交易接口适配器。"""

from __future__ import annotations

import contextlib
import itertools
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from pathlib import Path
from typing import Any, override

import numpy as np
import pandas as pd
from xtquant import xtconstant, xttrader, xttype

from .models import (
    JQOrder,
    LimitOrderStyle,
    Position,
    RuntimeLogger,
    SubPortfolio,
    SubPortfolioConfig,
    TickSnapshot,
)
from .settings import BrokerSettings
from .symbols import is_futures_code, jq_to_qmt, product_of, qmt_to_jq


class BrokerBusy(RuntimeError):
    """在途券商调用已达上限，本次调用未发出。

    与超时不同，结果确定（未提交），调用方可以安全跳过本轮。
    """

    def __init__(self, label: str, inflight: int) -> None:
        """记录被拒绝的调用与当前在途数量。

        Args:
            label: 券商调用名称。
            inflight: 当前在途调用数量。
        """
        super().__init__(f"{label} 在途调用已达上限 {inflight}，本次未发出")
        self.label = label
        self.inflight = inflight


class BrokerTimeout(RuntimeError):
    """券商接口在限定时间内未返回。

    xtquant 的同步封装内部无限等待回调，超时只代表“结果未知”，
    既不能当作失败重发，也不能当作成功继续。
    """

    def __init__(self, label: str, timeout: float) -> None:
        """记录超时的调用名与等待上限。

        Args:
            label: 券商调用名称。
            timeout: 等待上限秒数。
        """
        super().__init__(f"{label} 超过 {timeout:.1f}s 未返回，结果未知")
        self.label = label
        self.timeout = timeout


class BrokerBase:
    """交易适配器公共接口。"""

    starting_cash: float
    total_value: float
    available_cash: float
    subportfolios: list[SubPortfolio]
    orders: dict[int, JQOrder]
    fills: list[dict[str, Any]]
    order_events: list[dict[str, Any]]

    def set_subportfolios(self, configs: list[SubPortfolioConfig]) -> None:
        """设置运行时子账户。"""
        raise NotImplementedError

    def order(
        self,
        security: str,
        amount: int,
        style: LimitOrderStyle,
        pindex: int = 0,
    ) -> JQOrder | None:
        """按运行时语义提交订单。"""
        raise NotImplementedError

    def order_target(
        self,
        security: str,
        target: int,
        style: LimitOrderStyle,
        side: str = "long",
        pindex: int = 1,
    ) -> JQOrder | None:
        """将持仓调整到目标数量。"""
        raise NotImplementedError

    def cancel_order(self, order: JQOrder) -> None:
        """撤销指定订单。"""
        raise NotImplementedError

    def get_open_orders(self) -> list[JQOrder]:
        """返回未完成订单。"""
        raise NotImplementedError

    def get_orders(self) -> dict[int, JQOrder]:
        """返回全部已知订单。"""
        return {}

    def get_trades(self) -> list[dict[str, Any]]:
        """返回成交记录。"""
        return []

    def on_tick(self, tick: TickSnapshot) -> None:
        """处理最新 Tick 行情。"""
        return

    def refresh(self, now: pd.Timestamp | None = None) -> None:
        """刷新账户与订单状态。"""
        return

    def close(self) -> None:
        """释放交易适配器资源。"""
        return


class PaperBroker(BrokerBase):
    """使用保守 L1 排队模型的内部模拟账户。"""

    def __init__(
        self,
        *,
        starting_cash: float,
        execution_mode: str = "queue",
        logger: RuntimeLogger | None = None,
        settings: BrokerSettings | None = None,
    ):
        """初始化模拟交易账户。

        Args:
            starting_cash: 初始资金。
            execution_mode: 模拟成交模式。
            logger: 共享日志记录器。
            settings: 手续费、手数和撮合配置。
        """
        if execution_mode not in ("touch", "immediate", "queue"):
            raise ValueError(f"不支持的模拟成交模式：{execution_mode}")
        self.settings = settings or BrokerSettings()
        self.starting_cash = float(starting_cash)
        self.execution_mode = execution_mode
        self.logger = logger or RuntimeLogger()
        self.fee_rate = self.settings.fee_rate
        self.margin_rate = self.settings.margin_rate
        self.subportfolios: list[SubPortfolio] = []
        self.orders: dict[int, JQOrder] = {}
        self.fills: list[dict[str, Any]] = []
        self.order_events: list[dict[str, Any]] = []
        self.records: list[dict[str, Any]] = []
        self.latest: dict[str, TickSnapshot] = {}
        self.current_volume: dict[str, float] = {}
        self.now = pd.Timestamp.now()
        self._ids = itertools.count(1)
        self.total_value = self.starting_cash
        self.available_cash = self.starting_cash

    @override
    def set_subportfolios(self, configs: list[SubPortfolioConfig]) -> None:
        """按策略配置重建模拟子账户。"""
        self.subportfolios = [
            SubPortfolio(config.cash, config.type) for config in configs
        ]
        self.refresh(self.now)

    def _mark(self, code: str, fallback: float = 0.0) -> float:
        tick = self.latest.get(code)
        if tick is None or tick.b1_p <= 0 or tick.a1_p <= 0:
            return float(fallback)
        return float((tick.b1_p + tick.a1_p) / 2.0)

    def _reserved_buy_cash(self) -> float:
        total = 0.0
        for order in self.orders.values():
            if (
                order.status == "open"
                and order.account_kind == "stock"
                and order.is_buy
            ):
                total += order.remaining * order.limit_price * (1.0 + self.fee_rate)
        return total

    @override
    def refresh(self, now: pd.Timestamp | None = None) -> None:
        """按最新价格重估账户净值和可用资金。"""
        if now is not None:
            self.now = pd.Timestamp(now)
        if not self.subportfolios:
            self.total_value = self.starting_cash
            self.available_cash = self.starting_cash
            return
        if len(self.subportfolios) == 1:
            stock = self.subportfolios[0]
            stock_value = stock.cash
            for code, pos in stock.long_positions.items():
                stock_value += pos.total_amount * self._mark(code, pos.avg_cost)
            stock.total_value = stock_value
            stock.available_cash = max(0.0, stock.cash - self._reserved_buy_cash())
            self.total_value = stock.total_value
            self.available_cash = stock.available_cash
            return
        stock, futures = self.subportfolios[:2]
        stock_value = stock.cash
        for code, pos in stock.long_positions.items():
            stock_value += pos.total_amount * self._mark(code, pos.avg_cost)
        stock.total_value = stock_value
        stock.available_cash = max(0.0, stock.cash - self._reserved_buy_cash())

        unrealized = 0.0
        margin = 0.0
        for code, pos in futures.short_positions.items():
            mark = self._mark(code, pos.avg_cost)
            mult = self.settings.futures_multiplier.get(product_of(code), 1.0)
            unrealized += (pos.avg_cost - mark) * pos.total_amount * mult
            margin += mark * pos.total_amount * mult * self.margin_rate
        for code, pos in futures.long_positions.items():
            mark = self._mark(code, pos.avg_cost)
            mult = self.settings.futures_multiplier.get(product_of(code), 1.0)
            unrealized += (mark - pos.avg_cost) * pos.total_amount * mult
            margin += mark * pos.total_amount * mult * self.margin_rate
        futures.margin = margin
        futures.total_value = futures.cash + unrealized
        futures.available_cash = max(0.0, futures.cash - margin)
        self.total_value = stock.total_value + futures.total_value
        self.available_cash = stock.available_cash + futures.available_cash

    def _volume_delta_for(self, tick: TickSnapshot) -> float:
        value = tick.source_pvolume
        if tick.code.endswith((".XSHE", ".XSHG")):
            # QMT 导出的 ETF 累计成交量通常以手为单位。
            if value <= 0:
                value = tick.source_volume * self.settings.etf_lot
        elif value <= 0:
            value = tick.source_volume
        previous = self.current_volume.get(tick.code, value)
        self.current_volume[tick.code] = value
        if not np.isfinite(value) or value < previous:
            return 0.0
        return float(value - previous)

    def _fill_capacity(self, order: JQOrder, delta: float) -> float:
        if delta <= 0:
            return 0.0
        ratio = self.settings.fill_ratio
        lot = self.settings.etf_lot
        if order.account_kind == "stock":
            capacity = int(delta * ratio / lot) * lot
            return float(capacity) if delta >= lot else 0.0
        return float(max(1, int(delta * ratio)))

    def _tick_size(self, order: JQOrder) -> float:
        if order.account_kind == "stock":
            return self.settings.etf_tick
        return self.settings.futures_tick.get(product_of(order.security), 1.0)

    def _slippage(self, order: JQOrder) -> float:
        return self.settings.slippage_ticks * self._tick_size(order)

    def _fill_price(self, order: JQOrder, tick: TickSnapshot) -> float | None:
        limit = order.limit_price
        if order.is_buy:
            if tick.a1_p <= 0:
                # 缺卖盘（涨停/停牌）：无有效对手价，按不可成交处理，
                # 避免用滑点价造出接近 0 的垃圾成交价。
                return None
            if tick.current > limit and tick.a1_p > limit:
                return None
            if limit > tick.a1_p:
                return min(limit, tick.a1_p + self._slippage(order))
            return min(limit, tick.a1_p) if tick.a1_p <= limit else limit
        if tick.b1_p <= 0:
            # 缺买盘（跌停/停牌）：同理不可成交。
            return None
        if tick.current < limit and tick.b1_p < limit:
            return None
        if limit < tick.b1_p:
            return max(limit, tick.b1_p - self._slippage(order))
        return max(limit, tick.b1_p) if tick.b1_p >= limit else limit

    def _queue_quantity(
        self, order: JQOrder, tick: TickSnapshot, delta: float
    ) -> float:
        if delta <= 0:
            return 0.0
        traded = (
            tick.current <= order.limit_price
            if order.is_buy
            else tick.current >= order.limit_price
        )
        if not traded:
            return 0.0
        consumed = min(order.queue_ahead, delta)
        order.queue_ahead = max(0.0, order.queue_ahead - consumed)
        available = max(0.0, delta - consumed)
        return min(float(order.remaining), self._fill_capacity(order, available))

    def _apply_fill(self, order: JQOrder, quantity: float, price: float) -> None:
        quantity = int(quantity)
        if quantity <= 0:
            return
        if not self.subportfolios:
            self.logger.error(
                "PAPER_FILL_DROPPED 模拟成交被丢弃 security=%s amount=%d；"
                "子账户尚未初始化。",
                order.security,
                quantity,
            )
            return
        stock = self.subportfolios[0]
        if order.account_kind == "stock":
            pos = stock.long_positions.setdefault(order.security, Position())
            if order.is_buy:
                fee = quantity * price * self.fee_rate
                stock.cash -= quantity * price + fee
                old = pos.total_amount
                new = old + quantity
                pos.avg_cost = (pos.avg_cost * old + price * quantity) / new
                pos.total_amount = new
                pos.closeable_amount = new
                side = "BID"
            else:
                quantity = min(quantity, pos.total_amount)
                if quantity <= 0:
                    return
                # 手续费按截断后的实际成交数量计提。
                fee = quantity * price * self.fee_rate
                stock.cash += quantity * price - fee
                pos.total_amount -= quantity
                pos.closeable_amount = pos.total_amount
                if pos.total_amount <= 0:
                    stock.long_positions.pop(order.security, None)
                side = "ASK"
        else:
            if len(self.subportfolios) < 2:
                return
            futures = self.subportfolios[1]
            mult = self.settings.futures_multiplier.get(product_of(order.security), 1.0)
            fee = quantity * price * mult * self.fee_rate
            futures.cash -= fee
            if order.side == "short":
                pos = futures.short_positions.setdefault(order.security, Position())
                if order.is_buy:
                    quantity = min(quantity, pos.total_amount)
                    if quantity <= 0:
                        return
                    realized = (pos.avg_cost - price) * quantity * mult
                    futures.cash += realized
                    pos.total_amount -= quantity
                    if pos.total_amount <= 0:
                        futures.short_positions.pop(order.security, None)
                    side = "HEDGE_BUY"
                else:
                    old = pos.total_amount
                    new = old + quantity
                    pos.avg_cost = (pos.avg_cost * old + price * quantity) / new
                    pos.total_amount = new
                    side = "HEDGE_SELL"
            else:
                pos = futures.long_positions.setdefault(order.security, Position())
                if order.is_buy:
                    old = pos.total_amount
                    new = old + quantity
                    pos.avg_cost = (pos.avg_cost * old + price * quantity) / new
                    pos.total_amount = new
                    side = "FUTURE_BUY"
                else:
                    quantity = min(quantity, pos.total_amount)
                    if quantity <= 0:
                        return
                    realized = (price - pos.avg_cost) * quantity * mult
                    futures.cash += realized
                    pos.total_amount -= quantity
                    if pos.total_amount <= 0:
                        futures.long_positions.pop(order.security, None)
                    side = "FUTURE_SELL"
        order.filled += quantity
        order.price = (
            order.price * (order.filled - quantity) + price * quantity
        ) / order.filled
        if order.remaining <= 0:
            order.status = "filled"
            order.finish_time = self.now
        self.fills.append(
            {
                "trade_id": len(self.fills) + 1,
                "time": str(self.now),
                "security": order.security,
                "side": side,
                "amount": quantity,
                "price": price,
                "fee": fee,
                "order_id": order.order_id,
            }
        )
        self.order_events.append(
            {
                "time": str(self.now),
                "event": "FILL",
                "order_id": order.order_id,
                "security": order.security,
                "amount": quantity,
                "price": price,
                "status": order.status,
            }
        )
        self.logger.info(
            "PAPER_FILL 模拟成交 side=%s security=%s amount=%d price=%.6f "
            "fee=%.2f order_id=%s filled=%d/%d status=%s",
            side,
            order.security,
            quantity,
            price,
            fee,
            order.order_id,
            order.filled,
            order.amount,
            order.status,
        )

    @override
    def get_trades(self) -> list[dict[str, Any]]:
        """返回全部模拟成交。"""
        return list(self.fills)

    @override
    def get_orders(self) -> dict[int, JQOrder]:
        """返回模拟订单映射。"""
        return dict(self.orders)

    @override
    def on_tick(self, tick: TickSnapshot) -> None:
        """将 Tick 应用于模拟撮合和账户重估。"""
        self.latest[tick.code] = tick
        self.now = tick.dt
        self.refresh(tick.dt)
        if self.execution_mode == "immediate":
            return
        delta = self._volume_delta_for(tick)
        if delta <= 0:
            return
        remaining = delta
        for order in list(self.orders.values()):
            if order.status != "open" or order.security != tick.code:
                continue
            if order.entrust_time >= tick.dt:
                continue
            price = self._fill_price(order, tick)
            if price is None:
                continue
            quantity = (
                self._queue_quantity(order, tick, remaining)
                if self.execution_mode == "queue"
                else min(float(order.remaining), self._fill_capacity(order, remaining))
            )
            if order.account_kind == "stock":
                lot = self.settings.etf_lot
                quantity = int(quantity / lot) * lot
            if quantity <= 0:
                continue
            self._apply_fill(order, quantity, price)
            remaining = max(0.0, remaining - quantity)
            if remaining <= 0:
                break

    def _make_order(
        self,
        security: str,
        amount: int,
        *,
        is_buy: bool,
        limit: float,
        pindex: int,
        side: str,
    ) -> JQOrder | None:
        amount = int(abs(amount))
        if amount <= 0 or not np.isfinite(limit) or limit <= 0:
            return None
        account_kind = "stock" if pindex == 0 else "futures"
        order = JQOrder(
            order_id=next(self._ids),
            security=security,
            amount=amount,
            is_buy=bool(is_buy),
            limit_price=float(limit),
            style=LimitOrderStyle(limit),
            pindex=pindex,
            side=side,
            entrust_time=self.now,
            account_kind=account_kind,
        )
        tick = self.latest.get(security)
        if self.execution_mode == "queue" and tick is not None:
            if is_buy and limit < tick.a1_p:
                order.queue_ahead = max(0.0, tick.b1_v)
            elif not is_buy and limit > tick.b1_p:
                order.queue_ahead = max(0.0, tick.a1_v)
        self.orders[order.order_id] = order
        self.order_events.append(
            {
                "time": str(self.now),
                "event": "SUBMIT",
                "order_id": order.order_id,
                "security": security,
                "amount": amount,
                "is_buy": bool(is_buy),
                "limit": float(limit),
                "queue_ahead": order.queue_ahead,
            }
        )
        if self.execution_mode == "immediate" and tick is not None:
            if is_buy:
                price = tick.a1_p if limit >= tick.a1_p else None
            else:
                price = tick.b1_p if limit <= tick.b1_p else None
            if price is not None and np.isfinite(price) and price > 0:
                self._apply_fill(order, amount, float(price))
        return order

    @override
    def order(
        self,
        security: str,
        amount: int,
        style: LimitOrderStyle,
        pindex: int = 0,
    ) -> JQOrder | None:
        """按带方向的数量提交模拟订单。

        Args:
            security: 证券代码。
            amount: 正数表示买入，负数表示卖出。
            style: 委托价格参数。
            pindex: 子账户索引。

        Returns:
            已创建订单；参数无效时返回 ``None``。
        """
        return self._make_order(
            security,
            amount,
            is_buy=amount > 0,
            limit=style.limit_price,
            pindex=pindex,
            side="long",
        )

    @override
    def order_target(
        self,
        security: str,
        target: int,
        style: LimitOrderStyle,
        side: str = "long",
        pindex: int = 1,
    ) -> JQOrder | None:
        """将模拟持仓调整到目标数量。

        Args:
            security: 证券代码。
            target: 目标持仓数量。
            style: 委托价格参数。
            side: 持仓方向。
            pindex: 子账户索引。

        Returns:
            已创建订单；无需交易时返回 ``None``。
        """
        positions = (
            self.subportfolios[pindex].short_positions
            if side == "short"
            else self.subportfolios[pindex].long_positions
        )
        current = int(positions.get(security, Position()).total_amount)
        delta = int(target) - current
        if delta == 0:
            return None
        is_buy = delta < 0 if side == "short" else delta > 0
        return self._make_order(
            security,
            abs(delta),
            is_buy=is_buy,
            limit=style.limit_price,
            pindex=pindex,
            side=side,
        )

    @override
    def cancel_order(self, order: JQOrder) -> None:
        """撤销模拟订单。"""
        current = self.orders.get(order.order_id)
        if current is None or current.status != "open":
            return
        current.status = "canceled"
        current.cancel_time = self.now
        self.order_events.append(
            {
                "time": str(self.now),
                "event": "CANCEL",
                "order_id": current.order_id,
                "security": current.security,
                "remaining": current.remaining,
            }
        )

    @override
    def get_open_orders(self) -> list[JQOrder]:
        """返回全部未完成模拟订单。"""
        return [order for order in self.orders.values() if order.status == "open"]

    def record(self, now: pd.Timestamp, **kwargs: Any) -> None:
        """记录一行模拟账户时序数据。"""
        row: dict[str, Any] = {"time": str(now)}
        for key, value in kwargs.items():
            if isinstance(value, (str, int, float, bool, np.integer, np.floating)):
                row[key] = value
        self.records.append(row)


class _TraderCallback:
    """将 QMT 交易回调错误写入运行时日志。"""

    def __init__(self, logger: RuntimeLogger):
        self.logger = logger

    def on_disconnected(self) -> None:
        self.logger.error("QMT_TRADER_DISCONNECTED QMT 交易连接已断开")

    def on_order_error(self, error: Any) -> None:
        self.logger.error(
            "QMT_ORDER_ERROR 券商委托错误回报 | 委托编号=%s | 错误码=%s | 原因=%s",
            getattr(error, "order_id", "-") or "-",
            getattr(error, "error_id", "-"),
            getattr(error, "error_msg", "") or "券商未提供原因",
        )

    def on_cancel_error(self, error: Any) -> None:
        self.logger.error(
            "QMT_CANCEL_ERROR 券商撤单错误回报 | 委托编号=%s | 错误码=%s | "
            "原因=%s | 处理=以委托查询确认原单状态",
            getattr(error, "order_id", "-") or "-",
            getattr(error, "error_id", "-"),
            getattr(error, "error_msg", "") or "券商未提供原因",
        )


class XtQuantBroker(BrokerBase):
    """股票账户及可选期货账户的 QMT xttrader 适配器。"""

    def __init__(
        self,
        *,
        qmt_path: str,
        stock_account_id: str,
        futures_account_id: str = "",
        starting_cash: float,
        logger: RuntimeLogger | None = None,
        settings: BrokerSettings | None = None,
    ):
        """连接 QMT 交易服务并订阅账户。

        Args:
            qmt_path: MiniQMT 的 userdata_mini 目录。
            stock_account_id: 股票账户号。
            futures_account_id: 可选的期货账户号。
            starting_cash: 账户报告权益。
            logger: 共享日志记录器。
            settings: 查询和订单保护配置。

        Raises:
            ValueError: 缺少 QMT 路径或股票账户号时抛出。
            RuntimeError: QMT 连接或账户订阅失败时抛出。
        """
        self.settings = settings or BrokerSettings()
        self.xtconstant = xtconstant
        self.xttype = xttype
        self.logger = logger or RuntimeLogger()
        if not qmt_path:
            raise ValueError("启用实盘交易时必须配置 QMT 路径")
        if not stock_account_id:
            raise ValueError("启用实盘交易时必须配置股票账户号")
        has_futures = bool(str(futures_account_id or "").strip())
        session = int(time.time() * 1000)
        self.logger.info(
            "QMT_TRADER_CONNECT 连接交易服务 qmt_path=%s session=%s "
            "stock_account=%s futures_account=%s",
            qmt_path,
            session,
            stock_account_id,
            futures_account_id or "-",
        )
        self.trader = xttrader.XtQuantTrader(
            str(Path(qmt_path)),
            session,
            _TraderCallback(self.logger),
        )
        self.trader.start()
        connected = self.trader.connect()
        if connected != 0:
            self.logger.error(
                "QMT_TRADER_CONNECT_FAILED QMT 交易连接失败 code=%s",
                connected,
            )
            raise RuntimeError(f"QMT 交易连接失败：{connected}")
        self.logger.info("QMT_TRADER_CONNECTED QMT 交易连接成功 code=%s", connected)
        self.stock_account = xttype.StockAccount(stock_account_id, "STOCK")
        if self.trader.subscribe(self.stock_account) != 0:
            self.logger.error(
                "QMT_ACCOUNT_SUBSCRIBE_FAILED 股票账户订阅失败 account=%s type=STOCK",
                stock_account_id,
            )
            raise RuntimeError("QMT 股票账户订阅失败")
        self.logger.info(
            "QMT_ACCOUNT_SUBSCRIBED 股票账户订阅成功 account=%s type=STOCK",
            stock_account_id,
        )
        self.futures_account: Any | None = None
        if has_futures:
            self.futures_account = xttype.StockAccount(
                futures_account_id,
                "FUTURE",
            )
            if self.trader.subscribe(self.futures_account) != 0:
                self.logger.error(
                    "QMT_ACCOUNT_SUBSCRIBE_FAILED 期货账户订阅失败 "
                    "account=%s type=FUTURE",
                    futures_account_id,
                )
                raise RuntimeError("QMT 期货账户订阅失败")
            self.logger.info(
                "QMT_ACCOUNT_SUBSCRIBED 期货账户订阅成功 account=%s type=FUTURE",
                futures_account_id,
            )
        self.starting_cash = float(starting_cash)
        self.fee_rate = self.settings.fee_rate
        self.orders: dict[int, JQOrder] = {}
        self.fills: list[dict[str, Any]] = []
        self.order_events: list[dict[str, Any]] = []
        self.records: list[dict[str, Any]] = []
        self.subportfolios = [
            SubPortfolio(0.0, "stock"),
            SubPortfolio(0.0, "futures"),
        ]
        self.total_value = 0.0
        self.available_cash = 0.0
        self.latest: dict[str, TickSnapshot] = {}
        self._last_refresh = 0.0
        self._query_ttl_seconds = 0.20
        self._last_positions_success = 0.0
        self._last_position_error_at = 0.0
        self._last_order_error_at = 0.0
        self._last_trade_error_at = 0.0
        self._active_order_ids: set[int] = set()
        self._local_open_since: dict[int, float] = {}
        self._close_failures: dict[tuple[str, str], int] = {}
        self._fee_by_code: dict[str, float] = {}
        self._fallback_trade_fills: list[dict[str, Any]] = []
        self._positions_logged = False
        self._io_pool = ThreadPoolExecutor(
            max_workers=4,
            thread_name_prefix="xt-broker",
        )
        self._call_timeout = self.settings.call_timeout_seconds
        # 超时后置位：委托状态未知，必须靠完整查询 + 无未决提交才能恢复信任。
        self._order_state_unknown = False
        self._io_lock = threading.Lock()
        self._inflight: set[Future[Any]] = set()
        self._pending_submits: set[Future[Any]] = set()
        self._last_submit_done_at = 0.0
        self._max_inflight = 8

    def _bounded(
        self,
        label: str,
        call: Callable[..., Any],
        *args: Any,
        timeout: float | None = None,
        submit: bool = False,
    ) -> Any:
        """在限定时间内等待券商同步接口返回。

        Args:
            label: 调用名，用于日志定位。
            call: 同步接口。
            *args: 传给接口的位置参数。
            timeout: 覆盖默认等待上限的秒数。
            submit: 是否为会改变账户状态的委托类调用。

        Returns:
            接口返回值。

        Raises:
            BrokerBusy: 在途调用达到上限，本次未发出。
            BrokerTimeout: 超过等待上限仍未返回。
        """
        limit = self._call_timeout if timeout is None else timeout
        with self._io_lock:
            if len(self._inflight) >= self._max_inflight:
                raise BrokerBusy(label, len(self._inflight))
        future = self._io_pool.submit(call, *args)
        with self._io_lock:
            self._inflight.add(future)
            if submit:
                self._pending_submits.add(future)

        def _forget(done: Future[Any]) -> None:
            with self._io_lock:
                self._inflight.discard(done)

        def _mark_submit_done(done: Future[Any]) -> None:
            with self._io_lock:
                self._last_submit_done_at = time.monotonic()

        future.add_done_callback(_forget)
        if submit:
            # 记录提交结束时刻：只有在该时刻之后发起的查询才可能包含这笔委托。
            future.add_done_callback(_mark_submit_done)
        try:
            return future.result(timeout=limit)
        except FuturesTimeoutError as exc:
            # 排队中的任务必须撤销，否则超时返回后它仍会执行并真实下单。
            cancelled = future.cancel()
            self._order_state_unknown = True
            if cancelled:
                self.logger.error(
                    "QMT_CALL_TIMEOUT_CANCELLED 券商接口超时，排队任务已取消 "
                    "label=%s timeout=%.1fs；本次未提交。",
                    label,
                    limit,
                )
            else:
                self.logger.error(
                    "QMT_CALL_TIMEOUT 券商接口超时且调用已在执行，无法撤回 "
                    "label=%s timeout=%.1fs submit=%s；结果未知，禁止重发。",
                    label,
                    limit,
                    submit,
                )
            raise BrokerTimeout(label, limit) from exc

    def _resolve_unknown_state(self, query_started: float) -> None:
        """在委托查询成功后尝试解除下单阻断。

        Args:
            query_started: 本次查询发起时的 monotonic 时间戳。

        说明:
            仍在后台等待回调的提交可能尚未出现在这次结果里；即使提交已经
            结束，只要它是在本次查询发起之后才结束的，结果同样不可信。
            两种情况都继续保持阻断，等下一次完整查询。
        """
        if self._has_unresolved_submits():
            self.logger.warn(
                "QMT_ORDER_STATE_STILL_UNKNOWN 委托查询成功但仍有未决提交 "
                "pending=%d；继续保持下单阻断。",
                len(self._pending_submits),
            )
            return
        if query_started <= self._last_submit_done_at:
            self.logger.warn(
                "QMT_ORDER_STATE_STILL_UNKNOWN 提交在本次查询发起之后才结束，"
                "查询结果可能不含该委托；继续保持下单阻断。"
            )
            return
        self._order_state_unknown = False

    def _has_unresolved_submits(self) -> bool:
        """是否存在尚未结束的委托提交。

        Returns:
            仍有在途提交返回 True。
        """
        with self._io_lock:
            self._pending_submits = {
                future for future in self._pending_submits if not future.done()
            }
            return bool(self._pending_submits)

    def _account(self, code: str) -> Any:
        if not is_futures_code(code):
            return self.stock_account
        if self.futures_account is None:
            raise RuntimeError("请求提交期货委托，但未配置期货账户")
        return self.futures_account

    @override
    def set_subportfolios(self, configs: list[SubPortfolioConfig]) -> None:
        """在创建策略子账户前刷新 QMT 账户状态。"""
        self.refresh(force=True)

    @override
    def refresh(
        self,
        now: pd.Timestamp | None = None,
        *,
        force: bool = False,
    ) -> None:
        """刷新 QMT 资产、持仓和账户净值。

        Args:
            now: 当前时间。
            force: 是否忽略查询节流并立即刷新。
        """
        stamp = time.monotonic()
        if not force and stamp - self._last_refresh < self._query_ttl_seconds:
            return
        self._last_refresh = stamp
        try:
            stock_asset = self._bounded("query_stock_asset", self.trader.query_stock_asset, self.stock_account)
        except Exception as exc:
            stock_asset = None
            if (
                stamp - self._last_position_error_at
                >= self.settings.error_log_throttle_seconds
            ):
                self.logger.error(
                    "QMT_ASSET_QUERY_FAILED 股票账户资产查询失败 error=%s；"
                    "继续使用上次资产快照",
                    exc,
                )
                self._last_position_error_at = stamp
        try:
            futures_asset = (
                self._bounded("query_stock_asset_futures", self.trader.query_stock_asset, self.futures_account)
                if self.futures_account is not None
                else None
            )
        except Exception as exc:
            futures_asset = None
            if (
                stamp - self._last_position_error_at
                >= self.settings.error_log_throttle_seconds
            ):
                self.logger.error(
                    "QMT_ASSET_QUERY_FAILED 期货账户资产查询失败 error=%s；"
                    "继续使用上次资产快照",
                    exc,
                )
                self._last_position_error_at = stamp
        stock = self.subportfolios[0]
        futures = self.subportfolios[1]
        if stock_asset is not None:
            stock.cash = float(stock_asset.cash)
            stock.available_cash = max(
                0.0,
                float(stock_asset.cash) - float(stock_asset.frozen_cash),
            )
            stock.total_value = float(stock_asset.total_asset)
        if futures_asset is not None:
            futures.cash = float(futures_asset.cash)
            futures.available_cash = max(
                0.0,
                float(futures_asset.cash) - float(futures_asset.frozen_cash),
            )
            futures.total_value = float(futures_asset.total_asset)

        account_targets = [(self.stock_account, stock)]
        if self.futures_account is not None:
            account_targets.append((self.futures_account, futures))
        snapshots: list[
            tuple[Any, SubPortfolio, dict[str, Position], dict[str, Position]]
        ] = []
        for account, target in account_targets:
            try:
                raw_positions = self._bounded("query_stock_positions", self.trader.query_stock_positions, account)
                if raw_positions is None:
                    raise RuntimeError("QMT 持仓查询返回空对象")
            except Exception as exc:
                if (
                    stamp - self._last_position_error_at
                    >= self.settings.error_log_throttle_seconds
                ):
                    self.logger.error(
                        "QMT_POSITION_QUERY_FAILED 账户持仓查询失败 "
                        "account=%s error=%s；继续使用上次持仓快照",
                        getattr(account, "account_id", ""),
                        exc,
                    )
                    self._last_position_error_at = stamp
                continue
            longs: dict[str, Position] = {}
            shorts: dict[str, Position] = {}
            for raw in raw_positions:
                volume = int(getattr(raw, "volume", 0) or 0)
                if volume <= 0:
                    continue
                code = qmt_to_jq(getattr(raw, "stock_code", ""))
                pos = Position(
                    total_amount=volume,
                    closeable_amount=int(getattr(raw, "can_use_volume", volume) or 0),
                    avg_cost=float(getattr(raw, "avg_price", raw.open_price) or 0.0),
                )
                direction = int(getattr(raw, "direction", 48) or 48)
                if is_futures_code(code) and direction == 49:
                    shorts[code] = pos
                else:
                    longs[code] = pos
            snapshots.append((account, target, longs, shorts))
        for _, target, longs, shorts in snapshots:
            target.long_positions = longs
            target.short_positions = shorts
        # 仅当全部账户都查询成功才刷新持仓时效戳：任一账户失败时，
        # 该账户的持仓仍是旧快照，不能让过期保护（5 秒）失效。
        if snapshots and len(snapshots) == len(account_targets):
            self._last_positions_success = stamp
        self.total_value = stock.total_value + futures.total_value
        self.available_cash = stock.available_cash + futures.available_cash
        if snapshots and not self._positions_logged:
            self._positions_logged = True
            self.logger.info(
                "QMT_POSITION_SNAPSHOT 账户快照 account=%s longs=%d shorts=%d "
                "total_value=%.2f available_cash=%.2f",
                getattr(self.stock_account, "account_id", ""),
                len(stock.long_positions),
                len(stock.short_positions),
                self.total_value,
                self.available_cash,
            )

    def _refresh_orders(self) -> None:
        query_started = time.monotonic()
        accounts = [self.stock_account]
        if self.futures_account is not None:
            accounts.append(self.futures_account)
        raw_orders: list[Any] = []
        failures: list[str] = []
        for account in accounts:
            try:
                result = self._bounded("query_stock_orders", self.trader.query_stock_orders, account)
                if result is None:
                    raise RuntimeError("query_stock_orders 返回 None，委托列表未确认")
                raw_orders.extend(list(result))
            except Exception as exc:
                account_kind = "股票" if account is self.stock_account else "期货"
                failures.append(f"{account_kind}账户 {exc!r}")
                stamp = time.monotonic()
                if (
                    stamp - self._last_order_error_at
                    >= self.settings.error_log_throttle_seconds
                ):
                    self.logger.error(
                        "QMT_ORDER_QUERY_FAILED 账户委托查询失败 "
                        "account=%s error=%s；继续使用上次未完成委托快照",
                        getattr(account, "account_id", ""),
                        exc,
                    )
                    self._last_order_error_at = stamp
        if failures:
            # 查询失败不能视为没有委托。保留此前的活动订单集合和本地新提交的
            # 订单，直到完整查询成功。
            self._active_order_ids.update(self._local_open_since)
            raise RuntimeError("QMT 委托查询不完整 | " + " | ".join(failures))

        self._resolve_unknown_state(query_started)
        active_ids: set[int] = set()
        seen_ids: set[int] = set()
        for raw in raw_orders:
            order_id = int(getattr(raw, "order_id", 0) or 0)
            if order_id <= 0:
                continue
            seen_ids.add(order_id)
            if order_id in self.orders:
                tracked = self.orders[order_id]
            else:
                code = qmt_to_jq(getattr(raw, "stock_code", ""))
                action = int(getattr(raw, "order_type", 0) or 0)
                close_short_types = {
                    self.xtconstant.FUTURE_CLOSE_SHORT_TODAY_FIRST,
                    self.xtconstant.FUTURE_CLOSE_SHORT_HISTORY,
                }
                tracked = JQOrder(
                    order_id=order_id,
                    security=code,
                    amount=int(getattr(raw, "order_volume", 0) or 0),
                    is_buy=action
                    in (
                        self.xtconstant.STOCK_BUY,
                        self.xtconstant.FUTURE_OPEN_LONG,
                        *close_short_types,
                    ),
                    limit_price=float(getattr(raw, "price", 0.0) or 0.0),
                    style=LimitOrderStyle(float(getattr(raw, "price", 0.0) or 0.0)),
                    pindex=1 if is_futures_code(code) else 0,
                    side=(
                        "short"
                        if action
                        in (
                            self.xtconstant.FUTURE_OPEN_SHORT,
                            *close_short_types,
                        )
                        else "long"
                    ),
                    entrust_time=pd.Timestamp.now(),
                    # 首次发现时以券商回报的已成交量初始化，避免把接管前
                    # 发生的成交当作本次运行的新成交记入 fallback 成交流。
                    filled=int(getattr(raw, "traded_volume", 0) or 0),
                    account_kind=("futures" if is_futures_code(code) else "stock"),
                )
                self.orders[order_id] = tracked
                tracked.is_futures_close = is_futures_code(code) and action in {
                    self.xtconstant.FUTURE_CLOSE_SHORT_TODAY_FIRST,
                    self.xtconstant.FUTURE_CLOSE_SHORT_HISTORY,
                    self.xtconstant.FUTURE_CLOSE_LONG_TODAY_FIRST,
                    self.xtconstant.FUTURE_CLOSE_LONG_HISTORY,
                }
                self.logger.info(
                    "QMT_ORDER_DISCOVERED 发现账户已有委托 order_id=%s "
                    "security=%s is_buy=%s amount=%d price=%.6f",
                    order_id,
                    tracked.security,
                    tracked.is_buy,
                    tracked.amount,
                    tracked.limit_price,
                )
            previous_status = tracked.status
            previous_filled = int(tracked.filled)
            reported_filled = int(getattr(raw, "traded_volume", 0) or 0)
            reported_price = float(getattr(raw, "traded_price", 0.0) or 0.0)
            tracked.price = reported_price
            if reported_filled > previous_filled:
                fill_quantity = reported_filled - previous_filled
                fill_price = (
                    reported_price if reported_price > 0 else tracked.limit_price
                )
                self._fallback_trade_fills.append(
                    {
                        "trade_id": (f"order:{order_id}:filled:{reported_filled}"),
                        "time": str(pd.Timestamp.now()),
                        "security": tracked.security,
                        "side": "BID" if tracked.is_buy else "ASK",
                        "amount": fill_quantity,
                        "price": fill_price,
                        "order_id": order_id,
                    }
                )
                self.logger.info(
                    "QMT_FILL_FALLBACK 按委托回报确认成交 order_id=%s "
                    "security=%s side=%s amount=%d price=%.6f filled=%d/%d",
                    order_id,
                    tracked.security,
                    "BUY" if tracked.is_buy else "SELL",
                    fill_quantity,
                    fill_price,
                    reported_filled,
                    tracked.amount,
                )
            tracked.filled = reported_filled
            status = int(getattr(raw, "order_status", 255) or 255)
            tracked.status = (
                "open" if status in self.settings.open_order_statuses else "closed"
            )
            if tracked.status == "open":
                active_ids.add(order_id)
            else:
                self._local_open_since.pop(order_id, None)
                if previous_status == "open":
                    self.logger.info(
                        "QMT_ORDER_CLOSED 委托结束 order_id=%s security=%s "
                        "filled=%d/%d status=%s",
                        order_id,
                        tracked.security,
                        tracked.filled,
                        tracked.amount,
                        status,
                    )
                if (
                    previous_status == "open"
                    and tracked.remaining > 0
                    and tracked.is_futures_close
                    and not tracked.close_failure_counted
                ):
                    key = (tracked.security, tracked.side)
                    self._close_failures[key] = self._close_failures.get(key, 0) + 1
                    tracked.close_failure_counted = True

        # 新委托可能晚于提交动作才出现在查询结果中。短时间内继续将其视为
        # 未完成，避免因为查询延迟而重复下单。
        stamp = time.monotonic()
        for order_id, submitted_at in list(self._local_open_since.items()):
            tracked = self.orders.get(order_id)
            if tracked is None or tracked.status != "open":
                self._local_open_since.pop(order_id, None)
                continue
            if (
                order_id not in seen_ids
                and stamp - submitted_at < self.settings.order_visibility_seconds
            ):
                active_ids.add(order_id)
        self._active_order_ids = active_ids

    @override
    def on_tick(self, tick: TickSnapshot) -> None:
        """缓存 QMT 最新 Tick 行情。"""
        self.latest[tick.code] = tick

    def _order_type(self, security: str, side: str, delta: int) -> int:
        if not is_futures_code(security):
            return (
                self.xtconstant.STOCK_BUY if delta > 0 else self.xtconstant.STOCK_SELL
            )
        if side == "short":
            if delta >= 0:
                return self.xtconstant.FUTURE_OPEN_SHORT
            failures = self._close_failures.get((security, side), 0)
            if failures % 2:
                self.logger.warn(
                    "QMT_CLOSE_FALLBACK 空头平仓回退历史仓类型 "
                    "security=%s side=short type=HISTORY failures=%d",
                    security,
                    failures,
                )
                return self.xtconstant.FUTURE_CLOSE_SHORT_HISTORY
            return self.xtconstant.FUTURE_CLOSE_SHORT_TODAY_FIRST
        if delta > 0:
            return self.xtconstant.FUTURE_OPEN_LONG
        failures = self._close_failures.get((security, side), 0)
        if failures % 2:
            self.logger.warn(
                "QMT_CLOSE_FALLBACK 多头平仓回退历史仓类型 "
                "security=%s side=long type=HISTORY failures=%d",
                security,
                failures,
            )
            return self.xtconstant.FUTURE_CLOSE_LONG_HISTORY
        return self.xtconstant.FUTURE_CLOSE_LONG_TODAY_FIRST

    def _make_order(
        self,
        security: str,
        amount: int,
        *,
        limit: float,
        pindex: int,
        side: str,
    ) -> JQOrder | None:
        self.refresh()
        current_positions = (
            self.subportfolios[pindex].short_positions
            if side == "short"
            else self.subportfolios[pindex].long_positions
        )
        current = int(current_positions.get(security, Position()).total_amount)
        target = int(amount)
        delta_abs = abs(target - current)
        if delta_abs <= 0:
            return None
        # order_target 通过 _make_order 传入目标持仓；order() 则传入带方向的
        # 数量，并由兼容层单独处理。
        raise RuntimeError("内部调用错误：请使用 _submit_delta")

    def _submit_delta(
        self,
        security: str,
        delta: int,
        *,
        limit: float,
        pindex: int,
        side: str,
    ) -> JQOrder | None:
        if delta == 0:
            return None
        if self._order_state_unknown or self._has_unresolved_submits():
            self.logger.error(
                "QMT_SUBMIT_BLOCKED_UNKNOWN_STATE 委托状态未知，拒绝提交新委托 | "
                "标的=%s | 方向=%s | 数量=%d | 未决提交=%d | "
                "处理=等待完整委托查询对账",
                security,
                "买入" if delta > 0 else "卖出",
                abs(int(delta)),
                len(self._pending_submits),
            )
            return None
        self.refresh()
        position_age = time.monotonic() - self._last_positions_success
        if (
            self._last_positions_success <= 0
            or position_age > self.settings.position_refresh_seconds
        ):
            self.logger.error(
                "QMT_ORDER_BLOCKED_STALE_POSITIONS 持仓快照不可用 | 标的=%s | "
                "方向=%s | 数量=%d | 原因=%s | 有效期=%.2f秒 | 处理=本次未下单",
                security,
                "买入" if delta > 0 else "卖出",
                abs(delta),
                f"最近一次成功刷新已过去 {position_age:.2f} 秒"
                if self._last_positions_success > 0
                else "尚无成功的持仓查询",
                self.settings.position_refresh_seconds,
            )
            return None
        qmt_code = jq_to_qmt(security)
        account = self._account(security)
        is_close = is_futures_code(security) and (
            (side == "short" and delta < 0) or (side == "long" and delta < 0)
        )
        order_type = self._order_type(security, side, delta)
        order_id = None
        last_error: Exception | None = None
        outcome_unknown = False
        for attempt in range(2):
            try:
                order_id = self._bounded(
                    "order_stock",
                    self.trader.order_stock,
                    account,
                    qmt_code,
                    order_type,
                    abs(int(delta)),
                    self.xtconstant.FIX_PRICE,
                    float(limit),
                    "159981_market_making",
                    "159981_mm",
                    submit=True,
                )
            except BrokerBusy:
                # 结果确定：本次未发出，可以安全跳过本轮。
                self.logger.error(
                    "QMT_SUBMIT_BACKPRESSURE 在途调用已满，本次委托未提交 | "
                    "标的=%s | 数量=%d",
                    security,
                    abs(int(delta)),
                )
                return None
            except Exception as exc:
                last_error = exc
                order_id = None
                # 异常意味着委托结果未知：可能已被券商受理。自动重发会造成
                # 重复下单，只有确定性拒绝（order_id < 0）才允许换类型重试。
                outcome_unknown = True
            if order_id is not None and int(order_id) >= 0:
                break
            if outcome_unknown:
                break
            if not is_close or attempt == 1:
                break
            key = (security, side)
            self._close_failures[key] = self._close_failures.get(key, 0) + 1
            order_type = self._order_type(security, side, delta)
        if order_id is None or int(order_id) < 0:
            if outcome_unknown:
                self.logger.error(
                    "QMT_ORDER_OUTCOME_UNKNOWN 委托提交结果未知 | 标的=%s | "
                    "方向=%s | 数量=%d | 限价=%.6f | 类型=%s | 原因=%r | "
                    "处理=本次调用未重发，需核对券商当日委托",
                    security,
                    "买入" if delta > 0 else "卖出",
                    abs(delta),
                    limit,
                    order_type,
                    last_error,
                )
                return None
            self.logger.error(
                "QMT_ORDER_REJECTED 报单接口未返回有效委托编号 | 标的=%s | "
                "方向=%s | 数量=%d | 限价=%.6f | 类型=%s | 接口返回=%s | "
                "原因=接口未提供拒单详情，可核对券商错误回报",
                security,
                "买入" if delta > 0 else "卖出",
                abs(delta),
                limit,
                order_type,
                order_id,
            )
            return None
        order = JQOrder(
            order_id=int(order_id),
            security=security,
            amount=abs(int(delta)),
            is_buy=delta > 0,
            limit_price=float(limit),
            style=LimitOrderStyle(limit),
            pindex=pindex,
            side=side,
            entrust_time=pd.Timestamp.now(),
            account_kind="futures" if is_futures_code(security) else "stock",
        )
        order.is_futures_close = is_close
        self.orders[order.order_id] = order
        self._active_order_ids.add(order.order_id)
        self._local_open_since[order.order_id] = time.monotonic()
        self.order_events.append(
            {
                "time": str(order.entrust_time),
                "event": "SUBMIT",
                "order_id": order.order_id,
                "security": security,
                "amount": abs(int(delta)),
                "is_buy": delta > 0,
                "limit": float(limit),
                "order_type": order_type,
                "qmt_code": qmt_code,
            }
        )
        self.logger.warn(
            "QMT_LIVE_ORDER 提交实盘委托 %s %s qty=%d limit=%.6f type=%s id=%s",
            security,
            "买入" if delta > 0 else "卖出",
            abs(int(delta)),
            limit,
            order_type,
            order_id,
        )
        return order

    @override
    def order(
        self,
        security: str,
        amount: int,
        style: LimitOrderStyle,
        pindex: int = 0,
    ) -> JQOrder | None:
        """按带方向的数量提交 QMT 委托。

        Args:
            security: 证券代码。
            amount: 正数表示买入，负数表示卖出。
            style: 委托价格参数。
            pindex: 子账户索引。

        Returns:
            已提交订单；提交失败时返回 ``None``。
        """
        return self._submit_delta(
            security,
            int(amount),
            limit=style.limit_price,
            pindex=pindex,
            side="short" if is_futures_code(security) and amount < 0 else "long",
        )

    @override
    def order_target(
        self,
        security: str,
        target: int,
        style: LimitOrderStyle,
        side: str = "long",
        pindex: int = 1,
    ) -> JQOrder | None:
        """将 QMT 持仓调整到目标数量。

        Args:
            security: 证券代码。
            target: 目标持仓数量。
            style: 委托价格参数。
            side: 持仓方向。
            pindex: 子账户索引。

        Returns:
            已提交订单；无需交易时返回 ``None``。
        """
        self.refresh()
        positions = (
            self.subportfolios[pindex].short_positions
            if side == "short"
            else self.subportfolios[pindex].long_positions
        )
        current = int(positions.get(security, Position()).total_amount)
        delta = int(target) - current
        return self._submit_delta(
            security,
            delta,
            limit=style.limit_price,
            pindex=pindex,
            side=side,
        )

    @override
    def cancel_order(self, order: JQOrder) -> None:
        """向 QMT 提交撤单请求。"""
        result = self._bounded(
            "cancel_order_stock",
            self.trader.cancel_order_stock,
            self._account(order.security),
            int(order.order_id),
        )
        if result is not None and int(result) < 0:
            self.logger.error(
                "QMT_CANCEL_REJECTED 撤单请求失败 | 委托编号=%s | 标的=%s | "
                "接口返回=%s | 处理=原单撤销未确认，等待券商回报",
                order.order_id,
                order.security,
                result,
            )
            raise RuntimeError(f"QMT 拒绝撤销 {order.security} 的委托：{result}")
        self.order_events.append(
            {
                "time": str(pd.Timestamp.now()),
                "event": "CANCEL_REQUEST",
                "order_id": order.order_id,
                "security": order.security,
            }
        )
        self.logger.info(
            "QMT_CANCEL_SENT 撤单已发送 order_id=%s security=%s remaining=%d",
            order.order_id,
            order.security,
            order.remaining,
        )

    @override
    def get_open_orders(self) -> list[JQOrder]:
        """查询并返回 QMT 未完成订单。"""
        self._refresh_orders()
        return [
            order
            for order_id, order in self.orders.items()
            if order_id in getattr(self, "_active_order_ids", set())
        ]

    @override
    def get_trades(self) -> list[dict[str, Any]]:
        """查询并返回 QMT 成交记录。"""
        accounts = [self.stock_account]
        if self.futures_account is not None:
            accounts.append(self.futures_account)
        rows: list[dict[str, Any]] = []
        complete = True
        for account in accounts:
            try:
                query = getattr(self.trader, "query_stock_trades", None)
                if query is None:
                    raise RuntimeError("QMT 不支持成交查询")
                result = self._bounded(
                    "query_stock_trades", query, account
                )
                if result is None:
                    raise RuntimeError("QMT 成交查询返回空对象")
            except Exception as exc:
                complete = False
                stamp = time.monotonic()
                if (
                    stamp - self._last_trade_error_at
                    >= self.settings.error_log_throttle_seconds
                ):
                    self.logger.error(
                        "QMT_TRADE_QUERY_FAILED 账户成交查询失败 "
                        "account=%s error=%s；改用订单成交增量",
                        getattr(account, "account_id", ""),
                        exc,
                    )
                    self._last_trade_error_at = stamp
                continue
            for raw in list(result):
                order_id = int(getattr(raw, "order_id", 0) or 0)
                tracked = self.orders.get(order_id)
                code = (
                    tracked.security
                    if tracked is not None
                    else qmt_to_jq(getattr(raw, "stock_code", ""))
                )
                action = int(getattr(raw, "order_type", 0) or 0)
                is_buy = (
                    tracked.is_buy
                    if tracked is not None
                    else action
                    in (
                        self.xtconstant.STOCK_BUY,
                        self.xtconstant.FUTURE_OPEN_LONG,
                        self.xtconstant.FUTURE_CLOSE_SHORT_TODAY_FIRST,
                        self.xtconstant.FUTURE_CLOSE_SHORT_HISTORY,
                    )
                )
                rows.append(
                    {
                        "trade_id": getattr(
                            raw,
                            "traded_id",
                            f"{order_id}:{getattr(raw, 'traded_time', '')}",
                        ),
                        "time": getattr(raw, "traded_time", ""),
                        "security": code,
                        "side": "BID" if is_buy else "ASK",
                        "amount": int(getattr(raw, "traded_volume", 0) or 0),
                        "price": float(getattr(raw, "traded_price", 0.0) or 0.0),
                        "order_id": order_id,
                    }
                )
        if complete:
            return rows
        return list(self._fallback_trade_fills)

    @override
    def get_orders(self) -> dict[int, JQOrder]:
        """刷新后返回 QMT 订单映射。"""
        self._refresh_orders()
        return dict(self.orders)

    def record(self, now: pd.Timestamp, **kwargs: Any) -> None:
        """记录一行实盘账户时序数据。"""
        row: dict[str, Any] = {"time": str(now)}
        for key, value in kwargs.items():
            if isinstance(value, (str, int, float, bool, np.integer, np.floating)):
                row[key] = value
        self.records.append(row)

    @override
    def close(self) -> None:
        """停止 QMT 交易线程，取消排队任务并标记无法撤回的调用。"""
        try:
            with contextlib.suppress(Exception):
                self.trader.stop()
            with self._io_lock:
                inflight = list(self._inflight)
            cancelled = sum(1 for future in inflight if future.cancel())
            still_running = [
                future
                for future in inflight
                if not future.cancelled() and not future.done()
            ]
            if cancelled:
                self.logger.warn(
                    "QMT_CLOSE_CANCELLED 关闭时取消 %d 个尚未开始的券商调用；"
                    "这些调用未提交。",
                    cancelled,
                )
            if still_running:
                # 已经开始执行的调用无法撤回，结果只能靠事后对账。
                self._order_state_unknown = True
                self.logger.error(
                    "QMT_CLOSE_INFLIGHT_UNKNOWN 关闭时仍有 %d 个券商调用在执行，"
                    "无法撤回；委托结果未知，需核对当日委托。",
                    len(still_running),
                )
        finally:
            # 卡在 xtquant 内部的线程不能等待，否则 close 会一起挂住。
            self._io_pool.shutdown(wait=False, cancel_futures=True)
