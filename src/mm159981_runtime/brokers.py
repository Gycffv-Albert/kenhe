"""Paper and QMT brokerage adapters."""

from __future__ import annotations

import datetime as dt
import itertools
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .models import (
    FixedSlippage,
    JQOrder,
    LimitOrderStyle,
    OrderCost,
    Position,
    RuntimeLogger,
    SubPortfolio,
    SubPortfolioConfig,
    TickSnapshot,
    as_timestamp,
)
from .symbols import is_futures_code, jq_to_qmt, product_of, qmt_to_jq


MULTIPLIERS = {"FG": 20.0, "MA": 10.0, "TA": 5.0}
ETF_LOT = 100
ETF_TICK = 0.001
FUTURES_TICK = {"FG": 1.0, "MA": 1.0, "TA": 2.0}


class BrokerBase:
    starting_cash: float
    total_value: float
    available_cash: float
    subportfolios: list[SubPortfolio]
    orders: dict[int, JQOrder]
    fills: list[dict[str, Any]]
    order_events: list[dict[str, Any]]

    def set_subportfolios(self, configs: list[SubPortfolioConfig]) -> None:
        raise NotImplementedError

    def order(self, *args: Any, **kwargs: Any) -> JQOrder | None:
        raise NotImplementedError

    def order_target(self, *args: Any, **kwargs: Any) -> JQOrder | None:
        raise NotImplementedError

    def cancel_order(self, order: JQOrder) -> None:
        raise NotImplementedError

    def get_open_orders(self) -> list[JQOrder]:
        raise NotImplementedError

    def get_orders(self) -> dict[int, JQOrder]:
        return {}

    def get_trades(self) -> list[dict[str, Any]]:
        return []

    def on_tick(self, tick: TickSnapshot) -> None:
        return

    def refresh(self, now: pd.Timestamp | None = None) -> None:
        return

    def close(self) -> None:
        return


class PaperBroker(BrokerBase):
    """Internal paper account with a conservative L1 queue model."""

    def __init__(
        self,
        *,
        starting_cash: float,
        execution_mode: str = "queue",
        logger: RuntimeLogger | None = None,
        fee_rate: float = 0.0001,
        margin_rate: float = 0.20,
    ):
        if execution_mode not in ("touch", "immediate", "queue"):
            raise ValueError(execution_mode)
        self.starting_cash = float(starting_cash)
        self.execution_mode = execution_mode
        self.logger = logger or RuntimeLogger()
        self.fee_rate = float(fee_rate)
        self.margin_rate = float(margin_rate)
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

    def set_subportfolios(self, configs: list[SubPortfolioConfig]) -> None:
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
            if order.status == "open" and order.account_kind == "stock" and order.is_buy:
                total += order.remaining * order.limit_price * (1.0 + self.fee_rate)
        return total

    def refresh(self, now: pd.Timestamp | None = None) -> None:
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
            mult = MULTIPLIERS.get(product_of(code), 1.0)
            unrealized += (pos.avg_cost - mark) * pos.total_amount * mult
            margin += mark * pos.total_amount * mult * self.margin_rate
        for code, pos in futures.long_positions.items():
            mark = self._mark(code, pos.avg_cost)
            mult = MULTIPLIERS.get(product_of(code), 1.0)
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
            # QMT commonly exports ETF cumulative volume in lots.
            if value <= 0:
                value = tick.source_volume * ETF_LOT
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
        ratio = 0.05
        if order.account_kind == "stock":
            capacity = int(delta * ratio / ETF_LOT) * ETF_LOT
            return float(capacity) if delta >= ETF_LOT else 0.0
        return float(max(1, int(delta * ratio)))

    def _fill_price(self, order: JQOrder, tick: TickSnapshot) -> float | None:
        limit = order.limit_price
        if order.is_buy:
            if tick.current > limit and tick.a1_p > limit:
                return None
            if limit > tick.a1_p:
                tick_size = (
                    ETF_TICK
                    if order.account_kind == "stock"
                    else FUTURES_TICK.get(product_of(order.security), 1.0)
                )
                return min(limit, tick.a1_p + 2.0 * tick_size)
            return min(limit, tick.a1_p) if tick.a1_p <= limit else limit
        if tick.current < limit and tick.b1_p < limit:
            return None
        if limit < tick.b1_p:
            tick_size = (
                ETF_TICK
                if order.account_kind == "stock"
                else FUTURES_TICK.get(product_of(order.security), 1.0)
            )
            return max(limit, tick.b1_p - 2.0 * tick_size)
        return max(limit, tick.b1_p) if tick.b1_p >= limit else limit

    def _queue_quantity(
        self, order: JQOrder, tick: TickSnapshot, delta: float
    ) -> float:
        if delta <= 0:
            return 0.0
        traded = tick.current <= order.limit_price if order.is_buy else tick.current >= order.limit_price
        if not traded:
            return 0.0
        consumed = min(order.queue_ahead, delta)
        order.queue_ahead = max(0.0, order.queue_ahead - consumed)
        available = max(0.0, delta - consumed)
        return min(float(order.remaining), self._fill_capacity(order, available))

    def _apply_fill(self, order: JQOrder, quantity: float, price: float) -> None:
        quantity = int(quantity)
        if quantity <= 0 or not self.subportfolios:
            return
        stock = self.subportfolios[0]
        if order.account_kind == "stock":
            pos = stock.long_positions.setdefault(order.security, Position())
            fee = quantity * price * self.fee_rate
            if order.is_buy:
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
            mult = MULTIPLIERS.get(product_of(order.security), 1.0)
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
            (order.price * (order.filled - quantity) + price * quantity)
            / order.filled
        )
        if order.remaining <= 0:
            order.status = "filled"
            order.finish_time = self.now
        self.fills.append(
            {
                "trade_id": len(self.fills)+1,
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

    def get_trades(self) -> list[dict[str, Any]]:
        return list(self.fills)

    def get_orders(self) -> dict[int, JQOrder]:
        return dict(self.orders)

    def on_tick(self, tick: TickSnapshot) -> None:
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
                quantity = int(quantity / ETF_LOT) * ETF_LOT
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

    def order(
        self,
        security: str,
        amount: int,
        style: LimitOrderStyle,
        pindex: int = 0,
    ) -> JQOrder | None:
        return self._make_order(
            security,
            amount,
            is_buy=amount > 0,
            limit=style.limit_price,
            pindex=pindex,
            side="long",
        )

    def order_target(
        self,
        security: str,
        target: int,
        style: LimitOrderStyle,
        side: str = "long",
        pindex: int = 1,
    ) -> JQOrder | None:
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

    def cancel_order(self, order: JQOrder) -> None:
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

    def get_open_orders(self) -> list[JQOrder]:
        return [order for order in self.orders.values() if order.status == "open"]

    def record(self, now: pd.Timestamp, **kwargs: Any) -> None:
        row = {"time": str(now)}
        for key, value in kwargs.items():
            if isinstance(value, (str, int, float, bool, np.integer, np.floating)):
                row[key] = value
        self.records.append(row)


class _TraderCallback:
    def __init__(self, logger: RuntimeLogger):
        self.logger = logger

    def on_disconnected(self) -> None:
        self.logger.error("QMT trader disconnected")

    def on_order_error(self, error: Any) -> None:
        self.logger.error(
            "QMT order error id=%s msg=%s",
            getattr(error, "error_id", ""),
            getattr(error, "error_msg", ""),
        )

    def on_cancel_error(self, error: Any) -> None:
        self.logger.error(
            "QMT cancel error id=%s msg=%s",
            getattr(error, "error_id", ""),
            getattr(error, "error_msg", ""),
        )


class XtQuantBroker(BrokerBase):
    """QMT xttrader adapter for a stock account and optional futures account."""

    _OPEN_STATUSES = {48, 49, 50, 51, 55, 255}

    def __init__(
        self,
        *,
        qmt_path: str,
        stock_account_id: str,
        futures_account_id: str = "",
        starting_cash: float,
        logger: RuntimeLogger | None = None,
        fee_rate: float = 0.0001,
    ):
        from xtquant import xtconstant, xttrader, xttype

        self.xtconstant = xtconstant
        self.xttype = xttype
        self.logger = logger or RuntimeLogger()
        if not qmt_path:
            raise ValueError("qmt_path is required for live trading")
        if not stock_account_id:
            raise ValueError("stock_account_id is required for live trading")
        has_futures = bool(str(futures_account_id or "").strip())
        session = int(time.time() * 1000)
        self.trader = xttrader.XtQuantTrader(
            str(Path(qmt_path)),
            session,
            _TraderCallback(self.logger),
        )
        self.trader.start()
        connected = self.trader.connect()
        if connected != 0:
            raise RuntimeError(f"QMT trader connect failed: {connected}")
        self.stock_account = xttype.StockAccount(stock_account_id, "STOCK")
        if self.trader.subscribe(self.stock_account) != 0:
            raise RuntimeError("QMT stock account subscribe failed")
        self.futures_account = None
        if has_futures:
            self.futures_account = xttype.StockAccount(
                futures_account_id,
                "FUTURE",
            )
            if self.trader.subscribe(self.futures_account) != 0:
                raise RuntimeError("QMT futures account subscribe failed")
        self.starting_cash = float(starting_cash)
        self.fee_rate = float(fee_rate)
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

    def _account(self, code: str) -> Any:
        if not is_futures_code(code):
            return self.stock_account
        if self.futures_account is None:
            raise RuntimeError(
                "futures order requested but no futures account is configured"
            )
        return self.futures_account

    def set_subportfolios(self, configs: list[SubPortfolioConfig]) -> None:
        self.refresh(force=True)

    def refresh(
        self,
        now: pd.Timestamp | None = None,
        *,
        force: bool = False,
    ) -> None:
        stamp = time.monotonic()
        if not force and stamp - self._last_refresh < self._query_ttl_seconds:
            return
        self._last_refresh = stamp
        try:
            stock_asset = self.trader.query_stock_asset(self.stock_account)
        except Exception as exc:
            stock_asset = None
            if stamp-self._last_position_error_at >= 5.0:
                self.logger.error(
                    "QMT_ASSET_QUERY_FAILED account=stock error=%s; "
                    "keeping last known assets",
                    exc,
                )
                self._last_position_error_at = stamp
        try:
            futures_asset = (
                self.trader.query_stock_asset(self.futures_account)
                if self.futures_account is not None
                else None
            )
        except Exception as exc:
            futures_asset = None
            if stamp-self._last_position_error_at >= 5.0:
                self.logger.error(
                    "QMT_ASSET_QUERY_FAILED account=futures error=%s; "
                    "keeping last known assets",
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
                raw_positions = self.trader.query_stock_positions(account)
                if raw_positions is None:
                    raise RuntimeError("query_stock_positions returned None")
            except Exception as exc:
                if stamp-self._last_position_error_at >= 5.0:
                    self.logger.error(
                        "QMT_POSITION_QUERY_FAILED account=%s error=%s; "
                        "keeping last known positions",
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
        if snapshots:
            self._last_positions_success = stamp
        self.total_value = stock.total_value + futures.total_value
        self.available_cash = stock.available_cash + futures.available_cash

    def _refresh_orders(self) -> None:
        accounts = [self.stock_account]
        if self.futures_account is not None:
            accounts.append(self.futures_account)
        raw_orders: list[Any] = []
        all_ok = True
        for account in accounts:
            try:
                result = self.trader.query_stock_orders(account)
                if result is None:
                    raise RuntimeError("query_stock_orders returned None")
                raw_orders.extend(list(result))
            except Exception as exc:
                all_ok = False
                stamp = time.monotonic()
                if stamp-self._last_order_error_at >= 5.0:
                    self.logger.error(
                        "QMT_ORDER_QUERY_FAILED account=%s error=%s; "
                        "keeping last known open orders",
                        getattr(account, "account_id", ""),
                        exc,
                    )
                    self._last_order_error_at = stamp
        if not all_ok:
            # Unknown is not empty. Keep both the previous active set and any
            # locally submitted order until a full query succeeds.
            self._active_order_ids.update(self._local_open_since)
            raise RuntimeError("QMT order query incomplete")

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
                    style=LimitOrderStyle(
                        float(getattr(raw, "price", 0.0) or 0.0)
                    ),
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
                    account_kind=(
                        "futures" if is_futures_code(code) else "stock"
                    ),
                )
                self.orders[order_id] = tracked
                tracked._is_futures_close = (
                    is_futures_code(code)
                    and action
                    in {
                        self.xtconstant.FUTURE_CLOSE_SHORT_TODAY_FIRST,
                        self.xtconstant.FUTURE_CLOSE_SHORT_HISTORY,
                        self.xtconstant.FUTURE_CLOSE_LONG_TODAY_FIRST,
                        self.xtconstant.FUTURE_CLOSE_LONG_HISTORY,
                    }
                )
            previous_status = tracked.status
            previous_filled = int(tracked.filled)
            reported_filled = int(getattr(raw, "traded_volume", 0) or 0)
            reported_price = float(
                getattr(raw, "traded_price", 0.0) or 0.0
            )
            tracked.price = reported_price
            if reported_filled > previous_filled:
                fill_quantity = reported_filled-previous_filled
                self._fallback_trade_fills.append(
                    {
                        "trade_id": (
                            f"order:{order_id}:filled:{reported_filled}"
                        ),
                        "time": str(pd.Timestamp.now()),
                        "security": tracked.security,
                        "side": "BID" if tracked.is_buy else "ASK",
                        "amount": fill_quantity,
                        "price": (
                            reported_price
                            if reported_price > 0
                            else tracked.limit_price
                        ),
                        "order_id": order_id,
                    }
                )
            tracked.filled = reported_filled
            status = int(getattr(raw, "order_status", 255) or 255)
            tracked.status = "open" if status in self._OPEN_STATUSES else "closed"
            if tracked.status == "open":
                active_ids.add(order_id)
            else:
                self._local_open_since.pop(order_id, None)
                if (
                    previous_status == "open"
                    and tracked.remaining > 0
                    and getattr(tracked, "_is_futures_close", False)
                    and not getattr(tracked, "_close_failure_counted", False)
                ):
                    key = (tracked.security, tracked.side)
                    self._close_failures[key] = (
                        self._close_failures.get(key, 0) + 1
                    )
                    tracked._close_failure_counted = True

        # A submission can precede its first visibility in the query result.
        # Keep it locally open for a short grace period to prevent duplicates.
        stamp = time.monotonic()
        for order_id, submitted_at in list(self._local_open_since.items()):
            tracked = self.orders.get(order_id)
            if tracked is None or tracked.status != "open":
                self._local_open_since.pop(order_id, None)
                continue
            if order_id not in seen_ids and stamp-submitted_at < 5.0:
                active_ids.add(order_id)
        self._active_order_ids = active_ids

    def on_tick(self, tick: TickSnapshot) -> None:
        self.latest[tick.code] = tick

    def _order_type(self, security: str, side: str, delta: int) -> int:
        if not is_futures_code(security):
            return (
                self.xtconstant.STOCK_BUY
                if delta > 0
                else self.xtconstant.STOCK_SELL
            )
        if side == "short":
            if delta >= 0:
                return self.xtconstant.FUTURE_OPEN_SHORT
            failures = self._close_failures.get((security, side), 0)
            if failures % 2:
                self.logger.warn(
                    "QMT_CLOSE_FALLBACK security=%s side=short "
                    "type=HISTORY failures=%d",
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
                "QMT_CLOSE_FALLBACK security=%s side=long "
                "type=HISTORY failures=%d",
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
        # _make_order receives the target through order_target; order() passes
        # signed quantity and is handled by the compatibility layer separately.
        raise RuntimeError("internal: use _submit_delta")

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
        self.refresh()
        if (
            self._last_positions_success <= 0
            or time.monotonic()-self._last_positions_success > 5.0
        ):
            self.logger.error(
                "QMT_ORDER_BLOCKED_STALE_POSITIONS security=%s delta=%d",
                security,
                delta,
            )
            return None
        qmt_code = jq_to_qmt(security)
        account = self._account(security)
        is_close = is_futures_code(security) and (
            (side == "short" and delta < 0)
            or (side == "long" and delta < 0)
        )
        order_type = self._order_type(security, side, delta)
        order_id = None
        last_error: Exception | None = None
        for attempt in range(2):
            try:
                order_id = self.trader.order_stock(
                    account,
                    qmt_code,
                    order_type,
                    abs(int(delta)),
                    self.xtconstant.FIX_PRICE,
                    float(limit),
                    "159981_market_making",
                    "159981_mm",
                )
            except Exception as exc:
                last_error = exc
                order_id = None
            if order_id is not None and int(order_id) >= 0:
                break
            if not is_close or attempt == 1:
                break
            key = (security, side)
            self._close_failures[key] = self._close_failures.get(key, 0) + 1
            order_type = self._order_type(security, side, delta)
        if order_id is None or int(order_id) < 0:
            suffix = (
                f" error={last_error}"
                if last_error is not None
                else f" order_id={order_id}"
            )
            self.logger.error(
                "QMT_ORDER_REJECTED security=%s delta=%d type=%s%s",
                security,
                delta,
                order_type,
                suffix,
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
        order._is_futures_close = is_close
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
            "QMT_LIVE_ORDER %s %s qty=%d limit=%.6f type=%s id=%s",
            security,
            "BUY" if delta > 0 else "SELL",
            abs(int(delta)),
            limit,
            order_type,
            order_id,
        )
        return order

    def order(
        self,
        security: str,
        amount: int,
        style: LimitOrderStyle,
        pindex: int = 0,
    ) -> JQOrder | None:
        return self._submit_delta(
            security,
            int(amount),
            limit=style.limit_price,
            pindex=pindex,
            side="short" if is_futures_code(security) and amount < 0 else "long",
        )

    def order_target(
        self,
        security: str,
        target: int,
        style: LimitOrderStyle,
        side: str = "long",
        pindex: int = 1,
    ) -> JQOrder | None:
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

    def cancel_order(self, order: JQOrder) -> None:
        result = self.trader.cancel_order_stock(
            self._account(order.security),
            int(order.order_id),
        )
        if result is not None and int(result) < 0:
            raise RuntimeError(
                f"QMT cancel rejected for {order.security}: {result}"
            )
        self.order_events.append(
            {
                "time": str(pd.Timestamp.now()),
                "event": "CANCEL_REQUEST",
                "order_id": order.order_id,
                "security": order.security,
            }
        )

    def get_open_orders(self) -> list[JQOrder]:
        self._refresh_orders()
        return [
            order
            for order_id, order in self.orders.items()
            if order_id in getattr(self, "_active_order_ids", set())
        ]

    def get_trades(self) -> list[dict[str, Any]]:
        accounts = [self.stock_account]
        if self.futures_account is not None:
            accounts.append(self.futures_account)
        rows: list[dict[str, Any]] = []
        complete = True
        for account in accounts:
            try:
                query = getattr(self.trader, "query_stock_trades", None)
                if query is None:
                    raise RuntimeError("query_stock_trades unavailable")
                result = query(account)
                if result is None:
                    raise RuntimeError("query_stock_trades returned None")
            except Exception as exc:
                complete = False
                stamp = time.monotonic()
                if stamp-self._last_trade_error_at >= 5.0:
                    self.logger.error(
                        "QMT_TRADE_QUERY_FAILED account=%s error=%s; "
                        "using order-fill deltas",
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
                        "amount": int(
                            getattr(raw, "traded_volume", 0) or 0
                        ),
                        "price": float(
                            getattr(raw, "traded_price", 0.0) or 0.0
                        ),
                        "order_id": order_id,
                    }
                )
        if complete:
            return rows
        return list(self._fallback_trade_fills)

    def get_orders(self) -> dict[int, JQOrder]:
        self._refresh_orders()
        return dict(self.orders)

    def record(self, now: pd.Timestamp, **kwargs: Any) -> None:
        row = {"time": str(now)}
        for key, value in kwargs.items():
            if isinstance(value, (str, int, float, bool, np.integer, np.floating)):
                row[key] = value
        self.records.append(row)

    def close(self) -> None:
        try:
            self.trader.stop()
        except Exception:
            pass
