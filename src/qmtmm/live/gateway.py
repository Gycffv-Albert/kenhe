"""QMT (xtquant) 薄封装：行情、下单、撤单、持仓。

只做三件事：把 xtquant 的返回值整理成朴素类型、把异常翻译成人话、
把账户号和代码格式（``159981`` -> ``159981.SZ``）统一好。
策略逻辑一律不放在这里。
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from threading import Event, Lock, Thread
from typing import Any

__all__ = ["QmtGateway", "QmtError", "TradeFill", "code_with_suffix"]


class QmtError(RuntimeError):
    """QMT 连接或交易调用失败。"""


def code_with_suffix(code: str) -> str:
    """``159981`` -> ``159981.SZ``；已带后缀则原样返回。

    Args:
        code: 六位代码或带后缀代码。

    Returns:
        xtquant 使用的带后缀代码。

    Raises:
        ValueError: 无法判断交易所。
    """
    text = str(code).strip().upper()
    if "." in text:
        return text
    if not text.isdigit() or len(text) != 6:
        raise ValueError(f"无法识别的代码：{code}")
    # 沪市：60 股票、5x ETF/LOF、11 转债；其余（0/3 股票、15/16 ETF、12 转债）为深市
    is_sh = text.startswith(("6", "5", "11"))
    return f"{text}.SH" if is_sh else f"{text}.SZ"


@dataclass
class Position:
    """单只标的的持仓。"""

    code: str
    volume: float
    available: float
    open_price: float
    market_value: float


@dataclass
class OpenOrder:
    """在途委托。"""

    order_id: int
    code: str
    volume: float
    traded: float
    price: float
    status: int
    is_buy: bool | None

    @property
    def terminal(self) -> bool:
        """只有明确的柜台终态才释放同侧挂单的占用。"""
        return self.status in _TERMINAL_STATUSES


@dataclass(frozen=True)
class TradeFill:
    """MiniQMT 的单笔成交回报。"""

    code: str
    order_id: int
    trade_id: str
    is_buy: bool | None
    price: float
    volume: int
    amount: float
    commission: float | None = None
    trade_time: str = ""

    @property
    def key(self) -> tuple[object, ...]:
        """柜台成交号是首选标识，缺号时用原始成交字段匹配。"""
        if self.trade_id:
            return self.order_id, self.trade_id
        return self.order_id, self.trade_time, self.is_buy, self.price, self.volume, self.amount


# 部撤、已撤、已成、废单。未知或未报告的状态可能仍占用委托。
_TERMINAL_STATUSES = frozenset({53, 54, 56, 57})
CHINA_TIME = timezone(timedelta(hours=8))


def _parse_timetag(raw: dict[str, Any]) -> float:
    """读取真实行情时间。缺失时返回 0，由报单方判断行情是否有效。"""
    for tag in (raw.get("time"), raw.get("timetag")):
        text = str(tag or "").strip()
        with suppress(ValueError):
            value = float(text)
            if math.isfinite(value) and 1e9 <= value < 1e13:
                return value / 1000.0 if value >= 1e11 else value
        formats = ("%Y%m%d%H%M%S",) if len(text) == 14 and text.isdigit() else (
            "%Y%m%d %H:%M:%S", "%Y-%m-%d %H:%M:%S",
        )
        for fmt in formats:
            with suppress(ValueError):
                return datetime.strptime(text, fmt).replace(tzinfo=CHINA_TIME).timestamp()
    return 0.0


def _is_buy(row: Any, xtconstant: Any) -> bool | None:
    order_type = getattr(row, "order_type", None)
    if order_type == xtconstant.STOCK_BUY:
        return True
    if order_type == xtconstant.STOCK_SELL:
        return False
    offset = getattr(row, "offset_flag", None)
    return {
        xtconstant.OFFSET_FLAG_OPEN: True,
        xtconstant.OFFSET_FLAG_CLOSE: False,
    }.get(offset)


def _trade_fill(row: Any, xtconstant: Any) -> TradeFill:
    price = float(row.traded_price)
    volume = int(row.traded_volume)
    commission = None
    with suppress(TypeError, ValueError):
        commission = float(getattr(row, "commission", None))
    return TradeFill(
        code=code_with_suffix(row.stock_code),
        order_id=int(row.order_id),
        trade_id=str(row.traded_id or "").strip(),
        is_buy=_is_buy(row, xtconstant),
        price=price,
        volume=volume,
        amount=float(row.traded_amount or price * volume),
        commission=commission if commission is not None and math.isfinite(commission) else None,
        trade_time=str(getattr(row, "traded_time", "")),
    )


class QmtGateway:
    """一个账户、一条行情连接。"""

    def __init__(
        self,
        qmt_path: str,
        account_id: str,
        ip: str = "127.0.0.1",
        port: int = 58610,
    ) -> None:
        """记录连接参数，不发起连接。

        Args:
            qmt_path: MiniQMT 的 ``userdata_mini`` 目录。
            account_id: 资金账号。
            ip: 行情服务地址。
            port: 行情服务端口，默认 58610。
        """
        self.qmt_path = str(qmt_path)
        self.account_id = str(account_id)
        self.ip = ip
        self.port = int(port)
        self.trader: Any = None
        self.account: Any = None
        self.xtconstant: Any = None
        self._connected = False
        self._trade_worker: ThreadPoolExecutor | None = None
        self._quote_lock = Lock()
        self._subscription_lock = Lock()
        self._latest_ticks: dict[str, dict[str, Any]] = {}
        self._tick_ready: dict[str, Event] = {}
        self._quote_subscriptions: dict[str, int] = {}
        self._quote_thread: Thread | None = None
        self._quote_error: BaseException | None = None
        self.tick_timeout = 8.0

    # ------------------------------------------------------------------ 连接

    def connect(
        self,
        timeout: float = 15.0,
        *,
        on_trade: Callable[[TradeFill], None] | None = None,
    ) -> None:
        """连接行情与交易服务。

        Args:
            timeout: 行情连接等待秒数。
            on_trade: 在独立线程处理收到的逐笔成交。

        Raises:
            QmtError: 行情或交易连接失败。
        """
        try:
            from xtquant import xtconstant, xtdata
            from xtquant.xttrader import XtQuantTrader, XtQuantTraderCallback
            from xtquant.xttype import StockAccount
        except ImportError as exc:  # pragma: no cover - 依赖缺失
            raise QmtError(f"未安装 xtquant：{exc}") from exc

        # 行情
        try:
            xtdata.connect(ip=self.ip, port=self.port)
        except Exception as exc:  # noqa: BLE001
            raise QmtError(
                f"行情服务连不上（{self.ip}:{self.port}）：{exc}\n"
                "确认 QMT 已启动且「极简模式/xtquant 服务」已打开"
            ) from exc
        self._quote_error = None
        self._quote_thread = Thread(
            target=self._run_quote_loop,
            name="qmt-quote-receiver",
            daemon=True,
        )
        self._quote_thread.start()

        # 交易
        session = int(time.time() * 1000) % 2_000_000_000
        self.trader = XtQuantTrader(self.qmt_path, session)
        if on_trade is not None:
            account_id = self.account_id
            worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="qmt-fill-log")

            class TradeCallback(XtQuantTraderCallback):
                def on_stock_trade(self, trade: Any) -> None:
                    if str(trade.account_id) == account_id:
                        worker.submit(on_trade, _trade_fill(trade, xtconstant))

            self.trader.register_callback(TradeCallback())
            self._trade_worker = worker

        self.trader.start()
        try:
            code = self.trader.connect()
            if code != 0:
                raise QmtError(
                    f"交易服务连接失败（返回 {code}）。检查 userdata_mini 路径是否正确、QMT 是否已登录"
                )
            self.account = StockAccount(self.account_id, "STOCK")
            if self.trader.subscribe(self.account) != 0:
                raise QmtError(f"账户订阅失败：{self.account_id}")
        except BaseException:
            self.close()
            raise
        self.xtconstant = xtconstant
        self._connected = True

    def close(self) -> None:
        """停止行情订阅和柜台回报，处理完已经收到的成交。"""
        trader, self.trader = self.trader, None
        worker, self._trade_worker = self._trade_worker, None
        self._connected = False
        try:
            from xtquant import xtdata

            with self._quote_lock:
                subscriptions = list(self._quote_subscriptions.items())
                self._quote_subscriptions.clear()
                self._tick_ready.clear()
                self._latest_ticks.clear()
            for _, sequence in subscriptions:
                with suppress(Exception):
                    xtdata.unsubscribe_quote(sequence)
            xtdata.disconnect()
        except ImportError:
            pass
        thread, self._quote_thread = self._quote_thread, None
        if thread is not None:
            with suppress(RuntimeError):
                thread.join(timeout=3.5)
        try:
            if trader is not None:
                trader.stop()
        finally:
            if worker is not None:
                worker.shutdown()

    # ------------------------------------------------------------------ 行情

    def _run_quote_loop(self) -> None:
        """保持 xtdata 回调接收循环运行，直到行情连接关闭。"""
        from xtquant import xtdata

        try:
            xtdata.run()
        except BaseException as exc:  # noqa: BLE001 - 后台线程必须把中断传回读取方
            with self._quote_lock:
                self._quote_error = exc
                ready_events = list(self._tick_ready.values())
            for event in ready_events:
                event.set()

    def _on_tick(self, full: str, datas: Any) -> None:
        """缓存订阅回调中的最新完整 tick 快照。"""
        if not isinstance(datas, dict):
            return
        rows = datas.get(full)
        if not rows:
            return
        raw = rows[-1] if isinstance(rows, (list, tuple)) else rows
        if not isinstance(raw, dict):
            return
        with self._quote_lock:
            self._latest_ticks[full] = dict(raw)
            ready = self._tick_ready.get(full)
            if ready is not None:
                ready.set()

    def _ensure_tick_subscription(self, full: str) -> Event:
        """确保代码已订阅 tick，并返回首个回调的就绪事件。"""
        from xtquant import xtdata

        with self._subscription_lock:
            with self._quote_lock:
                event = self._tick_ready.get(full)
                if event is not None:
                    return event
                event = Event()
                self._tick_ready[full] = event
                if full in self._latest_ticks:
                    event.set()
            try:
                sequence = xtdata.subscribe_quote(
                    full,
                    period="tick",
                    count=0,
                    callback=lambda datas, code=full: self._on_tick(code, datas),
                )
            except Exception as exc:  # noqa: BLE001
                with self._quote_lock:
                    self._tick_ready.pop(full, None)
                raise QmtError(f"{full} tick 订阅失败：{exc}") from exc
            with self._quote_lock:
                self._quote_subscriptions[full] = int(sequence)
            return event

    def tick(self, code: str) -> dict[str, Any]:
        """读取持续订阅得到的最新 tick。

        Args:
            code: 六位代码。

        Returns:
            含 ``last/bid/ask/bid_vol/ask_vol/volume/amount/bid_px/ask_px/bid_sz/ask_sz``。

        Raises:
            QmtError: 订阅失败、回调中断或等待超时。
        """
        full = code_with_suffix(code)
        ready = self._ensure_tick_subscription(full)
        if not ready.wait(self.tick_timeout):
            with self._quote_lock:
                quote_error = self._quote_error
            suffix = f"；行情接收线程：{quote_error}" if quote_error else ""
            raise QmtError(
                f"{full} 订阅 tick 后 {self.tick_timeout:g} 秒内没有收到行情{suffix}"
            )
        with self._quote_lock:
            raw = dict(self._latest_ticks[full]) if full in self._latest_ticks else None
        if not raw:
            raise QmtError(f"{full} tick 回调为空")
        bid_px = [float(x) for x in (raw.get("bidPrice") or [])]
        ask_px = [float(x) for x in (raw.get("askPrice") or [])]
        bid_sz = [float(x) for x in (raw.get("bidVol") or [])]
        ask_sz = [float(x) for x in (raw.get("askVol") or [])]
        return {
            "last": float(raw.get("lastPrice") or 0.0),
            "bid": bid_px[0] if bid_px else 0.0,
            "ask": ask_px[0] if ask_px else 0.0,
            "bid_vol": bid_sz[0] if bid_sz else 0.0,
            "ask_vol": ask_sz[0] if ask_sz else 0.0,
            "volume": float(raw.get("volume") or 0.0),
            "amount": float(raw.get("amount") or 0.0),
            "bid_px": bid_px,
            "ask_px": ask_px,
            "bid_sz": bid_sz,
            "ask_sz": ask_sz,
            "ts": _parse_timetag(raw),
        }

    # ------------------------------------------------------------------ 账户

    def asset(self) -> dict[str, float]:
        """账户资金。"""
        raw = self.trader.query_stock_asset(self.account)
        if raw is None:
            raise QmtError("查询资产返回空")
        return {
            "cash": float(getattr(raw, "cash", 0.0)),
            "frozen": float(getattr(raw, "frozen_cash", 0.0)),
            "market_value": float(getattr(raw, "market_value", 0.0)),
            "total": float(getattr(raw, "total_asset", 0.0)),
        }

    def position(self, code: str, *, require_snapshot: bool = False) -> Position:
        """单只标的持仓；结算时核实空结果是否代表空仓。"""
        full = code_with_suffix(code)
        rows = self.trader.query_stock_positions(self.account)
        if rows is None and require_snapshot and self.asset()["market_value"] != 0:
            raise QmtError("无法确认退出时的持仓")
        for row in rows or []:
            if str(getattr(row, "stock_code", "")) != full:
                continue
            volume = float(getattr(row, "volume", 0.0))
            available = float(getattr(row, "can_use_volume", 0.0))
            return Position(
                code=full,
                volume=volume,
                available=available,
                open_price=float(getattr(row, "open_price", 0.0)),
                market_value=float(getattr(row, "market_value", 0.0)),
            )
        return Position(code=full, volume=0.0, available=0.0, open_price=0.0, market_value=0.0)

    def orders(self, code: str | None = None) -> list[OpenOrder]:
        """读取柜台全量委托，包含用于确认撤单的终态。"""
        full = code_with_suffix(code) if code else None
        rows = self.trader.query_stock_orders(self.account)
        if rows is None:
            raise QmtError("柜台未返回委托快照，无法确认挂单状态")
        return [
            OpenOrder(
                order_id=int(row.order_id),
                code=str(row.stock_code),
                volume=float(row.order_volume),
                traded=float(getattr(row, "traded_volume", 0.0)),
                price=float(row.price),
                status=int(getattr(row, "order_status", 0)),
                is_buy=_is_buy(row, self.xtconstant),
            )
            for row in rows
            if full is None or str(row.stock_code) == full
        ]

    def open_orders(self, code: str | None = None) -> list[OpenOrder]:
        """读取已知未到终态的委托。"""
        return [order for order in self.orders(code) if not order.terminal]

    def trades(self, code: str) -> list[TradeFill]:
        """查询本交易日成交，同时核对空结果是否确实没有成交。"""
        full = code_with_suffix(code)
        rows = self.trader.query_stock_trades(self.account)
        if rows is None:
            if any(order.traded > 0 or order.status in (52, 53, 55, 56)
                   for order in self.orders(code)):
                raise QmtError("柜台未返回成交记录")
            return []
        return [_trade_fill(row, self.xtconstant) for row in rows if str(row.stock_code) == full]

    # ------------------------------------------------------------------ 交易

    def buy(self, code: str, volume: float, price: float, remark: str = "l1mm") -> int:
        """限价买入。

        Args:
            code: 六位代码。
            volume: 股数（ETF 需为 100 的整数倍）。
            price: 委托价。
            remark: 备注，便于在 QMT 里辨认。

        Returns:
            order_id，负数表示失败。
        """
        return self._order(code, volume, price, is_buy=True, remark=remark)

    def sell(self, code: str, volume: float, price: float, remark: str = "l1mm") -> int:
        """限价卖出。"""
        return self._order(code, volume, price, is_buy=False, remark=remark)

    def _order(
        self, code: str, volume: float, price: float, is_buy: bool, remark: str
    ) -> int:
        """下单公共实现。"""
        lots = int(volume)
        if lots <= 0:
            raise QmtError(f"下单量为 0：{code}")
        side = self.xtconstant.STOCK_BUY if is_buy else self.xtconstant.STOCK_SELL
        order_id = self.trader.order_stock(
            self.account,
            code_with_suffix(code),
            side,
            lots,
            self.xtconstant.FIX_PRICE,
            round(float(price), 3),
            "qmtmm",
            remark,
        )
        return int(order_id if order_id is not None else -1)

    def cancel(self, order_id: int) -> bool:
        """撤单，成功返回 True。"""
        try:
            return int(self.trader.cancel_order_stock(self.account, int(order_id))) == 0
        except Exception:  # noqa: BLE001 - 撤单失败不该打断主循环
            return False
