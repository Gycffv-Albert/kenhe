"""运行时共享数据模型和日志工具。"""

from __future__ import annotations

import contextlib
import datetime as dt
import math
import sys
import threading
import traceback
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import FrameType
from typing import Any, Protocol, TextIO

import numpy as np
import pandas as pd


def as_timestamp(value: Any) -> pd.Timestamp:
    """将任意时间值转换为 pandas 时间戳。

    Args:
        value: 可被 pandas 识别的时间值。

    Returns:
        标准化后的 pandas 时间戳。
    """
    return pd.Timestamp(value)


BOOK_LEVELS = 5

# 每档按（买价、买量、卖价、卖量）排列。
type BookLevel = tuple[float, float, float, float]


def quote_value(value: Any, index: int = 0) -> float:
    """读取行情标量或指定盘口档位，缺失或非有限数值按零处理。"""
    try:
        if isinstance(value, (list, tuple, np.ndarray)):
            value = value[index]
        elif index:
            return 0.0
        number = float(value)
    except (IndexError, OverflowError, TypeError, ValueError):
        return 0.0
    return number if math.isfinite(number) else 0.0


def qmt_book(row: dict[str, Any]) -> tuple[BookLevel, ...]:
    """从 QMT 快照提取买卖五档的价格和挂量。"""
    bids, bid_sizes = row.get("bidPrice"), row.get("bidVol")
    asks, ask_sizes = row.get("askPrice"), row.get("askVol")
    return tuple(
        (
            quote_value(bids, index),
            quote_value(bid_sizes, index),
            quote_value(asks, index),
            quote_value(ask_sizes, index),
        )
        for index in range(BOOK_LEVELS)
    )


@dataclass
class TickSnapshot:
    """单次 Tick 行情快照。"""

    code: str
    dt: pd.Timestamp
    current: float
    b1_p: float
    a1_p: float
    b1_v: float
    a1_v: float
    high_limit: float
    low_limit: float
    paused: bool = False
    source_volume: float = 0.0
    source_pvolume: float = 0.0
    depth: tuple[BookLevel, ...] = ()  # 二至五档，第一档使用上面的字段。

    def micro_price(
        self,
        levels: int = BOOK_LEVELS,
        weights: Sequence[float] | None = None,
    ) -> float:
        """按同档对侧挂量加权，汇总有效的买卖盘口。

        Args:
            levels: 参与加权的档数；1 表示只用买一/卖一，退回单档口径。
            weights: 各档权重，按有效档归一；给出时忽略 ``levels``，
                用各档买卖价均值加权，用于拟合得到的多档权重。
        """
        best_bid, best_ask = self.b1_p, self.a1_p
        if not (0 < best_bid <= best_ask < math.inf):
            return max(0.0, quote_value(best_bid), quote_value(best_ask))

        if weights:
            weighted_price = 0.0
            total_weight = 0.0
            for index, weight in enumerate(weights):
                if weight <= 0:
                    continue
                if index == 0:
                    bid, ask = best_bid, best_ask
                elif index - 1 < len(self.depth):
                    bid, _, ask, _ = self.depth[index - 1]
                else:
                    break
                if not (0 < bid <= ask < math.inf):
                    continue
                weighted_price += weight * (bid + ask) / 2.0
                total_weight += weight
            if total_weight > 0:
                return weighted_price / total_weight

        depth = max(0, min(int(levels), BOOK_LEVELS) - 1)
        weighted_price = 0.0
        total_volume = 0.0
        for bid, bid_size, ask, ask_size in (
            (best_bid, self.b1_v, best_ask, self.a1_v),
            *self.depth[:depth],
        ):
            if not (0 < bid <= best_bid <= best_ask <= ask < math.inf):
                continue
            bid_size = bid_size if 0 < bid_size < math.inf else 0.0
            ask_size = ask_size if 0 < ask_size < math.inf else 0.0
            weighted_price += bid * ask_size + ask * bid_size
            total_volume += bid_size + ask_size

        if total_volume > 0:
            return weighted_price / total_volume
        return (best_bid + best_ask) / 2.0


@dataclass
class AccountAllocation:
    """运行时账户及其初始资金。"""

    cash: float
    kind: str


@dataclass
class Position:
    """账户持仓快照。"""

    total_amount: int = 0
    sellable_amount: int = 0
    avg_cost: float = 0.0


def strategy_remark(code: str) -> str:
    """本策略写进委托投资备注的标识。"""
    return f"{code.split('.')[0]}_mm"


def is_own_order(order: Order, code: str) -> bool:
    """判断委托是否属于本策略。

    共用账户时，撤单必须同时核对标的和策略归属，否则会把同账户里
    手工交易或其他策略的委托一起撤掉。投资备注为空通常出现在模拟柜台
    或旧版本委托，此时退回按标的判断。
    """
    if order.security != code:
        return False
    remark = (getattr(order, "remark", "") or "").strip()
    if not remark:
        return True
    return remark == strategy_remark(code)


@dataclass
class Order:
    """订单对象。"""

    order_id: int
    security: str
    amount: int
    is_buy: bool
    limit_price: float
    account_index: int
    side: str
    entrust_time: pd.Timestamp
    filled: int = 0
    price: float = 0.0
    status: str = "open"
    cancel_time: pd.Timestamp | None = None
    finish_time: pd.Timestamp | None = None
    queue_ahead: float = 0.0
    account_kind: str = "stock"
    is_futures_close: bool = False
    close_failure_counted: bool = False
    # 券商回报的投资备注，用于把本策略的委托与同账户的其他委托区分开
    remark: str = ""

    @property
    def remaining(self) -> int:
        """返回尚未成交的委托数量。"""
        return max(0, int(self.amount) - int(self.filled))


class AccountState:
    """运行时子账户状态。"""

    def __init__(self, cash: float, account_type: str):
        """初始化子账户。

        Args:
            cash: 初始资金。
            account_type: 账户类型。
        """
        self.cash = float(cash)
        self.available_cash = float(cash)
        self.total_value = float(cash)
        self.margin = 0.0
        self.long_positions: dict[str, Position] = {}
        self.short_positions: dict[str, Position] = {}
        self.kind = account_type


class AccountView(Protocol):
    """组合代理依赖的最小账户接口。"""

    total_value: float
    available_cash: float


class AccountSummary:
    """账户组合代理。"""

    def __init__(self, broker: AccountView, starting_cash: float):
        """绑定底层交易适配器和初始资金。

        Args:
            broker: 提供账户净值和可用资金的交易适配器。
            starting_cash: 初始资金。
        """
        self.broker = broker
        self.starting_cash = float(starting_cash)

    @property
    def total_value(self) -> float:
        """返回账户总权益。"""
        return float(self.broker.total_value)

    @property
    def available_cash(self) -> float:
        """返回账户可用资金。"""
        return float(self.broker.available_cash)


class RuntimeLogger:
    """同时输出到控制台和文件的轻量日志记录器。"""

    def __init__(
        self,
        echo: bool = True,
        path: str | Path | None = None,
    ):
        """初始化日志记录器。

        Args:
            echo: 是否将日志同步输出到控制台。
            path: 日志文件路径；为 ``None`` 时只保留内存记录。
        """
        self.echo = echo
        self.path = Path(path) if path is not None else None
        self.lines: list[str] = []
        self._handle: TextIO | None = None
        self._file_disabled = False
        self._lock = threading.RLock()

    def _write_file(self, line: str) -> None:
        if self.path is None or self._file_disabled:
            return
        try:
            if self._handle is None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                # 追加写入：进程异常退出时已输出的日志不会丢失。
                self._handle = self.path.open("a", encoding="utf-8")
            self._handle.write(line + "\n")
            self._handle.flush()
        except OSError as exc:
            self._file_disabled = True
            self._emit(
                "ERROR",
                f"LOG_FILE_DISABLED 日志文件写入失败 path={self.path} "
                f"原因={exc!r} | 处理=停止写文件，日志继续保留在内存",
                caller=sys._getframe(),
            )

    def _emit(
        self, level: str, message: str, *, caller: FrameType | None = None
    ) -> None:
        with self._lock:
            timestamp = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            if caller is not None:
                summary, newline, details = message.partition("\n")
                source = Path(caller.f_code.co_filename).name
                message = (
                    f"{summary} | 记录位置={source}:{caller.f_lineno} "
                    f"{caller.f_code.co_name}{newline}{details}"
                )
            line = f"{timestamp} - {level} - {message}"
            self.lines.append(line)
            if self.echo:
                print(line, flush=True)
            self._write_file(line)

    def snapshot(self, limit: int | None = None) -> list[str]:
        """返回线程安全的近期日志副本。

        Args:
            limit: 最多返回的日志行数；为 ``None`` 时返回全部记录。

        Returns:
            按写入顺序排列的日志文本。
        """
        with self._lock:
            if limit is None:
                return list(self.lines)
            return list(self.lines[-int(limit) :])

    def info(self, message: str, *args: Any) -> None:
        """记录 INFO 级别日志。

        Args:
            message: 支持百分号格式化的日志模板。
            *args: 日志模板参数。
        """
        self._emit("INFO", message % args if args else str(message))

    def warn(self, message: str, *args: Any) -> None:
        """记录 WARNING 级别日志。

        Args:
            message: 支持百分号格式化的日志模板。
            *args: 日志模板参数。
        """
        self._emit(
            "WARNING", message % args if args else str(message), caller=sys._getframe(1)
        )

    def error(self, message: str, *args: Any) -> None:
        """记录 ERROR 级别日志。

        Args:
            message: 支持百分号格式化的日志模板。
            *args: 日志模板参数。
        """
        self._emit(
            "ERROR", message % args if args else str(message), caller=sys._getframe(1)
        )

    def exception(self, message: str, *args: Any, error: BaseException) -> None:
        """在首行记录异常原因和出错位置，随后附上完整异常堆栈。"""
        trace = traceback.TracebackException.from_exception(error)
        cause = " ".join(str(error).splitlines()) or "异常未提供详细说明"
        summary = message % args if args else message
        summary += f" | 异常={type(error).__name__}: {cause}"
        if trace.stack:
            origin = trace.stack[-1]
            summary += f" | 出错位置={Path(origin.filename).name}:{origin.lineno} {origin.name}"
        self._emit(
            "ERROR",
            summary + "\n" + "".join(trace.format()).rstrip(),
            caller=sys._getframe(1),
        )

    def close(self) -> None:
        """关闭日志文件句柄。"""
        with self._lock:
            handle, self._handle = self._handle, None
            if handle is not None:
                with contextlib.suppress(OSError):
                    handle.close()


@dataclass
class RuntimeRecord:
    """策略记录的单行时序数据。"""

    time: pd.Timestamp
    values: dict[str, Any] = field(default_factory=dict)
