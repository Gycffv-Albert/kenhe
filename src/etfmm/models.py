"""JoinQuant 兼容运行时使用的共享数据模型和日志工具。"""

from __future__ import annotations

import contextlib
import datetime as dt
import sys
import threading
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from types import FrameType
from typing import Any, Protocol, TextIO

import pandas as pd


def as_timestamp(value: Any) -> pd.Timestamp:
    """将任意时间值转换为 pandas 时间戳。

    Args:
        value: 可被 pandas 识别的时间值。

    Returns:
        标准化后的 pandas 时间戳。
    """
    return pd.Timestamp(value)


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

    @property
    def security(self) -> str:
        """返回兼容 JoinQuant 的证券代码。"""
        return self.code

    @property
    def symbol(self) -> str:
        """返回兼容 QMT 的证券代码。"""
        return self.code

    @property
    def last_price(self) -> float:
        """返回最新成交价。"""
        return self.current

    @property
    def bid1_price(self) -> float:
        """返回买一价。"""
        return self.b1_p

    @property
    def ask1_price(self) -> float:
        """返回卖一价。"""
        return self.a1_p

    @property
    def bid1_volume(self) -> float:
        """返回买一量。"""
        return self.b1_v

    @property
    def ask1_volume(self) -> float:
        """返回卖一量。"""
        return self.a1_v


class LimitOrderStyle:
    """JoinQuant 风格的限价委托参数。"""

    def __init__(self, price: float):
        """初始化限价委托。

        Args:
            price: 委托限价。
        """
        self.price: float = float(price)
        self.limit_price: float = float(price)


class OrderCost:
    """JoinQuant 订单费用配置容器。"""

    def __init__(self, **kwargs: Any):
        """保存传入的费用字段。

        Args:
            **kwargs: JoinQuant 订单费用字段。
        """
        self.__dict__.update(kwargs)


class SubPortfolioConfig:
    """JoinQuant 子账户初始化配置。"""

    def __init__(self, cash: float, type: str):
        """初始化子账户配置。

        Args:
            cash: 子账户初始资金。
            type: 子账户类型，例如 ``stock`` 或 ``futures``。
        """
        self.cash: float = float(cash)
        self.type: str = str(type)


class FixedSlippage:
    """固定滑点模型。"""

    def __init__(self, value: float):
        """初始化固定滑点。

        Args:
            value: 每次成交使用的固定滑点值。
        """
        self.value = value


@dataclass
class Position:
    """账户持仓快照。"""

    total_amount: int = 0
    closeable_amount: int = 0
    avg_cost: float = 0.0


@dataclass
class JQOrder:
    """兼容 JoinQuant 接口的订单对象。"""

    order_id: int
    security: str
    amount: int
    is_buy: bool
    limit_price: float
    style: LimitOrderStyle
    pindex: int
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

    @property
    def remaining(self) -> int:
        """返回尚未成交的委托数量。"""
        return max(0, int(self.amount) - int(self.filled))


class SubPortfolio:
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
        self.type = account_type


class AccountView(Protocol):
    """组合代理依赖的最小账户接口。"""

    total_value: float
    available_cash: float


class Portfolio:
    """兼容 JoinQuant 的账户组合代理。"""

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
