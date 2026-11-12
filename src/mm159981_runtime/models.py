"""Shared models used by the JoinQuant-compatible runtime."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from typing import Any

import pandas as pd


def as_timestamp(value: Any) -> pd.Timestamp:
    return pd.Timestamp(value)


@dataclass
class TickSnapshot:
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
        return self.code

    @property
    def symbol(self) -> str:
        return self.code

    @property
    def last_price(self) -> float:
        return self.current

    @property
    def bid1_price(self) -> float:
        return self.b1_p

    @property
    def ask1_price(self) -> float:
        return self.a1_p

    @property
    def bid1_volume(self) -> float:
        return self.b1_v

    @property
    def ask1_volume(self) -> float:
        return self.a1_v


class LimitOrderStyle:
    def __init__(self, price: float):
        self.price = float(price)
        self.limit_price = float(price)


class OrderCost:
    def __init__(self, **kwargs: Any):
        self.__dict__.update(kwargs)


class SubPortfolioConfig:
    def __init__(self, **kwargs: Any):
        self.__dict__.update(kwargs)


class FixedSlippage:
    def __init__(self, value: float):
        self.value = value


@dataclass
class Position:
    total_amount: int = 0
    closeable_amount: int = 0
    avg_cost: float = 0.0


@dataclass
class JQOrder:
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

    @property
    def remaining(self) -> int:
        return max(0, int(self.amount) - int(self.filled))


class SubPortfolio:
    def __init__(self, cash: float, account_type: str):
        self.cash = float(cash)
        self.available_cash = float(cash)
        self.total_value = float(cash)
        self.margin = 0.0
        self.long_positions: dict[str, Position] = {}
        self.short_positions: dict[str, Position] = {}
        self.type = account_type


class Portfolio:
    def __init__(self, broker: Any, starting_cash: float):
        self.broker = broker
        self.starting_cash = float(starting_cash)

    @property
    def total_value(self) -> float:
        return float(self.broker.total_value)

    @property
    def available_cash(self) -> float:
        return float(self.broker.available_cash)


class RuntimeLogger:
    def __init__(self, echo: bool = True):
        self.echo = echo
        self.lines: list[str] = []

    def _emit(self, level: str, message: str) -> None:
        line = "%s - %s - %s" % (
            dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            level,
            message,
        )
        self.lines.append(line)
        if self.echo:
            print(line, flush=True)

    def info(self, message: str, *args: Any) -> None:
        self._emit("INFO", message % args if args else str(message))

    def warn(self, message: str, *args: Any) -> None:
        self._emit("WARNING", message % args if args else str(message))

    def error(self, message: str, *args: Any) -> None:
        self._emit("ERROR", message % args if args else str(message))


@dataclass
class RuntimeRecord:
    time: pd.Timestamp
    values: dict[str, Any] = field(default_factory=dict)
