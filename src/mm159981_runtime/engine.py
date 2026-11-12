"""JoinQuant-compatible event engine used by local replay and QMT."""

from __future__ import annotations

import datetime as dt
import importlib.util
import json
import sys
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, Callable

import numpy as np
import pandas as pd

from .brokers import BrokerBase, PaperBroker, XtQuantBroker
from .config import RuntimeConfig
from .feeds import QmtFeed, ReplayFeed
from .models import (
    FixedSlippage,
    JQOrder,
    LimitOrderStyle,
    OrderCost,
    Portfolio,
    RuntimeLogger,
    SubPortfolioConfig,
    TickSnapshot,
)


def load_strategy_module(path: Path) -> ModuleType:
    jqdata = ModuleType("jqdata")
    sys.modules["jqdata"] = jqdata
    spec = importlib.util.spec_from_file_location("mm159981_strategy", str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load strategy: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class RuntimeEngine:
    """Execute the unchanged strategy against a data feed and broker."""

    def __init__(
        self,
        config: RuntimeConfig,
        feed: ReplayFeed | QmtFeed,
        *,
        live: bool = False,
        logger: RuntimeLogger | None = None,
    ):
        config.validate()
        self.config = config
        self.logger = logger or RuntimeLogger(echo=config.log_enabled)
        self.feed = feed
        self.live = bool(live)
        self.strategy = load_strategy_module(config.strategy_path)
        self.broker: BrokerBase
        if live:
            self.broker = XtQuantBroker(
                qmt_path=config.qmt_path,
                stock_account_id=config.stock_account_id,
                futures_account_id=config.futures_account_id,
                starting_cash=config.starting_cash,
                logger=self.logger,
            )
        else:
            self.broker = PaperBroker(
                starting_cash=config.starting_cash,
                execution_mode=config.execution_mode,
                logger=self.logger,
            )
        self.now = pd.Timestamp.now()
        self.current_day: dt.date | None = None
        self.scheduled: list[tuple[dt.time, Callable[..., Any]]] = []
        self._scheduled_done: set[tuple[str, dt.time]] = set()
        self._ended_days: set[str] = set()
        self._last_tick_monotonic: float | None = None
        self._feed_stalled = False
        self._last_stall_cancel_attempt: float | None = None
        self.records: list[dict[str, Any]] = []
        self.options: dict[str, Any] = {}
        self.context = SimpleNamespace(
            current_dt=self.now.to_pydatetime(),
            previous_date=None,
            run_params=SimpleNamespace(frequency="tick"),
            portfolio=None,
            subportfolios=[],
        )
        self.context.portfolio = Portfolio(self.broker, config.starting_cash)
        self._bind_strategy_globals()

    def _set_now(self, value: Any) -> pd.Timestamp:
        self.now = pd.Timestamp(value)
        self.context.current_dt = self.now.to_pydatetime()
        self.broker.refresh(self.now)
        return self.now

    def _bind_strategy_globals(self) -> None:
        strategy = self.strategy
        strategy.g = SimpleNamespace()
        strategy.log = self.logger
        strategy.set_benchmark = lambda *args, **kwargs: None
        strategy.set_option = self._set_option
        strategy.set_subportfolios = self._set_subportfolios
        strategy.OrderCost = OrderCost
        strategy.SubPortfolioConfig = SubPortfolioConfig
        strategy.FixedSlippage = FixedSlippage
        strategy.LimitOrderStyle = LimitOrderStyle
        strategy.set_order_cost = lambda *args, **kwargs: None
        strategy.set_slippage = lambda *args, **kwargs: None
        strategy.run_daily = self.run_daily
        strategy.subscribe = self.subscribe
        strategy.read_file = self.read_file
        strategy.get_extras = self.get_extras
        strategy.get_security_info = self.feed.instrument_info
        strategy.get_current_tick = self.get_current_tick
        strategy.get_current_data = self.get_current_data
        strategy.get_open_orders = self.get_open_orders
        strategy.get_orders = self.get_orders
        strategy.get_trades = self.get_trades
        strategy.cancel_order = self.cancel_order
        strategy.order = self.order
        strategy.order_target = self.order_target
        strategy.record = self.record

    def _set_option(self, key: str, value: Any) -> None:
        self.options[str(key)] = value

    def _set_subportfolios(self, configs: list[SubPortfolioConfig]) -> None:
        self.broker.set_subportfolios(configs)
        self.context.subportfolios = self.broker.subportfolios

    def run_daily(self, callback: Callable[..., Any], **kwargs: Any) -> None:
        raw = kwargs.get("time")
        if raw is None:
            return
        parts = str(raw).split(":")
        self.scheduled.append((dt.time(int(parts[0]), int(parts[1])), callback))
        self.scheduled.sort(key=lambda item: item[0])

    def subscribe(self, code: str, period: str = "tick") -> None:
        if str(period) != "tick":
            raise ValueError("the 159981 strategy requires tick subscriptions")
        self.feed.subscribe([str(code)])

    def read_file(self, name: str) -> bytes:
        paths = {
            "159981_pcf.csv": self.config.pcf_path,
            "159981_contract_metadata.csv": self.config.metadata_path,
        }
        try:
            path = paths[str(name)]
        except KeyError as exc:
            raise FileNotFoundError(name) from exc
        return Path(path).read_bytes()

    def get_extras(
        self,
        field_name: str,
        codes: list[str],
        start_date: Any = None,
        end_date: Any = None,
        df: bool = True,
    ) -> pd.DataFrame:
        if field_name != "futures_sett_price":
            raise ValueError(field_name)
        previous = pd.Timestamp(start_date).date()
        values = self.feed.settlement(list(codes), previous)
        return pd.DataFrame([values], index=[pd.Timestamp(previous)])

    def get_current_tick(self, code: str) -> TickSnapshot | None:
        return self.feed.latest.get(str(code))

    def get_current_data(self) -> dict[str, SimpleNamespace]:
        return {
            code: SimpleNamespace(
                last_price=tick.current,
                high_limit=tick.high_limit,
                low_limit=tick.low_limit,
                paused=tick.paused,
            )
            for code, tick in self.feed.latest.items()
        }

    def get_open_orders(self) -> list[JQOrder]:
        return self.broker.get_open_orders()

    def get_orders(self) -> dict[int, JQOrder]:
        return self.broker.get_orders()

    def get_trades(self) -> list[dict[str, Any]]:
        return self.broker.get_trades()

    def cancel_order(self, order: JQOrder) -> None:
        self.broker.cancel_order(order)

    def order(
        self,
        security: str,
        amount: int,
        style: LimitOrderStyle,
        pindex: int = 0,
    ) -> JQOrder | None:
        return self.broker.order(security, amount, style, pindex=pindex)

    def order_target(
        self,
        security: str,
        target: int,
        style: LimitOrderStyle,
        side: str = "long",
        pindex: int = 0,
    ) -> JQOrder | None:
        return self.broker.order_target(
            security,
            target,
            style,
            side=side,
            pindex=pindex,
        )

    def record(self, **kwargs: Any) -> None:
        row: dict[str, Any] = {"time": str(self.now)}
        for key, value in kwargs.items():
            if isinstance(
                value,
                (str, int, float, bool, np.integer, np.floating),
            ):
                row[key] = value
        self.records.append(row)
        if hasattr(self.broker, "record"):
            self.broker.record(self.now, **kwargs)

    def _day_start(self, day: dt.date) -> None:
        if self.current_day == day:
            return
        self.current_day = day
        previous = self.feed.previous_trading_date(day)
        self.context.previous_date = previous
        self._set_now(pd.Timestamp.combine(day, dt.time(9, 0)))
        self.strategy.before_trading_start(self.context)
        self.logger.info(
            "RUNTIME_DAY_START date=%s previous=%s mode=%s",
            day,
            previous,
            "live" if self.live else self.config.execution_mode,
        )

    def _run_due_callbacks(self, now: pd.Timestamp) -> None:
        original = now
        for scheduled_time, callback in sorted(
            self.scheduled, key=lambda item: item[0]
        ):
            key = (now.strftime("%Y%m%d"), scheduled_time)
            if scheduled_time > now.time() or key in self._scheduled_done:
                continue
            self._scheduled_done.add(key)
            callback_time = pd.Timestamp.combine(now.date(), scheduled_time)
            self._set_now(callback_time)
            callback(self.context)
            self._set_now(original)

    def _process_tick(self, tick: TickSnapshot) -> None:
        if self._feed_stalled:
            self.logger.warn(
                "FEED_WATCHDOG_RECOVERED code=%s tick=%s",
                tick.code,
                tick.dt,
            )
            self._feed_stalled = False
            self._last_stall_cancel_attempt = None
        self._last_tick_monotonic = time.monotonic()
        self._day_start(tick.dt.date())
        self._set_now(tick.dt)
        self.feed.remember(tick)
        self.broker.on_tick(tick)
        self.broker.refresh(tick.dt)
        self._run_due_callbacks(tick.dt)
        self.strategy.handle_tick(self.context, tick)

    def _check_feed_watchdog(self, now: pd.Timestamp) -> None:
        if not self.live:
            return
        in_session = (
            dt.time(9, 15) <= now.time() < dt.time(11, 30)
            or dt.time(13, 0) <= now.time() < dt.time(15, 0)
        )
        if not in_session:
            self._last_tick_monotonic = time.monotonic()
            return
        if self._last_tick_monotonic is None:
            self._last_tick_monotonic = time.monotonic()
            return
        gap = time.monotonic()-self._last_tick_monotonic
        if gap < self.config.feed_stall_seconds:
            return
        if not self._feed_stalled:
            self._feed_stalled = True
            self.logger.error(
                "FEED_WATCHDOG_STALL gap=%.1fs; cancelling all open orders "
                "and suspending new risk",
                gap,
            )
        attempt_at = time.monotonic()
        last_attempt = getattr(
            self,
            "_last_stall_cancel_attempt",
            None,
        )
        if (
            last_attempt is not None
            and attempt_at-last_attempt
            < getattr(self.config, "feed_stall_cancel_retry_seconds", 1.0)
        ):
            return
        self._last_stall_cancel_attempt = attempt_at
        try:
            for order in list(self.broker.get_open_orders()):
                try:
                    self.broker.cancel_order(order)
                except Exception as exc:
                    self.logger.error(
                        "FEED_WATCHDOG_CANCEL_FAILED order_id=%s error=%s",
                        order.order_id,
                        exc,
                    )
        except Exception as exc:
            self.logger.error("FEED_WATCHDOG_ORDER_QUERY_FAILED error=%s", exc)
        strategy_g = getattr(self.strategy, "g", None)
        if strategy_g is not None:
            strategy_g.runtime_feed_stalled = True

    def _finish_day(self, day: str) -> None:
        if day in self._ended_days:
            return
        self._ended_days.add(day)
        close_time = pd.Timestamp.combine(pd.Timestamp(day).date(), dt.time(15, 30))
        self._set_now(close_time)
        self._run_due_callbacks(close_time)
        self.strategy.after_trading_end(self.context)
        self.logger.info("RUNTIME_DAY_END date=%s", day)

    def run_replay(self) -> dict[str, Any]:
        self.strategy.initialize(self.context)
        current_day = None
        for tick in self.feed.events():
            if current_day is not None and tick.dt.date() != current_day:
                self._finish_day(pd.Timestamp(current_day).strftime("%Y%m%d"))
            current_day = tick.dt.date()
            self._process_tick(tick)
        if current_day is not None:
            self._finish_day(pd.Timestamp(current_day).strftime("%Y%m%d"))
        return self.write_results()

    def run_live(
        self,
        *,
        max_seconds: float | None = None,
        stop_at: dt.time | None = None,
    ) -> dict[str, Any]:
        self.strategy.initialize(self.context)
        started = pd.Timestamp.now()
        self._last_tick_monotonic = time.monotonic()
        while True:
            now = pd.Timestamp.now()
            self._day_start(now.date())
            self._set_now(now)
            self._run_due_callbacks(now)
            tick = self.feed.poll(timeout=0.2)
            if tick is not None:
                self._process_tick(tick)
            now = pd.Timestamp.now()
            self._check_feed_watchdog(now)
            if stop_at is not None and now.time() >= stop_at:
                break
            if (
                max_seconds is not None
                and (now - started).total_seconds() >= max_seconds
            ):
                break
            if now.time() >= dt.time(15, 31):
                break
        self._finish_day(pd.Timestamp.now().strftime("%Y%m%d"))
        return self.write_results()

    def write_results(self) -> dict[str, Any]:
        self.broker.refresh(self.now)
        output = Path(self.config.output_dir)
        output.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(getattr(self.broker, "fills", [])).to_csv(
            output / "fills.csv", index=False, encoding="utf-8-sig"
        )
        pd.DataFrame(getattr(self.broker, "order_events", [])).to_csv(
            output / "orders.csv", index=False, encoding="utf-8-sig"
        )
        pd.DataFrame(self.records).to_csv(
            output / "records.csv", index=False, encoding="utf-8-sig"
        )
        (output / "strategy_log.txt").write_text(
            "\n".join(self.logger.lines), encoding="utf-8"
        )
        positions = {}
        for portfolio in self.broker.subportfolios:
            for side, values in (
                ("long", portfolio.long_positions),
                ("short", portfolio.short_positions),
            ):
                for code, position in values.items():
                    positions[f"{portfolio.type}:{side}:{code}"] = {
                        "amount": position.total_amount,
                        "closeable": position.closeable_amount,
                        "avg_cost": position.avg_cost,
                    }
        summary = {
            "runtime": "qmt_live" if self.live else self.config.execution_mode,
            "strategy_version": getattr(
                self.strategy, "CODE_VERSION",
                "159981_MODEL_V3_EXECUTION_MICROSTRUCTURE_R3"
            ),
            "starting_cash": self.config.starting_cash,
            "ending_value": float(self.broker.total_value),
            "total_return": float(
                self.broker.total_value / self.config.starting_cash - 1.0
            ),
            "fill_count": len(getattr(self.broker, "fills", [])),
            "positions": positions,
            "output_dir": str(output),
        }
        (output / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return summary

    def close(self) -> None:
        self.feed.close()
        self.broker.close()
