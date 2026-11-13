"""MiniQMT 行情、交易和策略调度的事件引擎。"""

from __future__ import annotations

import copy
import datetime as dt
import importlib.util
import json
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd

from .brokers import BrokerBase, PaperBroker, XtQuantBroker
from .feeds import QmtFeed
from .models import (
    JQOrder,
    LimitOrderStyle,
    Portfolio,
    RuntimeLogger,
    SubPortfolioConfig,
    TickSnapshot,
)
from .settings import Settings

# 周期性输出 INFO 心跳，便于发现行情静默或事件循环卡死。
HEARTBEAT_SECONDS = 60.0
# 定时回调失败后的重试上限与间隔；超过上限仍失败则明确告警并放弃当日任务。
CALLBACK_MAX_ATTEMPTS = 3
CALLBACK_RETRY_SECONDS = 5.0


def _number(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return float(default)
    return result if np.isfinite(result) else float(default)


def _integer(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return int(default)


def load_strategy_module(
    path: Path,
    params: dict[str, Any] | None = None,
) -> ModuleType:
    """加载策略模块并注入运行时参数。

    Args:
        path: 策略模块文件路径。
        params: 加载前写入策略模块的参数字典。

    Returns:
        已完成导入的策略模块。

    Raises:
        RuntimeError: 无法为策略文件创建加载器时抛出。
    """
    spec = importlib.util.spec_from_file_location("etfmm_strategy", str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载策略文件：{path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    configure = getattr(module, "configure", None)
    if configure is None:
        raise RuntimeError(f"策略文件缺少 configure()：{path}")
    configure(dict(params or {}))
    return module


class RuntimeEngine:
    """在行情源和交易适配器之上执行策略。"""

    def __init__(
        self,
        settings: Settings,
        feed: QmtFeed,
        *,
        live: bool = False,
        monitor_only: bool = False,
        logger: RuntimeLogger | None = None,
        require_pcf: bool = True,
        require_metadata: bool = True,
    ):
        """初始化事件引擎、策略模块和交易适配器。

        Args:
            settings: 完整运行时配置。
            feed: QMT 实时行情源。
            live: 是否启用实盘交易。
            monitor_only: 是否仅监控真实账户并禁止所有下单、撤单操作。
            logger: 可选的共享日志记录器。
            require_pcf: 是否要求 PCF 文件存在。
            require_metadata: 是否要求合约元数据存在。
        """
        if monitor_only and not live:
            raise ValueError("只读账户监控必须连接实盘 QMT 账户")
        settings.validate_files(
            require_pcf=require_pcf,
            require_metadata=require_metadata,
        )
        if live:
            settings.validate_qmt()
        self.settings = settings
        runtime = settings.runtime
        self.logger = logger or RuntimeLogger(echo=runtime.log_enabled)
        if self.logger.path is None:
            self.logger.path = Path(runtime.log_dir) / "strategy_log.txt"
        self.feed = feed
        self.live = bool(live)
        self.monitor_only = bool(monitor_only)
        self.strategy_module = load_strategy_module(
            runtime.strategy_module,
            settings.strategy_params(),
        )
        self.broker: BrokerBase
        if live:
            self.broker = XtQuantBroker(
                qmt_path=str(settings.qmt.path),
                stock_account_id=settings.qmt.stock_account,
                futures_account_id=settings.qmt.futures_account,
                starting_cash=runtime.starting_cash,
                logger=self.logger,
                settings=settings.broker,
            )
        else:
            self.broker = PaperBroker(
                starting_cash=runtime.starting_cash,
                execution_mode=runtime.execution_mode.value,
                logger=self.logger,
                settings=settings.broker,
            )
        self.now = pd.Timestamp.now()
        self.current_day: dt.date | None = None
        self.scheduled: list[tuple[dt.time, Callable[..., Any]]] = []
        self._scheduled_done: set[tuple[str, dt.time]] = set()
        self._ended_days: set[str] = set()
        self._last_tick_monotonic: float | None = None
        self._feed_stalled = False
        # 本轮停滞首次越阈的 monotonic 时刻；恢复或跨时段时清空。
        self._feed_stall_since: float | None = None
        self._last_stall_cancel_attempt: float | None = None
        self._tick_count = 0
        self._last_heartbeat_at: pd.Timestamp | None = None
        self._callback_logged: set[tuple[str, str]] = set()
        self._callback_failures: dict[tuple[str, dt.time], int] = {}
        self._callback_retry_after: dict[tuple[str, dt.time], float] = {}
        self._last_tick_dt: pd.Timestamp | None = None
        self.records: list[dict[str, Any]] = []
        self.started_at = dt.datetime.now().astimezone()
        self.run_start_equity: float | None = None
        self.finished_at: dt.datetime | None = None
        self.status = "starting"
        self.stop_reason: str | None = None
        self.error_message: str | None = None
        self._dashboard_lock = threading.Lock()
        self._dashboard_cache: dict[str, Any] = {}
        self._last_dashboard_publish = 0.0
        self.context = SimpleNamespace(
            current_dt=self.now.to_pydatetime(),
            previous_date=None,
            run_params=SimpleNamespace(frequency="tick"),
            portfolio=None,
            subportfolios=[],
        )
        self.context.portfolio = Portfolio(self.broker, runtime.starting_cash)
        self._build_strategy()
        self._log_runtime_start()
        self._publish_dashboard(force=True)

    def _log_runtime_start(self) -> None:
        self.logger.info(
            "RUNTIME_START 运行启动 runtime=%s strategy=%s version=%s capital=%.2f "
            "execution_mode=%s output_dir=%s log_file=%s",
            "qmt_live" if self.live else "paper",
            Path(self.settings.runtime.strategy_module).name,
            getattr(self.strategy_module, "CODE_VERSION", "-"),
            self.settings.runtime.starting_cash,
            "live" if self.live else self.settings.runtime.execution_mode.value,
            self.settings.runtime.output_dir,
            self.logger.path or "-",
        )
        if self.live and self.monitor_only:
            self.logger.warn(
                "RUNTIME_ACCOUNT_MONITOR 实盘账户只读监控已启用 "
                "qmt_path=%s stock_account=%s；禁止下单与撤单。",
                self.settings.qmt.path,
                self.settings.qmt.stock_account,
            )
        elif self.live:
            self.logger.warn(
                "RUNTIME_LIVE_ARMED 实盘模式已启用 qmt_path=%s "
                "stock_account=%s futures_account=%s；将提交真实委托。",
                self.settings.qmt.path,
                self.settings.qmt.stock_account,
                self.settings.qmt.futures_account or "-",
            )

    def mark_error(self, error: BaseException | str) -> None:
        """记录导致运行终止的错误。

        Args:
            error: 异常对象或错误文本。
        """
        self.error_message = str(error) or type(error).__name__
        if isinstance(error, KeyboardInterrupt):
            self.logger.warn("RUNTIME_INTERRUPTED 用户中断运行 | 处理=关闭运行连接")
        elif isinstance(error, BaseException):
            self.logger.exception(
                "RUNTIME_FAILED 运行异常终止 | 处理=关闭运行连接", error=error
            )
        else:
            self.logger.error(
                "RUNTIME_FAILED 运行异常终止 | 原因=%s", self.error_message
            )
        self.finished_at = dt.datetime.now().astimezone()
        self._set_status("error")

    def _set_status(self, status: str, reason: str | None = None) -> None:
        self.status = str(status)
        if reason is not None:
            self.stop_reason = str(reason)
        if self.status in {"stopped", "error"} and self.finished_at is None:
            self.finished_at = dt.datetime.now().astimezone()
        self._publish_dashboard(force=True)

    def dashboard_snapshot(self) -> dict[str, Any]:
        """返回供本地监控服务读取的快照副本。

        Returns:
            与内部缓存隔离的监控快照。
        """
        with self._dashboard_lock:
            snapshot = copy.deepcopy(self._dashboard_cache)
        if snapshot:
            return snapshot
        return self._build_dashboard_snapshot()

    def _publish_dashboard(self, *, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._last_dashboard_publish < 0.25:
            return
        self._last_dashboard_publish = now
        try:
            snapshot = self._build_dashboard_snapshot()
        except Exception as exc:
            self.logger.error(
                "DASHBOARD_SNAPSHOT_FAILED 监控快照生成失败 error=%s",
                exc,
            )
            return
        with self._dashboard_lock:
            self._dashboard_cache = snapshot

    def _build_dashboard_snapshot(self) -> dict[str, Any]:
        settings = self.settings
        dashboard = settings.dashboard
        strategy_g = getattr(self.strategy, "state", None)
        strategy_cfg = getattr(self.strategy_module, "CFG", {}) or {}
        code = str(strategy_cfg.get("etf") or settings.strategy.etf)
        starting_cash = _number(settings.runtime.starting_cash, 1.0)
        equity = _number(getattr(self.broker, "total_value", 0.0), starting_cash)
        if equity <= 0:
            equity = starting_cash
        run_start_equity = _number(self.run_start_equity, starting_cash)
        if run_start_equity <= 0:
            run_start_equity = starting_cash
        day_start = _number(getattr(strategy_g, "day_start", 0.0), equity)
        if day_start <= 0:
            day_start = equity
        available_cash = _number(
            getattr(self.broker, "available_cash", 0.0),
            0.0,
        )

        raw_latest = getattr(strategy_g, "latest", None)
        latest: dict[str, Any] = raw_latest if isinstance(raw_latest, dict) else {}
        tick = self.feed.latest.get(code)
        bid = _number(latest.get("bid"), getattr(tick, "b1_p", 0.0))
        ask = _number(latest.get("ask"), getattr(tick, "a1_p", 0.0))
        last = _number(latest.get("last"), getattr(tick, "current", 0.0))
        mid = (bid + ask) / 2.0 if bid > 0 and ask >= bid else last
        if last <= 0:
            last = mid
        spread = max(0.0, ask - bid) if bid > 0 and ask > 0 else 0.0
        spread_bps = spread / mid * 10_000.0 if mid > 0 else 0.0

        stock_portfolio = next(
            (
                portfolio
                for portfolio in getattr(self.broker, "subportfolios", [])
                if getattr(portfolio, "type", "") == "stock"
            ),
            None,
        )
        position = None
        if stock_portfolio is not None:
            position = getattr(stock_portfolio, "long_positions", {}).get(code)
        position_amount = _integer(getattr(position, "total_amount", 0))
        closeable_amount = _integer(getattr(position, "closeable_amount", 0))
        avg_cost = _number(getattr(position, "avg_cost", 0.0))
        market_price = mid or last or avg_cost
        market_value = max(0.0, position_amount * market_price)
        unrealized_pnl = (
            (market_price - avg_cost) * position_amount
            if avg_cost > 0 and market_price > 0
            else 0.0
        )
        max_inventory = _number(
            strategy_cfg.get("max_inventory_notional"),
            settings.strategy.max_inventory_notional,
        )
        inventory_utilization = (
            market_value / max_inventory if max_inventory > 0 else 0.0
        )

        raw_adverse = getattr(strategy_g, "adverse_state", None)
        adverse: dict[str, Any] = raw_adverse if isinstance(raw_adverse, dict) else {}
        risk = {
            "day_stop": bool(getattr(strategy_g, "day_stop", False)),
            "forced_exit": bool(getattr(strategy_g, "forced_exit", False)),
            "exit_reason": str(getattr(strategy_g, "exit_reason", "") or ""),
            "feed_stalled": bool(
                getattr(strategy_g, "runtime_feed_stalled", False) or self._feed_stalled
            ),
            "order_query_unknown": bool(
                getattr(strategy_g, "order_query_unknown", False)
            ),
            "position_stop": bool(getattr(strategy_g, "position_stop_active", False)),
            "buy_pause": bool(adverse.get("buy_pause", False)),
            "sell_pause": bool(adverse.get("sell_pause", False)),
            "buy_markout_bps": _number(adverse.get("buy_markout_bps", 0.0)),
            "sell_markout_bps": _number(adverse.get("sell_markout_bps", 0.0)),
        }

        if self.live:
            open_order_source = list(getattr(strategy_g, "last_open_orders", []) or [])
        else:
            open_order_source = [
                order
                for order in getattr(self.broker, "orders", {}).values()
                if getattr(order, "status", "") == "open"
            ]
        open_orders = [self._dashboard_order(order) for order in open_order_source[:10]]

        fill_source = list(getattr(self.broker, "fills", []) or [])
        if not fill_source:
            fill_source = list(getattr(self.broker, "_fallback_trade_fills", []) or [])
        fills = [self._dashboard_row(row) for row in fill_source[-10:]]
        order_events = [
            self._dashboard_row(row)
            for row in list(getattr(self.broker, "order_events", []) or [])[-12:]
        ]

        history_limit = int(dashboard.history_points)
        series: list[dict[str, Any]] = []
        for row in self.records[-history_limit:]:
            row_equity = _number(
                row.get("equity", row.get("ending_equity", 0.0)),
                0.0,
            )
            row_day_pnl = _number(row.get("day_pnl"), 0.0)
            if row_equity <= 0 and row_day_pnl:
                row_equity = day_start + row_day_pnl
            if row_equity <= 0:
                continue
            point_day_pnl = row_day_pnl if "day_pnl" in row else row_equity - day_start
            series.append(
                {
                    "time": str(row.get("time", "")),
                    "equity": row_equity,
                    "day_pnl": point_day_pnl,
                    "total_pnl": row_equity - run_start_equity,
                    "mid": _number(row.get("mid"), 0.0),
                    "inventory_value": _number(
                        row.get("inventory_value"),
                        0.0,
                    ),
                }
            )
        current_point = {
            "time": self.now.isoformat(),
            "equity": equity,
            "day_pnl": equity - day_start,
            "total_pnl": equity - run_start_equity,
            "mid": mid,
            "inventory_value": market_value,
        }
        if not series or series[-1]["time"] != current_point["time"]:
            series.append(current_point)
        series = series[-history_limit:]

        peak_equity = max([day_start, *[point["equity"] for point in series]])
        max_drawdown = min(
            0.0,
            min(
                point["equity"] / peak_equity - 1.0
                for point in series
                if peak_equity > 0
            ),
        )
        trend_bps = 0.0
        for row in reversed(self.records):
            if "trend_bps" in row:
                trend_bps = _number(row["trend_bps"])
                break

        raw_events = self.logger.snapshot(limit=dashboard.recent_events)
        events = []
        for line in raw_events:
            parts = line.split(" - ", 2)
            if len(parts) == 3:
                events.append(
                    {
                        "time": parts[0],
                        "level": parts[1],
                        "message": parts[2],
                    }
                )
            else:
                events.append({"time": "", "level": "INFO", "message": line})

        return {
            "status": self.status,
            "stop_reason": self.stop_reason,
            "error_message": self.error_message,
            "runtime": (
                "qmt_live" if self.live else settings.runtime.execution_mode.value
            ),
            "mode": "live" if self.live else "paper",
            "strategy_version": getattr(self.strategy_module, "CODE_VERSION", "-"),
            "started_at": self.started_at.isoformat(),
            "finished_at": (
                self.finished_at.isoformat() if self.finished_at is not None else None
            ),
            "updated_at": dt.datetime.now().astimezone().isoformat(),
            "market_time": self.now.isoformat(),
            "pnl": {
                "day": equity - day_start,
                "day_pct": equity / day_start - 1.0 if day_start > 0 else 0.0,
                "total": equity - run_start_equity,
                "total_pct": (
                    equity / run_start_equity - 1.0 if run_start_equity > 0 else 0.0
                ),
                "max_drawdown": max_drawdown,
            },
            "account": {
                "starting_cash": starting_cash,
                "run_start_equity": run_start_equity,
                "day_start_equity": day_start,
                "equity": equity,
                "available_cash": available_cash,
                "cash": _number(getattr(stock_portfolio, "cash", 0.0)),
            },
            "position": {
                "code": code,
                "amount": position_amount,
                "closeable": closeable_amount,
                "avg_cost": avg_cost,
                "market_price": market_price,
                "market_value": market_value,
                "unrealized_pnl": unrealized_pnl,
                "unrealized_pct": (
                    market_price / avg_cost - 1.0
                    if avg_cost > 0 and market_price > 0
                    else 0.0
                ),
                "max_inventory_notional": max_inventory,
                "inventory_utilization": inventory_utilization,
            },
            "market": {
                "code": code,
                "bid": bid,
                "ask": ask,
                "last": last,
                "mid": mid,
                "spread": spread,
                "spread_bps": spread_bps,
                "fair": _number(getattr(strategy_g, "fair", 0.0)),
                "trend_bps": trend_bps,
                "high_limit": _number(
                    latest.get("high_limit"),
                    getattr(tick, "high_limit", 0.0),
                ),
                "low_limit": _number(
                    latest.get("low_limit"),
                    getattr(tick, "low_limit", 0.0),
                ),
                "paused": bool(latest.get("paused", getattr(tick, "paused", False))),
                "tick_time": (tick.dt.isoformat() if tick is not None else None),
            },
            "risk": risk,
            "open_orders": open_orders,
            "fills": fills,
            "order_events": order_events,
            "events": events,
            "series": series,
            "counters": {
                "ticks": self._tick_count,
                "records": len(self.records),
                "fills": len(fill_source),
                "open_orders": len(open_order_source),
            },
        }

    @staticmethod
    def _dashboard_order(order: Any) -> dict[str, Any]:
        remaining = getattr(order, "remaining", None)
        if remaining is None:
            remaining = max(
                0,
                _integer(getattr(order, "amount", 0))
                - _integer(getattr(order, "filled", 0)),
            )
        return {
            "order_id": str(getattr(order, "order_id", "")),
            "security": str(getattr(order, "security", "")),
            "side": "BUY" if bool(getattr(order, "is_buy", False)) else "SELL",
            "amount": _integer(getattr(order, "amount", 0)),
            "filled": _integer(getattr(order, "filled", 0)),
            "remaining": _integer(remaining),
            "limit": _number(getattr(order, "limit_price", 0.0)),
            "status": str(getattr(order, "status", "")),
            "time": str(getattr(order, "entrust_time", "")),
        }

    @staticmethod
    def _dashboard_row(row: Any) -> dict[str, Any]:
        if not isinstance(row, dict):
            return {"value": str(row)}
        return {
            str(key): value
            for key, value in row.items()
            if isinstance(value, (str, int, float, bool, type(None)))
        }

    def _set_now(self, value: Any) -> pd.Timestamp:
        self.now = pd.Timestamp(value)
        self.context.current_dt = self.now.to_pydatetime()
        self.broker.refresh(self.now)
        return self.now

    def _build_strategy(self) -> None:
        """用显式网关构造策略实例，不做模块级全局注入。"""
        gateway = SimpleNamespace(
            log=self.logger,
            order=self.order,
            cancel_order=self.cancel_order,
            run_daily=self.run_daily,
            subscribe=self.subscribe,
            get_open_orders=self.get_open_orders,
            get_orders=self.get_orders,
            get_trades=self.get_trades,
            record=self.record,
            set_subportfolios=self._set_subportfolios,
        )
        strategy_class = getattr(self.strategy_module, "NoHedgeStrategy", None)
        if strategy_class is None:
            raise RuntimeError(
                f"策略文件缺少 NoHedgeStrategy 类：{self.settings.runtime.strategy_module}"
            )
        self.strategy = strategy_class(self.context, gateway)

    def _set_subportfolios(self, configs: list[SubPortfolioConfig]) -> None:
        self.broker.set_subportfolios(configs)
        self.context.subportfolios = self.broker.subportfolios
        for item in configs:
            self.logger.info(
                "RUNTIME_SUBPORTFOLIO 配置子账户 type=%s cash=%.2f",
                getattr(item, "type", "-"),
                float(getattr(item, "cash", 0.0)),
            )

    def run_daily(self, callback: Callable[..., Any], **kwargs: Any) -> None:
        """注册每日定时回调。

        Args:
            callback: 到点执行的回调函数。
            **kwargs: 包含 ``time`` 字段的调度参数。
        """
        raw = kwargs.get("time")
        if raw is None:
            return
        parts = str(raw).split(":")
        self.scheduled.append((dt.time(int(parts[0]), int(parts[1])), callback))
        self.scheduled.sort(key=lambda item: item[0])

    def subscribe(self, code: str, period: str = "tick") -> None:
        """订阅指定证券的行情。

        Args:
            code: 证券代码。
            period: 行情周期，本策略仅支持 ``tick``。

        Raises:
            ValueError: 请求非 Tick 周期时抛出。
        """
        if str(period) != "tick":
            raise ValueError("159981 策略仅支持 Tick 行情订阅")
        self.logger.info("RUNTIME_SUBSCRIBE 订阅行情 code=%s period=%s", code, period)
        self.feed.subscribe([str(code)])

    def read_file(self, name: str) -> bytes:
        """读取策略允许访问的扩展数据文件。

        Args:
            name: 扩展数据文件名。

        Returns:
            文件二进制内容。

        Raises:
            FileNotFoundError: 文件名未注册或文件不存在时抛出。
        """
        paths = {
            "159981_pcf.csv": self.settings.runtime.pcf_path,
            "159981_contract_metadata.csv": self.settings.runtime.metadata_path,
        }
        try:
            path = paths[str(name)]
        except KeyError as exc:
            raise FileNotFoundError(f"未配置扩展数据文件：{name}") from exc
        return Path(path).read_bytes()

    def get_extras(
        self,
        field_name: str,
        codes: list[str],
        start_date: Any = None,
        end_date: Any = None,
        df: bool = True,
    ) -> pd.DataFrame:
        """读取期货结算价扩展数据。

        Args:
            field_name: 扩展字段名。
            codes: 证券代码列表。
            start_date: 结算日期。
            end_date: 未使用的结束日期。
            df: 是否返回 DataFrame。

        Returns:
            以结算日期为索引的 DataFrame。

        Raises:
            ValueError: 请求不支持的扩展字段时抛出。
        """
        if field_name != "futures_sett_price":
            raise ValueError(f"不支持读取扩展数据字段：{field_name}")
        previous = pd.Timestamp(start_date).date()
        values = self.feed.settlement(list(codes), previous)
        return pd.DataFrame([values], index=[pd.Timestamp(previous)])

    def get_current_tick(self, code: str) -> TickSnapshot | None:
        """返回指定证券的最新 Tick 快照。"""
        return self.feed.latest.get(str(code))

    def get_current_data(self) -> dict[str, SimpleNamespace]:
        """返回最新行情映射。"""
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
        """返回当前未完成订单。"""
        return self.broker.get_open_orders()

    def get_orders(self) -> dict[int, JQOrder]:
        """返回运行期订单映射。"""
        return self.broker.get_orders()

    def get_trades(self) -> list[dict[str, Any]]:
        """返回运行期成交记录。"""
        return self.broker.get_trades()

    def cancel_order(self, order: JQOrder) -> None:
        """撤销指定订单。

        Args:
            order: 待撤销订单。
        """
        if self.monitor_only:
            self.logger.error(
                "ACCOUNT_MONITOR_ORDER_BLOCKED 只读监控模式禁止撤单 order_id=%s",
                getattr(order, "order_id", ""),
            )
            return
        self.broker.cancel_order(order)

    def order(
        self,
        security: str,
        amount: int,
        style: LimitOrderStyle,
        pindex: int = 0,
    ) -> JQOrder | None:
        """按带方向的数量提交订单。

        Args:
            security: 证券代码。
            amount: 正数表示买入，负数表示卖出。
            style: 委托价格参数。
            pindex: 子账户索引。

        Returns:
            已提交订单；未提交时返回 ``None``。
        """
        if self.monitor_only:
            self.logger.error(
                "ACCOUNT_MONITOR_ORDER_BLOCKED 只读监控模式禁止下单 "
                "security=%s amount=%d",
                security,
                amount,
            )
            return None
        return self.broker.order(security, amount, style, pindex=pindex)

    def order_target(
        self,
        security: str,
        target: int,
        style: LimitOrderStyle,
        side: str = "long",
        pindex: int = 0,
    ) -> JQOrder | None:
        """将账户持仓调整到目标数量。

        Args:
            security: 证券代码。
            target: 目标持仓数量。
            style: 委托价格参数。
            side: 持仓方向。
            pindex: 子账户索引。

        Returns:
            已提交订单；无需交易时返回 ``None``。
        """
        if self.monitor_only:
            self.logger.error(
                "ACCOUNT_MONITOR_ORDER_BLOCKED 只读监控模式禁止调仓 "
                "security=%s target=%d",
                security,
                target,
            )
            return None
        return self.broker.order_target(
            security,
            target,
            style,
            side=side,
            pindex=pindex,
        )

    def record(self, **kwargs: Any) -> None:
        """记录一组策略时序数据。

        Args:
            **kwargs: 待写入结果文件的字段。
        """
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
        if self.current_day is not None and day < self.current_day:
            # 过期 Tick（盘前 get_full_tick 昨日快照、断线重连补发）不允许
            # 把交易日状态机拉回昨日，否则会补跑昨日回调并真实撤单。
            self.logger.warn(
                "STALE_TICK_DAY_SKIPPED 忽略过期 Tick 日期 tick_date=%s "
                "current_day=%s；交易日不允许回退。",
                day,
                self.current_day,
            )
            return
        self.current_day = day
        previous = self.feed.previous_trading_date(day)
        self.context.previous_date = previous
        self._set_now(pd.Timestamp.combine(day, self.settings.runtime.day_start))
        if self.run_start_equity is None:
            candidate = _number(getattr(self.broker, "total_value", 0.0), 0.0)
            if candidate > 0:
                self.run_start_equity = candidate
        self.logger.info(
            "RUNTIME_DAY_START 交易日开始 date=%s previous=%s mode=%s equity=%.2f "
            "available_cash=%.2f",
            day,
            previous,
            "live" if self.live else self.settings.runtime.execution_mode.value,
            float(self.broker.total_value),
            float(self.broker.available_cash),
        )
        self.strategy.before_trading_start()

    def _run_due_callbacks(self, now: pd.Timestamp) -> None:
        original = now
        caught_up = 0
        for scheduled_time, callback in sorted(
            self.scheduled, key=lambda item: item[0]
        ):
            key = (now.strftime("%Y%m%d"), scheduled_time)
            if scheduled_time > now.time() or key in self._scheduled_done:
                continue
            if time.monotonic() < self._callback_retry_after.get(key, 0.0):
                continue
            callback_time = pd.Timestamp.combine(now.date(), scheduled_time)
            lag = max(0.0, (now - callback_time).total_seconds())
            name = getattr(callback, "__name__", type(callback).__name__)
            logged_key = (now.strftime("%Y%m%d"), name)
            try:
                self._set_now(callback_time)
                if lag > HEARTBEAT_SECONDS:
                    caught_up += 1
                elif logged_key not in self._callback_logged:
                    self._callback_logged.add(logged_key)
                    self.logger.info(
                        "RUNTIME_CALLBACK 执行定时回调 name=%s scheduled=%s lag=%.0fs",
                        name,
                        scheduled_time.strftime("%H:%M"),
                        lag,
                    )
                callback()
            except Exception as exc:
                attempts = self._callback_failures.get(key, 0) + 1
                self._callback_failures[key] = attempts
                exc.add_note(
                    f"定时回调={name} 计划时间={callback_time} 第{attempts}次失败"
                )
                if attempts >= CALLBACK_MAX_ATTEMPTS:
                    # 放弃本日该任务必须显式告警：跳过 14:45 清仓回调
                    # 会直接留下持仓，不能静默跳过。
                    self._scheduled_done.add(key)
                    self._callback_retry_after.pop(key, None)
                    self.logger.error(
                        "RUNTIME_CALLBACK_ABANDONED 定时回调连续失败已放弃 "
                        "name=%s schedule=%s attempts=%d；请人工核对持仓与委托。",
                        name,
                        scheduled_time.strftime("%H:%M"),
                        attempts,
                    )
                else:
                    self._callback_retry_after[key] = (
                        time.monotonic() + CALLBACK_RETRY_SECONDS
                    )
                    self.logger.error(
                        "RUNTIME_CALLBACK_RETRY 定时回调失败，%.0fs 后重试 "
                        "name=%s schedule=%s attempts=%d",
                        CALLBACK_RETRY_SECONDS,
                        name,
                        scheduled_time.strftime("%H:%M"),
                        attempts,
                    )
                raise
            else:
                self._scheduled_done.add(key)
                self._callback_failures.pop(key, None)
                self._callback_retry_after.pop(key, None)
            finally:
                self._set_now(original)
        if caught_up:
            self.logger.warn(
                "RUNTIME_CALLBACK_CATCHUP 补跑错过的回调 date=%s count=%d；"
                "已在交易时段首个 Tick 执行。",
                now.strftime("%Y-%m-%d"),
                caught_up,
            )

    def _accept_tick(self, tick: TickSnapshot) -> bool:
        """判断 Tick 是否可进入处理流程。

        过期或倒序的 Tick 会把交易日状态与风控状态拉回旧时间：断线补发、
        盘前昨日快照、行情积压都会触发。这里在入口直接丢弃，不依赖
        ``_day_start`` 的日期检查。

        Args:
            tick: 待处理的 Tick。

        Returns:
            可处理返回 True，丢弃返回 False。
        """
        tick_day = tick.dt.date()
        if self.current_day is not None and tick_day < self.current_day:
            self.logger.warn(
                "STALE_TICK_DISCARDED 丢弃过期交易日 Tick code=%s tick_time=%s "
                "current_day=%s",
                tick.code,
                tick.dt,
                self.current_day,
            )
            return False
        if self._last_tick_dt is not None and tick.dt < self._last_tick_dt:
            self.logger.warn(
                "OUT_OF_ORDER_TICK_DISCARDED 丢弃倒序 Tick code=%s tick_time=%s "
                "last_tick=%s",
                tick.code,
                tick.dt,
                self._last_tick_dt,
            )
            return False
        if self.live:
            wall = (
                pd.Timestamp.now(tz=tick.dt.tzinfo)
                if tick.dt.tzinfo is not None
                else pd.Timestamp.now()
            )
            lag = (wall - tick.dt).total_seconds()
            limit = self.settings.runtime.tick_max_lag_seconds
            if lag > limit:
                self.logger.warn(
                    "STALE_TICK_LAG_DISCARDED 丢弃滞后 Tick code=%s tick_time=%s "
                    "lag=%.1fs max=%.1fs",
                    tick.code,
                    tick.dt,
                    lag,
                    limit,
                )
                return False
        self._last_tick_dt = tick.dt
        return True

    def _process_tick(self, tick: TickSnapshot) -> None:
        if not self._accept_tick(tick):
            return
        if self._feed_stalled:
            stalled_for = (
                time.monotonic() - self._feed_stall_since
                if self._feed_stall_since is not None
                else 0.0
            )
            self.logger.warn(
                "FEED_WATCHDOG_RECOVERED 行情已恢复 code=%s tick=%s 停滞时长=%.1fs；"
                "解除报价暂停。",
                tick.code,
                tick.dt,
                stalled_for,
            )
            self._feed_stalled = False
            self._feed_stall_since = None
            self._last_stall_cancel_attempt = None
        self._last_tick_monotonic = time.monotonic()
        self._day_start(tick.dt.date())
        self._set_now(tick.dt)
        self.feed.remember(tick)
        self.broker.on_tick(tick)
        self.broker.refresh(tick.dt)
        self._run_due_callbacks(tick.dt)
        self.strategy.handle_tick(tick)
        self._maybe_log_heartbeat(tick)

    def _maybe_log_heartbeat(self, tick: TickSnapshot) -> None:
        self._tick_count += 1
        if (
            self._last_heartbeat_at is not None
            and (tick.dt - self._last_heartbeat_at).total_seconds() < HEARTBEAT_SECONDS
        ):
            return
        self._last_heartbeat_at = tick.dt
        self.logger.info(
            "RUNTIME_TICK_HEARTBEAT Tick 心跳 ticks=%d code=%s last=%.4f "
            "bid=%.4f ask=%.4f etf_qty=%d equity=%.2f",
            self._tick_count,
            tick.code,
            tick.current,
            tick.b1_p,
            tick.a1_p,
            self._position_amount(tick.code),
            float(self.broker.total_value),
        )

    def _position_amount(self, code: str) -> int:
        amount = 0
        for portfolio in self.broker.subportfolios:
            position = portfolio.long_positions.get(code)
            if position is not None:
                amount += int(position.total_amount)
        return amount

    def _check_feed_watchdog(self, now: pd.Timestamp) -> None:
        if not self.live:
            return
        if not self.settings.runtime.in_session(now.time()):
            self._last_tick_monotonic = time.monotonic()
            self._feed_stall_since = None
            return
        if self._last_tick_monotonic is None:
            self._last_tick_monotonic = time.monotonic()
            return
        check_at = time.monotonic()
        gap = check_at - self._last_tick_monotonic
        if gap < self.settings.runtime.feed_stall_seconds:
            return
        # 第一级：首次越阈即暂停报价并报警，但不撤单。
        # ETF 快照稀疏造成的短抖动只应让策略停手观察，不该动正常挂单。
        if not self._feed_stalled:
            self._feed_stalled = True
            self._feed_stall_since = check_at
            self._pause_for_feed_stall()
            self._raise_feed_stall_alert(gap, now)
            return
        if self._feed_stall_since is None:
            self._feed_stall_since = check_at
            return
        # 第二级：持续停滞达到阈值，才认定真的断线并撤销全部委托。
        sustained = check_at - self._feed_stall_since
        if sustained < self.settings.runtime.feed_stall_cancel_after_seconds:
            return
        last_attempt = self._last_stall_cancel_attempt
        retry_seconds = self.settings.runtime.feed_stall_cancel_retry_seconds
        if last_attempt is not None and check_at - last_attempt < retry_seconds:
            return
        self._last_stall_cancel_attempt = check_at
        try:
            for order in list(self.broker.get_open_orders()):
                try:
                    self.broker.cancel_order(order)
                except Exception as exc:
                    self.logger.error(
                        "FEED_WATCHDOG_CANCEL_FAILED 看门狗撤单失败 "
                        "order_id=%s error=%s",
                        order.order_id,
                        exc,
                    )
        except Exception as exc:
            self.logger.error(
                "FEED_WATCHDOG_ORDER_QUERY_FAILED 看门狗查询委托失败 error=%s",
                exc,
            )
        strategy_g = getattr(self.strategy, "state", None)
        if strategy_g is not None:
            # 已撤销委托：行情恢复后需要先确认无残留挂单再恢复报价。
            strategy_g.feed_stall_cancelled = True

    def _pause_for_feed_stall(self) -> None:
        """暂停策略报价，但保留行情处理与风险退出逻辑。"""
        strategy_g = getattr(self.strategy, "state", None)
        if strategy_g is not None:
            strategy_g.runtime_feed_stalled = True
            strategy_g.feed_quote_paused = True

    def _raise_feed_stall_alert(self, gap: float, now: pd.Timestamp) -> None:
        """输出停滞告警，要求人工接管确认行情与委托状态。

        Args:
            gap: 距上一笔合格 Tick 的真实间隔秒数。
            now: 告警时刻。
        """
        threshold = self.settings.runtime.feed_stall_seconds
        cancel_after = self.settings.runtime.feed_stall_cancel_after_seconds
        self.logger.error(
            "FEED_STALL_MANUAL_TAKEOVER 行情停滞 gap=%.1fs 已超过阈值 %.1fs；"
            "已暂停报价，未撤单。请人工确认行情连接与账户委托。"
            "若持续 %.0fs 将自动撤销全部委托。",
            gap,
            threshold,
            cancel_after,
        )
        line = (
            f"[{now.strftime('%Y-%m-%d %H:%M:%S')}] FEED_STALL gap={gap:.1f}s "
            f"threshold={threshold:.1f}s cancel_after={cancel_after:.0f}s "
            f"action=PAUSE_QUOTE_NO_CANCEL takeover=MANUAL\n"
        )
        for target in (self.settings.runtime.log_dir, self.settings.runtime.output_dir):
            if target is None:
                continue
            try:
                target.mkdir(parents=True, exist_ok=True)
                with (target / "feed_alert.log").open("a", encoding="utf-8") as handle:
                    handle.write(line)
            except OSError:
                continue
        try:
            import winsound

            winsound.MessageBeep(winsound.MB_ICONHAND)
        except Exception:
            pass

    def _finish_day(self, day: str) -> None:
        if day in self._ended_days:
            return
        self._ended_days.add(day)
        close_time = pd.Timestamp.combine(
            pd.Timestamp(day).date(),
            self.settings.runtime.day_close,
        )
        self._set_now(close_time)
        self._run_due_callbacks(close_time)
        self.strategy.after_trading_end()
        self.logger.info(
            "RUNTIME_DAY_END 交易日结束 date=%s equity=%.2f fills=%d",
            day,
            float(self.broker.total_value),
            len(getattr(self.broker, "fills", [])),
        )
        self._publish_dashboard(force=True)

    def run_account_monitor(
        self,
        *,
        max_seconds: float | None = None,
        stop_at: dt.time | None = None,
    ) -> dict[str, Any]:
        """只读刷新真实 QMT 账户和监控页面，不执行策略交易。

        Args:
            max_seconds: 最长监控秒数；``None`` 表示持续运行。
            stop_at: 可选的本机停止时间。

        Returns:
            监控停止时的摘要。
        """
        if not self.live or not self.monitor_only:
            raise ValueError("只读监控需要以 monitor_only 模式连接实盘账户")

        self.logger.info(
            "RUNTIME_ACCOUNT_MONITOR_START 实盘账户只读监控开始 account=%s",
            self.settings.qmt.stock_account,
        )
        self.strategy.initialize()
        now = pd.Timestamp.now()
        self._day_start(now.date())
        self._set_now(now)
        self._set_status("running", "monitoring")

        started = now
        last_order_refresh = 0.0
        last_trade_refresh = 0.0
        stop_reason = "monitor_stopped"
        strategy_g = self.strategy.state
        code = str(getattr(self.strategy_module, "CFG", {}).get("etf", ""))

        try:
            while True:
                now = pd.Timestamp.now()
                self._set_now(now)
                tick = self.feed.poll(
                    timeout=self.settings.runtime.poll_timeout_seconds
                )
                if tick is not None:
                    self._tick_count += 1
                    self.feed.remember(tick)
                    self.broker.on_tick(tick)

                stamp = time.monotonic()
                if stamp - last_order_refresh >= 0.5:
                    last_order_refresh = stamp
                    try:
                        if isinstance(self.broker, XtQuantBroker):
                            self.broker.refresh(now, force=True)
                        else:
                            self.broker.refresh(now)
                        strategy_g.last_open_orders = list(
                            self.broker.get_open_orders()
                        )
                    except Exception as exc:
                        self.logger.error(
                            "ACCOUNT_MONITOR_ORDER_REFRESH_FAILED "
                            "真实账户委托刷新失败 error=%s",
                            exc,
                        )

                if stamp - last_trade_refresh >= 1.0:
                    last_trade_refresh = stamp
                    try:
                        trades = self.broker.get_trades()
                        self.broker.fills = [
                            row
                            for row in trades
                            if str(row.get("security", "")).upper() == code.upper()
                        ]
                    except Exception as exc:
                        self.logger.error(
                            "ACCOUNT_MONITOR_TRADE_REFRESH_FAILED "
                            "真实账户成交刷新失败 error=%s",
                            exc,
                        )

                self._publish_dashboard(force=True)
                now = pd.Timestamp.now()
                if (
                    max_seconds is not None
                    and (now - started).total_seconds() >= max_seconds
                ):
                    stop_reason = "max_seconds"
                    break
                if stop_at is not None and now.time() >= stop_at:
                    stop_reason = "stop_at"
                    break
        except KeyboardInterrupt:
            stop_reason = "interrupt"
        finally:
            self._set_status("stopped", stop_reason)

        self.logger.info(
            "RUNTIME_ACCOUNT_MONITOR_STOP 实盘账户只读监控停止 reason=%s equity=%.2f",
            stop_reason,
            float(self.broker.total_value),
        )
        return {
            "runtime": "qmt_account_monitor",
            "status": self.status,
            "stop_reason": stop_reason,
            "account": self.settings.qmt.stock_account,
            "equity": float(self.broker.total_value),
            "available_cash": float(self.broker.available_cash),
        }

    def run_live(
        self,
        *,
        max_seconds: float | None = None,
        stop_at: dt.time | None = None,
    ) -> dict[str, Any]:
        """运行 QMT 行情驱动的实时循环。

        Args:
            max_seconds: 最长运行秒数。
            stop_at: 本地停止时间。

        Returns:
            实时运行结果摘要。
        """
        self._set_status("running")
        self.logger.info(
            "RUNTIME_LIVE_START 实时运行开始 stop_at=%s max_seconds=%s",
            stop_at or "-",
            max_seconds if max_seconds is not None else "-",
        )
        self.strategy.initialize()
        self._publish_dashboard(force=True)
        started = pd.Timestamp.now()
        self._last_tick_monotonic = time.monotonic()
        stop_reason = "unknown"
        tick_errors = 0
        last_tick_error: tuple[str, type[Exception], str] | None = None
        while True:
            now = pd.Timestamp.now()
            # 单个 Tick 处理异常不能终止整个实盘循环：策略或券商适配层
            # 的任何一次未捕获异常都会让进程在收盘前静默退出，之后既无
            # 买单也无卖单。这里隔离异常、记录 traceback 并继续运行。
            phase = "切换交易日"
            tick = None
            try:
                self._day_start(now.date())
                phase = "刷新账户快照"
                self._set_now(now)
                phase = "执行定时回调"
                self._run_due_callbacks(now)
                phase = "读取行情队列"
                tick = self.feed.poll(
                    timeout=self.settings.runtime.poll_timeout_seconds
                )
                if tick is not None:
                    phase = "处理 Tick 与策略决策"
                    self._process_tick(tick)
            except Exception as exc:
                tick_errors += 1
                self.error_message = repr(exc)
                signature = (phase, type(exc), str(exc))
                if signature != last_tick_error or tick_errors % 20 == 0:
                    self.logger.exception(
                        "RUNTIME_TICK_FAILED 实时循环本轮失败 | 阶段=%s | "
                        "累计异常=%d | 标的=%s | 行情时间=%s | 处理=主循环继续",
                        phase,
                        tick_errors,
                        tick.code if tick is not None else "-",
                        tick.dt if tick is not None else "-",
                        error=exc,
                    )
                last_tick_error = signature
            now = pd.Timestamp.now()
            try:
                self._check_feed_watchdog(now)
            except Exception as exc:
                self.logger.exception(
                    "RUNTIME_WATCHDOG_FAILED 行情看门狗检查失败 | 处理=主循环继续",
                    error=exc,
                )
            try:
                self._publish_dashboard()
            except Exception as exc:
                self.logger.exception(
                    "RUNTIME_DASHBOARD_FAILED 发布监控快照失败 | 处理=主循环继续",
                    error=exc,
                )
            if stop_at is not None and now.time() >= stop_at:
                stop_reason = "stop_at"
                break
            if (
                max_seconds is not None
                and (now - started).total_seconds() >= max_seconds
            ):
                stop_reason = "max_seconds"
                break
            if now.time() >= self.settings.runtime.hard_stop:
                stop_reason = "market_close"
                break
        self.logger.info(
            "RUNTIME_LIVE_STOP 实时运行停止 reason=%s elapsed=%.1fs ticks=%d",
            stop_reason,
            (pd.Timestamp.now() - started).total_seconds(),
            self._tick_count,
        )
        self._finish_day(pd.Timestamp.now().strftime("%Y%m%d"))
        result = self.write_results()
        self._set_status("stopped", stop_reason)
        return result

    def write_results(self) -> dict[str, Any]:
        """将成交、订单、记录、持仓和摘要写入输出目录。

        Returns:
            本次运行的结果摘要。
        """
        self.broker.refresh(self.now)
        runtime = self.settings.runtime
        output = Path(runtime.output_dir or runtime.log_dir)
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
            "runtime": "qmt_live"
            if self.live
            else self.settings.runtime.execution_mode.value,
            "strategy_version": getattr(
                self.strategy_module,
                "CODE_VERSION",
                "159981_MODEL_V3_EXECUTION_MICROSTRUCTURE_R3",
            ),
            "starting_cash": self.settings.runtime.starting_cash,
            "ending_value": float(self.broker.total_value),
            "total_return": float(
                self.broker.total_value / self.settings.runtime.starting_cash - 1.0
            ),
            "fill_count": len(getattr(self.broker, "fills", [])),
            "positions": positions,
            "output_dir": str(output),
        }
        self.logger.info(
            "RUNTIME_RESULT 运行结果 runtime=%s ending_value=%.2f total_return=%.4f%% "
            "fills=%d positions=%d output_dir=%s",
            summary["runtime"],
            summary["ending_value"],
            float(summary["total_return"]) * 100.0,
            summary["fill_count"],
            len(positions),
            output,
        )
        log_path = Path(self.logger.path) if self.logger.path is not None else None
        if log_path is None:
            log_path = Path(self.settings.runtime.log_dir) / "strategy_log.txt"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text(
                "\n".join(self.logger.snapshot()),
                encoding="utf-8",
            )
        (output / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return summary

    def close(self) -> None:
        """关闭行情源、交易适配器和日志文件。"""
        if self.status not in {"stopped", "error"}:
            self._set_status("stopped", "closed")
        self.feed.close()
        self.broker.close()
        self.logger.info("RUNTIME_STOP 运行结束")
        self.logger.close()
