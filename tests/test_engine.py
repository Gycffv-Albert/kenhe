"""QMT 运行引擎离线集成测试。"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable
from pathlib import Path
from types import SimpleNamespace
from typing import cast, override
from unittest.mock import Mock

import pandas as pd
import pytest

from etfmm.brokers import XtQuantBroker
from etfmm.engine import RuntimeEngine
from etfmm.feeds import QmtFeed
from etfmm.models import (
    Order,
    Position,
    RuntimeLogger,
    TickSnapshot,
)
from etfmm.settings import Settings


class StubFeed:
    """提供引擎初始化所需接口的空行情源。"""

    def __init__(self) -> None:
        """初始化空的最新行情映射。"""
        self.latest: dict[str, TickSnapshot] = {}

    def poll(self, timeout: float) -> TickSnapshot | None:
        """模拟实时行情队列暂时没有 Tick。"""
        return None

    def subscribe(self, codes: Iterable[str]) -> None:
        """接受订阅请求但不产生数据。"""

    def remember(self, tick: TickSnapshot) -> None:
        """记录最新 Tick。"""

    def previous_trading_date(self, current: dt.date) -> dt.date:
        """返回当前日期作为前一交易日。"""
        return current

    def close(self) -> None:
        """释放空行情源。"""


def test_qmt_paper_builds_runtime_snapshot(tmp_path: Path) -> None:
    """验证配置、策略加载、模拟运行汇总和监控快照可完整走通。"""
    strategy = Path("src/etfmm/strategy_nohedge.py").resolve()
    settings = Settings.load(
        overrides={
            "runtime": {
                "output_dir": str(tmp_path),
                "log_dir": str(tmp_path),
                "strategy_module": str(strategy),
                "log_enabled": False,
            },
            "dashboard": {"enabled": False},
        }
    )
    engine = RuntimeEngine(
        settings,
        cast(QmtFeed, StubFeed()),
        require_pcf=False,
        require_metadata=False,
    )
    try:
        summary = engine.run_live(max_seconds=0)
        snapshot = engine.dashboard_snapshot()
    finally:
        engine.close()

    assert summary["strategy_version"] == "159981_NO_HEDGE_QMT_V12_UNCAPPED_EXIT"
    assert summary["fill_count"] == 0
    assert summary["ending_value"] == settings.runtime.starting_cash
    assert snapshot["status"] == "stopped"
    assert snapshot["mode"] == "paper"


def test_qmt_code_reaches_orders_positions_and_dashboard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """用假 SDK 验证同一 QMT 代码贯通行情、策略、账户和报单。"""
    code = "159981.SZ"
    now = pd.Timestamp.combine(dt.date.today(), dt.time(10, 0))
    quote = {
        "timetag": str(now),
        "lastPrice": 1.8,
        "bidPrice": [1.799],
        "askPrice": [1.801],
        "bidVol": [1000],
        "askVol": [1000],
    }
    xtdata = Mock(
        subscribe_quote=Mock(return_value=1),
        get_full_tick=Mock(return_value={code: quote}),
        get_instrument_detail=Mock(return_value={}),
        get_trading_dates=Mock(return_value=[]),
    )
    trader = Mock(
        connect=Mock(return_value=0),
        subscribe=Mock(return_value=0),
        query_stock_asset=Mock(
            return_value=SimpleNamespace(
                cash=100_000.0, frozen_cash=0.0, total_asset=100_000.0
            )
        ),
        query_stock_positions=Mock(return_value=[]),
        query_stock_orders=Mock(return_value=[]),
        query_stock_trades=Mock(return_value=[]),
        order_stock=Mock(return_value=41),
    )
    monkeypatch.setattr("etfmm.feeds.xtdata", xtdata)
    monkeypatch.setattr("etfmm.brokers.xttrader.XtQuantTrader", Mock(return_value=trader))

    settings = Settings.load(
        overrides={
            "runtime": {
                "log_dir": str(tmp_path),
                "output_dir": str(tmp_path),
                "log_enabled": False,
            },
            "qmt": {
                "path": str(tmp_path),
                "stock_account": "fake-stock",
                "futures_account": "",
            },
            "dashboard": {"enabled": False},
            "strategy": {"etf": " 159981.sz ", "max_order_notional": 500.0},
        }
    )
    logger = RuntimeLogger(echo=False)
    feed = QmtFeed(logger=logger)
    engine = RuntimeEngine(
        settings, feed, live=True, logger=logger, require_pcf=False, require_metadata=False
    )
    try:
        engine.strategy.start()
        tick = feed.poll()
        assert tick is not None
        assert tick.code == code
        assert xtdata.subscribe_quote.call_args.args == (code,)
        engine._day_start(now.date())
        engine._set_now(now)
        engine.strategy.on_tick(tick)

        trader.order_stock.assert_called_once()
        sent = trader.order_stock.call_args.args
        assert sent[1] == code
        assert sent[3] == 200
        assert engine.broker.orders[41].security == code

        trader.query_stock_positions.return_value = [
            SimpleNamespace(
                stock_code=code, volume=200, can_use_volume=200, open_price=1.799
            )
        ]
        broker = engine.broker
        assert isinstance(broker, XtQuantBroker)
        broker.refresh(force=True)
        engine._publish_dashboard(force=True)
        snapshot = engine.dashboard_snapshot()
        assert snapshot["market"]["code"] == code
        assert snapshot["position"]["amount"] == 200
        assert snapshot["position"]["closeable"] == 200
    finally:
        engine.close()


def test_monitor_only_blocks_order_and_cancel() -> None:
    """Read-only account monitoring must reject every order action."""
    errors: list[str] = []

    def record_error(message: str, *args: object) -> None:
        errors.append(message % args)

    engine = cast(
        RuntimeEngine,
        SimpleNamespace(
            monitor_only=True,
            logger=SimpleNamespace(error=record_error),
        ),
    )
    order = cast(Order, SimpleNamespace(order_id=123))

    assert (
        RuntimeEngine.submit_order(
            engine,
            "159981.SZ",
            100,
            1.0,
        )
        is None
    )
    assert (
        RuntimeEngine.submit_target_position(
            engine,
            "159981.SZ",
            0,
            1.0,
        )
        is None
    )
    RuntimeEngine.cancel_order(engine, order)

    assert len(errors) == 3


def test_runtime_log_identifies_failed_stage_and_source(tmp_path: Path) -> None:
    """行情队列失败时，日志首行足以定位故障，且文件保留完整堆栈。"""

    class FailedFeed(StubFeed):
        @override
        def poll(self, timeout: float) -> TickSnapshot | None:
            raise OSError("行情队列读取失败")

    settings = Settings.load(
        overrides={
            "runtime": {"log_dir": str(tmp_path), "output_dir": str(tmp_path)},
            "dashboard": {"enabled": False},
        }
    )
    log_path = tmp_path / "strategy_log.txt"
    logger = RuntimeLogger(echo=False, path=log_path)
    engine = RuntimeEngine(
        settings,
        cast(QmtFeed, FailedFeed()),
        logger=logger,
        require_pcf=False,
        require_metadata=False,
    )
    try:
        logger.warn("SAMPLE_WARNING 模拟警告")
        engine.run_live(max_seconds=0)
    finally:
        engine.close()

    log_text = log_path.read_text(encoding="utf-8")
    warning = next(line for line in log_text.splitlines() if "SAMPLE_WARNING" in line)
    failure = next(
        line for line in log_text.splitlines() if "RUNTIME_TICK_FAILED" in line
    )
    assert "记录位置=test_engine.py:" in warning
    assert "阶段=读取行情队列" in failure
    assert "异常=OSError: 行情队列读取失败" in failure
    assert "出错位置=test_engine.py:" in failure and " poll" in failure
    assert "处理=主循环继续" in failure
    assert "Traceback (most recent call last):" in log_text
    assert "RUNTIME_LIVE_STOP" in log_text


def _make_engine(tmp_path: Path) -> RuntimeEngine:
    """构造一个不连行情、不写日志的引擎，供异常路径测试使用。"""
    strategy = Path("src/etfmm/strategy_nohedge.py").resolve()
    settings = Settings.load(
        overrides={
            "runtime": {
                "output_dir": str(tmp_path),
                "log_dir": str(tmp_path),
                "strategy_module": str(strategy),
                "log_enabled": False,
            },
            "dashboard": {"enabled": False},
        }
    )
    return RuntimeEngine(
        settings,
        cast(QmtFeed, StubFeed()),
        require_pcf=False,
        require_metadata=False,
    )


def test_scheduled_callback_retries_after_failure(tmp_path: Path) -> None:
    """定时回调失败后必须保留重试，不能先标记完成导致永久跳过。"""
    engine = _make_engine(tmp_path)
    calls: list[int] = []

    def flaky() -> None:
        calls.append(len(calls) + 1)
        if len(calls) == 1:
            raise RuntimeError("账户刷新失败")

    try:
        engine.schedule_daily(flaky, "14:45")
        now = pd.Timestamp("2026-11-13 14:46:00")
        with pytest.raises(RuntimeError):
            engine._run_due_callbacks(now)

        assert calls == [1]
        assert engine._scheduled_done == set()
        # 退避窗口内不重试，避免每个 Tick 反复失败刷日志。
        engine._run_due_callbacks(now)
        assert calls == [1]
        # 回调失败后运行时时间必须恢复，不能停在 14:45。
        assert engine.now == now
        # 退避结束后重试并成功。
        engine._callback_retry_after.clear()
        engine._run_due_callbacks(now)
        assert calls == [1, 2]
        assert engine._scheduled_done
        # 成功后不再重复执行。
        engine._run_due_callbacks(now)
        assert calls == [1, 2]
    finally:
        engine.close()


def test_stale_tick_is_discarded_without_rewinding_day(tmp_path: Path) -> None:
    """昨日 Tick 不得把交易日和风控状态拉回旧时间。"""
    engine = _make_engine(tmp_path)
    try:
        engine.strategy.start()
        engine._day_start(dt.date(2026, 11, 13))
        engine.strategy.state.day_stop = True
        stale = TickSnapshot(
            code="159981.SZ",
            dt=pd.Timestamp("2026-11-12 14:00:00"),
            current=1.0,
            b1_p=0.999,
            a1_p=1.001,
            b1_v=100.0,
            a1_v=100.0,
            high_limit=1.2,
            low_limit=0.8,
        )

        assert engine._accept_tick(stale) is False
        engine._process_tick(stale)

        assert engine.current_day == dt.date(2026, 11, 13)
        assert engine.strategy.state.day_stop is True
    finally:
        engine.close()



def test_risk_stop_resumes_after_cooldown(tmp_path: Path) -> None:
    """冷却到点且已清仓时恢复报价，并把下次冷却时间翻倍。"""
    engine = _make_engine(tmp_path)
    strategy = engine.strategy
    try:
        strategy.start()
        now = dt.datetime(2026, 11, 13, 10, 0, 0)
        strategy.state.day_stop = True
        strategy.state.forced_exit = True
        strategy.state.exit_reason = "daily_loss"
        strategy.state.stop_cooldown_seconds = 300.0

        strategy.state.day_stop_since = now - dt.timedelta(seconds=100)
        assert strategy._maybe_resume_from_stop(now) is True
        assert strategy.state.day_stop is True

        strategy.state.day_stop_since = now - dt.timedelta(seconds=301)
        assert strategy._maybe_resume_from_stop(now) is False
        assert strategy.state.day_stop is False
        assert strategy.state.forced_exit is False
        assert strategy.state.exit_reason is None
        assert strategy.state.stop_resume_count == 1
        assert strategy.state.stop_cooldown_seconds == 600.0
        assert strategy.state.stop_grace_until == now + dt.timedelta(seconds=120)
    finally:
        engine.close()


def test_risk_stop_waits_for_flat_position_and_resume_limit(tmp_path: Path) -> None:
    """仍有持仓时不恢复；恢复次数用尽后保持只减仓。"""
    engine = _make_engine(tmp_path)
    strategy = engine.strategy
    try:
        strategy.start()
        now = dt.datetime(2026, 11, 13, 10, 0, 0)
        engine.broker.accounts[0].long_positions["159981.SZ"] = Position(
            total_amount=100,
            sellable_amount=100,
        )
        strategy.state.day_stop = True
        strategy.state.day_stop_since = now - dt.timedelta(seconds=999)
        strategy.state.stop_cooldown_seconds = 300.0

        assert strategy._maybe_resume_from_stop(now) is True
        assert strategy.state.day_stop is True

        engine.broker.accounts[0].long_positions.clear()
        strategy.state.stop_resume_count = 6
        assert strategy._maybe_resume_from_stop(now) is True
        assert strategy.state.day_stop is True
    finally:
        engine.close()


def test_grace_window_suppresses_immediate_retrigger(tmp_path: Path) -> None:
    """恢复后的宽限期内不得立刻重新触发停止。"""
    engine = _make_engine(tmp_path)
    strategy = engine.strategy
    try:
        strategy.start()
        now = dt.datetime.now()
        strategy.state.day_start = 1e12
        strategy.state.peak_equity = 1e12
        strategy.state.stop_grace_until = now + dt.timedelta(seconds=60)

        assert strategy._risk_stop() is False
        assert strategy.state.day_stop is False

        strategy.state.stop_grace_until = None
        assert strategy._risk_stop() is True
        assert strategy.state.day_stop is True
    finally:
        engine.close()


def test_cancel_failure_order_is_ignored_after_limit(tmp_path: Path) -> None:
    """撤单多次仍无效时忽略该委托，不再重发，也不阻塞后续报价。"""
    engine = _make_engine(tmp_path)
    strategy = engine.strategy
    try:
        strategy.start()
        now = dt.datetime.now()
        order = cast(
            Order,
            SimpleNamespace(
                order_id=1477443585,
                security="159981.SZ",
                is_buy=True,
                amount=2700,
                filled=0,
                remaining=2700,
                limit_price=1.793,
                status="open",
            ),
        )
        cancels: list[int] = []

        def fake_cancel(target: Order) -> None:
            cancels.append(target.order_id)

        def list_orders() -> list[Order]:
            return [order]

        strategy.cancel_order = fake_cancel
        strategy.get_open_orders = list_orders
        strategy.state.latest = {"bid": 1.794, "ask": 1.795, "last": 1.794}
        strategy.state.orders = {
            1477443585: (now - dt.timedelta(seconds=120), 1.793)
        }
        strategy.state.cancel_attempts = {1477443585: (3, now)}
        strategy.state.last_order_query_ok = True

        strategy._quote_side(True, 1.793, 2700, active_orders=[order])

        assert 1477443585 in strategy.state.stuck_orders
        assert cancels == []
        assert strategy._open_orders() == []
        assert len(strategy._open_orders(include_stuck=True)) == 1
    finally:
        engine.close()


def test_cancel_stuck_limit_stops_quoting(tmp_path: Path) -> None:
    """卡单数量达到上限后停止报价，避免账户被塞满无法撤销的委托。"""
    engine = _make_engine(tmp_path)
    strategy = engine.strategy
    try:
        strategy.start()
        now = dt.datetime.now()
        order = cast(
            Order,
            SimpleNamespace(
                order_id=900,
                security="159981.SZ",
                is_buy=True,
                amount=100,
                filled=0,
                remaining=100,
                limit_price=1.793,
                status="open",
            ),
        )
        def noop_cancel(target: Order) -> None:
            return None

        strategy.cancel_order = noop_cancel
        strategy.state.latest = {"bid": 1.794, "ask": 1.795, "last": 1.794}
        strategy.state.orders = {900: (now - dt.timedelta(seconds=120), 1.793)}
        strategy.state.cancel_attempts = {900: (3, now)}
        strategy.state.stuck_orders = {1, 2, 3}
        strategy.state.last_order_query_ok = True

        strategy._quote_side(True, 1.793, 100, active_orders=[order])

        assert 900 not in strategy.state.stuck_orders
    finally:
        engine.close()


def _stall_engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> RuntimeEngine:
    """构造一个处于交易时段、可注入单调时钟的实盘引擎。"""
    engine = _make_engine(tmp_path)
    engine.live = True
    engine.strategy.start()
    engine._last_tick_monotonic = 1000.0
    clock = [1011.0]
    monkeypatch.setattr("etfmm.engine.time.monotonic", lambda: clock[0])
    engine._stall_clock = clock  # type: ignore[attr-defined]
    return engine


def test_feed_stall_pauses_quote_without_cancelling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """越阈一次只暂停报价并告警，不得撤销已有委托。"""
    engine = _stall_engine(tmp_path, monkeypatch)
    cancelled: list[int] = []
    orders = [
        cast(Order, SimpleNamespace(order_id=1, security="159981.SZ")),
    ]
    engine.broker.get_open_orders = lambda: list(orders)  # type: ignore[method-assign]
    engine.broker.cancel_order = lambda order: cancelled.append(order.order_id)  # type: ignore[method-assign]
    try:
        engine._check_feed_watchdog(pd.Timestamp("2026-11-13 10:30:00"))

        assert engine._feed_stalled is True
        assert engine._feed_stall_since == 1011.0
        assert engine.strategy.state.runtime_feed_stalled is True
        assert engine.strategy.state.feed_quote_paused is True
        assert engine.strategy.state.feed_stall_cancelled is False
        assert cancelled == []
        alert = tmp_path / "feed_alert.log"
        assert alert.exists()
        assert "takeover=MANUAL" in alert.read_text(encoding="utf-8")
    finally:
        engine.close()


def test_feed_stall_cancels_only_after_sustained_threshold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """持续停滞达到阈值才撤单，未到阈值前保持不动。"""
    engine = _stall_engine(tmp_path, monkeypatch)
    cancelled: list[int] = []
    orders = [
        cast(Order, SimpleNamespace(order_id=7, security="159981.SZ")),
    ]
    engine.broker.get_open_orders = lambda: list(orders)  # type: ignore[method-assign]
    engine.broker.cancel_order = lambda order: cancelled.append(order.order_id)  # type: ignore[method-assign]
    clock = engine._stall_clock  # type: ignore[attr-defined]
    now = pd.Timestamp("2026-11-13 10:30:00")
    try:
        engine._check_feed_watchdog(now)
        assert cancelled == []

        clock[0] = 1025.0  # 持续 14s，未达 20s
        engine._check_feed_watchdog(now)
        assert cancelled == []
        assert engine.strategy.state.feed_stall_cancelled is False

        clock[0] = 1032.0  # 持续 21s
        engine._check_feed_watchdog(now)
        assert cancelled == [7]
        assert engine.strategy.state.feed_stall_cancelled is True

        clock[0] = 1034.0  # 撤单重试间隔 1s 已过，继续重试
        engine._check_feed_watchdog(now)
        assert cancelled == [7, 7]
    finally:
        engine.close()


def test_quote_side_is_skipped_while_feed_paused(tmp_path: Path) -> None:
    """暂停期间既不提交新报价，也不触发撤单。"""
    engine = _make_engine(tmp_path)
    strategy = engine.strategy
    try:
        strategy.start()
        submitted: list[int] = []
        cancelled: list[int] = []
        strategy.state.feed_quote_paused = True
        strategy.submit_order = lambda *args, **kwargs: submitted.append(1)  # type: ignore[method-assign]
        strategy.cancel_order = lambda order: cancelled.append(1)  # type: ignore[method-assign]

        strategy._quote_side(True, 1.79, 100, active_orders=[])

        assert submitted == []
        assert cancelled == []
    finally:
        engine.close()


def test_internal_cost_tracks_fills_and_resets_flat(tmp_path: Path) -> None:
    """本地成交账本按移动加权维护成本，清仓后归零。"""
    engine = _make_engine(tmp_path)
    strategy = engine.strategy
    try:
        strategy.start()
        strategy._apply_internal_fill("buy", 2700, 1.80)
        assert strategy.state.internal_qty == 2700
        assert abs(strategy.state.internal_cost - 1.80) < 1e-9

        strategy._apply_internal_fill("buy", 2700, 1.82)
        assert strategy.state.internal_qty == 5400
        assert abs(strategy.state.internal_cost - 1.81) < 1e-9

        strategy._apply_internal_fill("sell", 2700, 1.85)
        assert strategy.state.internal_qty == 2700
        # 卖出不改变剩余成本
        assert abs(strategy.state.internal_cost - 1.81) < 1e-9

        strategy._apply_internal_fill("sell", 2700, 1.85)
        assert strategy.state.internal_qty == 0
        assert strategy.state.internal_cost == 0.0
    finally:
        engine.close()


def test_suspect_broker_cost_skips_position_stop(tmp_path: Path) -> None:
    """柜台成本偏离现价过大时判定失真，不得据此触发止损。"""
    engine = _make_engine(tmp_path)
    strategy = engine.strategy
    try:
        strategy.start()
        engine.broker.accounts[0].long_positions["159981.SZ"] = Position(
            total_amount=466,
            sellable_amount=466,
            avg_cost=27.44835,
        )
        strategy.state.internal_qty = 0
        strategy.state.internal_cost = 0.0

        avg_cost, source = strategy._position_cost(1.8015)

        assert avg_cost is None
        assert source == "suspect"
        assert strategy.state.position_cost_suspect is True
    finally:
        engine.close()


def test_internal_cost_wins_over_suspect_broker_cost(tmp_path: Path) -> None:
    """本地账本与柜台持仓一致时，优先采用本地成本。"""
    engine = _make_engine(tmp_path)
    strategy = engine.strategy
    try:
        strategy.start()
        engine.broker.accounts[0].long_positions["159981.SZ"] = Position(
            total_amount=5400,
            sellable_amount=5400,
            avg_cost=27.44835,
        )
        strategy._apply_internal_fill("buy", 5400, 1.80)

        avg_cost, source = strategy._position_cost(1.8015)

        assert source == "internal"
        assert avg_cost is not None
        assert abs(avg_cost - 1.80) < 1e-9
    finally:
        engine.close()


def test_ledger_mismatch_falls_back_to_broker_cost(tmp_path: Path) -> None:
    """账本数量与柜台严重不一致时回落到柜台成本并重置账本。"""
    engine = _make_engine(tmp_path)
    strategy = engine.strategy
    try:
        strategy.start()
        engine.broker.accounts[0].long_positions["159981.SZ"] = Position(
            total_amount=2700,
            sellable_amount=2700,
            avg_cost=1.80,
        )
        strategy.state.internal_qty = 9000
        strategy.state.internal_cost = 1.70

        avg_cost, source = strategy._position_cost(1.80)

        assert source == "broker"
        assert avg_cost is not None and abs(avg_cost - 1.80) < 1e-9
        assert strategy.state.internal_qty == 2700
        assert strategy.state.internal_cost == 0.0
    finally:
        engine.close()
