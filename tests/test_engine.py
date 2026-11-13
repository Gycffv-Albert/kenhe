"""QMT 运行引擎离线集成测试。"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable
from pathlib import Path
from types import SimpleNamespace
from typing import cast, override

from etfmm.engine import RuntimeEngine
from etfmm.feeds import QmtFeed
from etfmm.models import JQOrder, LimitOrderStyle, RuntimeLogger, TickSnapshot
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

    def instrument_info(self, code: str) -> SimpleNamespace:
        """返回最小合约信息。"""
        return SimpleNamespace(start_date=None, end_date=None)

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
    order = cast(JQOrder, SimpleNamespace(order_id=123))

    assert (
        RuntimeEngine.order(
            engine,
            "159981.XSHE",
            100,
            LimitOrderStyle(1.0),
        )
        is None
    )
    assert (
        RuntimeEngine.order_target(
            engine,
            "159981.XSHE",
            0,
            LimitOrderStyle(1.0),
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
