"""实盘报价对账的回归测试。"""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np

from qmtmm.l1 import Snapshot, StrategyConfig
from qmtmm.live.gateway import OpenOrder
from qmtmm.live.runner import LiveConfig, LiveRunner


class _Gateway:
    """只实现报价对账所需接口的测试网关。"""

    def __init__(self, order: OpenOrder) -> None:
        self._order: OpenOrder | None = order
        self.cancelled: list[int] = []

    def orders(self, code: str | None = None) -> list[OpenOrder]:
        """返回固定柜台委托。"""
        if self._order is None:
            return []
        return [self._order]

    def cancel(self, order_id: int) -> bool:
        """记录撤单请求。"""
        self.cancelled.append(order_id)
        self._order = None
        return True

    def close(self) -> None:
        """关闭测试网关。"""


def _runner(tmp_path: Path, order: OpenOrder) -> tuple[LiveRunner, _Gateway]:
    """构造不连接 QMT 的实盘执行器。"""
    config = LiveConfig(
        code="159981",
        qmt_path="",
        account="test",
        runtime_dir=str(tmp_path / "runtime"),
    )
    runner = LiveRunner(config)
    gateway = _Gateway(order)
    runner.gw = cast(Any, gateway)
    runner.mm = cast(
        Any,
        SimpleNamespace(
            config=SimpleNamespace(hold_snapshots=1),
        ),
    )
    return runner, gateway


def test_apply_params_overrides_quote_width(tmp_path: Path) -> None:
    """实盘参数文件应能覆盖推导出的报价半宽。"""
    params = tmp_path / "params.json"
    params.write_text(
        '{"113052": {"min_delta_ticks": 25.0}}',
        encoding="utf-8",
    )
    config = LiveConfig(
        code="113052",
        qmt_path="",
        account="test",
        params_path=str(params),
        runtime_dir=str(tmp_path / "runtime"),
    )
    runner = LiveRunner(config)
    runner.mm = cast(
        Any,
        SimpleNamespace(
            config=StrategyConfig(min_delta_ticks=0.5),
        ),
    )

    runner._apply_params()

    assert runner.mm.config.min_delta_ticks == 25.0


def test_same_price_order_keeps_queue_position_after_hold_time(tmp_path: Path) -> None:
    """超过挂单期限但目标价未变时，不应撤单重排。"""
    order = OpenOrder(
        order_id=101,
        code="159981.SZ",
        volume=1800,
        traded=0,
        price=1.834,
        status=50,
        is_buy=True,
    )
    runner, gateway = _runner(tmp_path, order)
    runner._submitted[order.order_id] = time.time() - 3600
    quote = SimpleNamespace(
        bid_price=1.834,
        bid_lots=18,
        ask_price=None,
        ask_lots=0,
    )

    runner._reconcile(quote, 0.0)

    assert gateway.cancelled == []
    assert runner.state.cancels == 0


def test_mid_ticks_use_weighted_two_level_midpoint(tmp_path: Path) -> None:
    """中间价确认应使用策略一致的两档加权口径。"""
    order = OpenOrder(
        order_id=100,
        code="159981.SZ",
        volume=1800,
        traded=0,
        price=1.834,
        status=50,
        is_buy=True,
    )
    runner, _ = _runner(tmp_path, order)
    snap = Snapshot(
        ts=0.0,
        bid=1.834,
        ask=1.836,
        bid_vol=100,
        ask_vol=100,
        bid_px=np.array([1.834, 1.833]),
        ask_px=np.array([1.836, 1.837]),
        bid_sz=np.array([100.0, 300.0]),
        ask_sz=np.array([100.0, 300.0]),
    )

    assert runner._mid_ticks(snap) == 1835


def test_one_tick_move_does_not_cancel_immediately_buy(
    tmp_path: Path, monkeypatch
) -> None:
    """买单目标价上移 1 tick：首拍不撤，等满 5 秒才撤。"""
    clock = {"now": 500.0}
    monkeypatch.setattr("qmtmm.live.runner.time.monotonic", lambda: clock["now"])
    order = OpenOrder(
        order_id=102,
        code="159981.SZ",
        volume=1800,
        traded=0,
        price=1.834,
        status=50,
        is_buy=True,
    )
    runner, gateway = _runner(tmp_path, order)
    stable = SimpleNamespace(
        bid_price=1.834,
        bid_lots=18,
        ask_price=None,
        ask_lots=0,
    )
    moved = SimpleNamespace(
        bid_price=1.835,
        bid_lots=18,
        ask_price=None,
        ask_lots=0,
    )

    runner._reconcile(stable, 0.0)
    runner._reconcile(moved, 0.0)
    assert gateway.cancelled == []

    clock["now"] += 3.0
    runner._reconcile(moved, 0.0)
    assert gateway.cancelled == []

    clock["now"] += 3.0
    runner._reconcile(moved, 0.0)
    assert gateway.cancelled == [order.order_id]
    assert runner.state.cancels == 1


def test_one_tick_move_does_not_cancel_immediately_sell(
    tmp_path: Path, monkeypatch
) -> None:
    """卖单目标价下移 1 tick：同样要等满 5 秒。"""
    clock = {"now": 600.0}
    monkeypatch.setattr("qmtmm.live.runner.time.monotonic", lambda: clock["now"])
    order = OpenOrder(
        order_id=105,
        code="159981.SZ",
        volume=1800,
        traded=0,
        price=1.835,
        status=50,
        is_buy=False,
    )
    runner, gateway = _runner(tmp_path, order)
    stable = SimpleNamespace(
        bid_price=None,
        bid_lots=0,
        ask_price=1.835,
        ask_lots=18,
    )
    moved = SimpleNamespace(
        bid_price=None,
        bid_lots=0,
        ask_price=1.834,
        ask_lots=18,
    )

    runner._reconcile(stable, 0.0)
    runner._reconcile(moved, 0.0)
    assert gateway.cancelled == []

    clock["now"] += 4.0
    runner._reconcile(moved, 0.0)
    assert gateway.cancelled == []

    clock["now"] += 2.0
    runner._reconcile(moved, 0.0)
    assert gateway.cancelled == [order.order_id]
    assert runner.state.cancels == 1


def test_reprice_waits_five_seconds_before_cancelling(
    tmp_path: Path, monkeypatch
) -> None:
    """目标价偏离 1 tick 后，要持续 5 秒仍未回原价才撤单。"""
    clock = {"now": 1000.0}
    monkeypatch.setattr("qmtmm.live.runner.time.monotonic", lambda: clock["now"])
    order = OpenOrder(
        order_id=103,
        code="159981.SZ",
        volume=1800,
        traded=0,
        price=1.834,
        status=50,
        is_buy=True,
    )
    runner, gateway = _runner(tmp_path, order)
    moved = SimpleNamespace(
        bid_price=1.835,
        bid_lots=18,
        ask_price=None,
        ask_lots=0,
    )

    runner._reconcile(moved, 0.0)
    assert gateway.cancelled == []
    clock["now"] += 4.0
    runner._reconcile(moved, 0.0)
    assert gateway.cancelled == []
    clock["now"] += 1.5
    runner._reconcile(moved, 0.0)
    assert gateway.cancelled == [103]


def test_target_returning_inside_threshold_resets_timer(
    tmp_path: Path, monkeypatch
) -> None:
    """价格在 5 秒内回到原挂单价：计时清零，不撤单。"""
    clock = {"now": 2000.0}
    monkeypatch.setattr("qmtmm.live.runner.time.monotonic", lambda: clock["now"])
    order = OpenOrder(
        order_id=104,
        code="159981.SZ",
        volume=1800,
        traded=0,
        price=1.834,
        status=50,
        is_buy=True,
    )
    runner, gateway = _runner(tmp_path, order)
    moved = SimpleNamespace(
        bid_price=1.835,
        bid_lots=18,
        ask_price=None,
        ask_lots=0,
    )
    stable = SimpleNamespace(
        bid_price=1.834,
        bid_lots=18,
        ask_price=None,
        ask_lots=0,
    )

    runner._reconcile(moved, 0.0)
    clock["now"] += 3.0
    runner._reconcile(stable, 0.0)
    clock["now"] += 3.0
    runner._reconcile(moved, 0.0)
    assert gateway.cancelled == []
    clock["now"] += 6.0
    runner._reconcile(moved, 0.0)
    assert gateway.cancelled == [104]


def test_same_target_keeps_queue(tmp_path: Path) -> None:
    """目标价与原挂价相同：mid 变化也不撤，保留队列位置。"""
    order = OpenOrder(
        order_id=105,
        code="159981.SZ",
        volume=1800,
        traded=0,
        price=1.834,
        status=50,
        is_buy=True,
    )
    runner, gateway = _runner(tmp_path, order)
    quote = SimpleNamespace(
        bid_price=1.834,
        bid_lots=18,
        ask_price=None,
        ask_lots=0,
    )

    for _ in range(3):
        runner._reconcile(quote, 0.0)

    assert gateway.cancelled == []
    assert runner.state.cancels == 0


def test_sell_order_keeps_queue_when_target_is_unchanged(tmp_path: Path) -> None:
    """卖单目标价未变时应保留原委托和队列位置。"""
    order = OpenOrder(
        order_id=106,
        code="159981.SZ",
        volume=1800,
        traded=0,
        price=1.835,
        status=50,
        is_buy=False,
    )
    runner, gateway = _runner(tmp_path, order)
    unchanged = SimpleNamespace(
        bid_price=None,
        bid_lots=0,
        ask_price=1.835,
        ask_lots=18,
    )
    runner._reconcile(unchanged, 0.0)
    runner._reconcile(unchanged, 0.0)

    assert gateway.cancelled == []
    assert runner.state.cancels == 0


def test_sell_order_is_kept_when_sellable_temporarily_zero(tmp_path: Path) -> None:
    """在途卖单冻结可卖量时，不应仅因目标卖价暂时为空而撤单。"""
    order = OpenOrder(
        order_id=107,
        code="159981.SZ",
        volume=1800,
        traded=0,
        price=1.835,
        status=50,
        is_buy=False,
    )
    runner, gateway = _runner(tmp_path, order)
    quote = SimpleNamespace(
        bid_price=1.833,
        bid_lots=18,
        ask_price=None,
        ask_lots=0,
    )

    runner._reconcile(quote, 0.0)
    runner._reconcile(quote, 0.0)

    assert gateway.cancelled == []
    assert runner.state.cancels == 0


def test_pending_sell_volume_is_added_back_to_sellable_lots(tmp_path: Path) -> None:
    """在途卖单冻结的持仓应计入策略可卖容量。"""
    order = OpenOrder(
        order_id=108,
        code="159981.SZ",
        volume=1800,
        traded=900,
        price=1.835,
        status=50,
        is_buy=False,
    )
    runner, _ = _runner(tmp_path, order)

    sellable = runner._effective_sellable_lots(18.0, 0.0, [order])

    assert sellable == 9.0


def test_ctrl_c_cancels_orders_without_liquidating_position(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """Ctrl+C 应只撤单退出，不提交清仓卖单。"""
    order = OpenOrder(
        order_id=109,
        code="159981.SZ",
        volume=1800,
        traded=0,
        price=1.847,
        status=50,
        is_buy=False,
    )
    runner, gateway = _runner(tmp_path, order)
    flattened: list[str] = []

    def record_flatten(remark: str) -> int:
        """记录可能被调用的清仓动作。"""
        flattened.append(remark)
        return 0

    monkeypatch.setattr(runner, "_flatten", record_flatten)
    runner.state.stop_reason = "Ctrl+C"

    assert runner._shutdown(started=True)

    assert gateway.cancelled == [order.order_id]
    assert flattened == []


def test_risk_exit_still_flattens_when_enabled(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """非手工的风控退出仍应遵循 flatten_at_close。"""
    order = OpenOrder(
        order_id=110,
        code="159981.SZ",
        volume=1800,
        traded=0,
        price=1.847,
        status=50,
        is_buy=False,
    )
    runner, _ = _runner(tmp_path, order)
    flattened: list[str] = []

    def record_flatten(remark: str) -> int:
        """记录风控退出触发的清仓动作。"""
        flattened.append(remark)
        return 0

    monkeypatch.setattr(runner, "_flatten", record_flatten)
    runner.state.stop_reason = "日亏损 1000 元"

    assert runner._shutdown(started=True)

    assert flattened == ["flatten"]
