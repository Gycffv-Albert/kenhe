"""券商适配器的超时、积压与未知状态回归测试。"""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any, cast

import pytest

from etfmm.brokers import BrokerBusy, BrokerTimeout, XtQuantBroker


def _noop_log(message: str, *args: object, **kwargs: object) -> None:
    """测试期间丢弃日志。"""


def _bare_broker(timeout: float = 0.05) -> XtQuantBroker:
    """构造不连 QMT 的适配器外壳，只保留并发控制所需状态。"""
    broker = cast(XtQuantBroker, object.__new__(XtQuantBroker))
    broker._call_timeout = timeout
    broker._io_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="test-io")
    broker._io_lock = threading.Lock()
    broker._inflight = set()
    broker._pending_submits = set()
    broker._max_inflight = 8
    broker._order_state_unknown = False
    broker.trader = cast(Any, SimpleNamespace(stop=_noop_log))
    broker.logger = cast(
        Any,
        SimpleNamespace(error=_noop_log, warn=_noop_log, info=_noop_log),
    )
    return broker


def test_timed_out_submit_blocks_next_order() -> None:
    """第一次下单超时后，第二个 Tick 的委托必须被拒绝，不能重复下单。"""
    broker = _bare_broker()
    hits: list[int] = []

    def slow_order() -> int:
        hits.append(1)
        time.sleep(0.3)
        return 12345

    try:
        with pytest.raises(BrokerTimeout):
            broker._bounded("order_stock", slow_order, submit=True)
        assert broker._order_state_unknown is True
        assert broker._has_unresolved_submits() is True

        # 第二个 Tick 再次下单：入口直接返回 None，不会触达券商接口。
        result = XtQuantBroker._submit_delta(
            broker,
            "159981.SZ",
            100,
            limit=1.0,
            account_index=0,
            side="long",
        )
        assert result is None
        assert hits == [1]
    finally:
        broker._io_pool.shutdown(wait=False, cancel_futures=True)


def test_empty_query_does_not_clear_unknown_while_submit_running() -> None:
    """查询返回空列表时，仍在后台执行的提交不能被视为已对账。"""
    broker = _bare_broker()
    gate = threading.Event()

    def blocked_order() -> int:
        gate.wait(timeout=2.0)
        return 1

    try:
        with pytest.raises(BrokerTimeout):
            broker._bounded("order_stock", blocked_order, submit=True)
        assert broker._order_state_unknown is True

        # 模拟“委托查询成功但结果为空”：不能解除阻断。
        query_started = time.monotonic()
        broker._resolve_unknown_state(query_started)
        assert broker._order_state_unknown is True

        gate.set()
        deadline = time.monotonic() + 2.0
        while broker._has_unresolved_submits() and time.monotonic() < deadline:
            time.sleep(0.01)

        # 提交在本次查询发起之后才结束：结果仍可能不含这笔委托。
        broker._resolve_unknown_state(query_started)
        assert broker._order_state_unknown is True

        # 只有提交结束后发起的新查询才能解除。
        broker._resolve_unknown_state(time.monotonic())
        assert broker._order_state_unknown is False
    finally:
        gate.set()
        broker._io_pool.shutdown(wait=False, cancel_futures=True)


def test_queued_task_is_cancelled_on_timeout_and_not_run_after_close() -> None:
    """排队任务超时必须取消，close 之后不能再执行下单动作。"""
    broker = _bare_broker()
    executed: list[int] = []

    def queued_order() -> int:
        executed.append(1)
        return 1

    try:
        # 占满 4 个工作线程，让后续提交只能排队。
        blockers = [
            broker._io_pool.submit(time.sleep, 0.5) for _ in range(4)
        ]
        time.sleep(0.02)

        with pytest.raises(BrokerTimeout):
            broker._bounded("order_stock", queued_order, submit=True)
        assert broker._order_state_unknown is True

        broker.close()
        time.sleep(0.6)
        assert executed == []
        assert all(item.done() or item.cancelled() for item in blockers)
    finally:
        broker._io_pool.shutdown(wait=False, cancel_futures=True)


def test_backpressure_rejects_before_submitting() -> None:
    """在途调用达到上限时拒绝排队，且不产生新的下单调用。"""
    broker = _bare_broker(timeout=1.0)
    broker._max_inflight = 1
    hits: list[int] = []

    def slow_order() -> int:
        hits.append(1)
        time.sleep(0.4)
        return 1

    try:
        # 手工占住唯一名额，模拟已有调用在途。
        broker._inflight.add(broker._io_pool.submit(time.sleep, 0.3))
        with pytest.raises(BrokerBusy):
            broker._bounded("order_stock", slow_order, submit=True)
        assert hits == []
    finally:
        broker._io_pool.shutdown(wait=False, cancel_futures=True)
