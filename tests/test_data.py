"""盘口中间价计算口径测试。"""

from __future__ import annotations

import numpy as np
import pytest

from qmtmm.l1.data import DayBook


def _book(
    *,
    bid_px: list[list[float]],
    ask_px: list[list[float]],
    bid_sz: list[list[float]],
    ask_sz: list[list[float]],
) -> DayBook:
    """构造单快照盘口。"""
    columns = len(bid_px[0])
    return DayBook(
        symbol="159981",
        day="test",
        ts=np.arange(columns, dtype=float),
        tod=np.arange(columns, dtype=float),
        bid=np.asarray(bid_px[0], dtype=float),
        ask=np.asarray(ask_px[0], dtype=float),
        bid_vol=np.asarray(bid_sz[0], dtype=float),
        ask_vol=np.asarray(ask_sz[0], dtype=float),
        last=np.full(columns, 10.0),
        cum_vol=np.zeros(columns),
        volume=np.zeros(columns),
        dt=np.ones(columns),
        tick=0.001,
        lot=100,
        levels=len(bid_px),
        bid_px=np.asarray(bid_px, dtype=float),
        ask_px=np.asarray(ask_px, dtype=float),
        bid_sz=np.asarray(bid_sz, dtype=float),
        ask_sz=np.asarray(ask_sz, dtype=float),
    )


def test_mid_weights_first_two_levels_by_size() -> None:
    """买二卖二委托量应参与全局加权。"""
    book = _book(
        bid_px=[[9.999], [9.998]],
        ask_px=[[10.001], [10.002]],
        bid_sz=[[60.0], [40.0]],
        ask_sz=[[20.0], [80.0]],
    )

    expected = (9.999 * 60 + 9.998 * 40 + 10.001 * 20 + 10.002 * 80) / 200.0
    assert book.mid[0] == pytest.approx(expected)
    assert book.mid[0] != pytest.approx((9.999 + 10.001) / 2.0)


def test_mid_falls_back_when_second_level_has_no_size() -> None:
    """第二档无量时回退到买一卖一中价。"""
    book = _book(
        bid_px=[[9.999], [9.998]],
        ask_px=[[10.001], [10.002]],
        bid_sz=[[60.0], [0.0]],
        ask_sz=[[20.0], [80.0]],
    )

    assert book.mid[0] == pytest.approx((9.999 + 10.001) / 2.0)
