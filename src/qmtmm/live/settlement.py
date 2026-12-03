"""用柜台成交与持仓为同一交易日的实盘运行结算。"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal

from qmtmm.live.gateway import CHINA_TIME, Position, QmtError, QmtGateway, TradeFill


@dataclass(frozen=True)
class AccountSnapshot:
    """用两次一致的成交查询夹住持仓查询。"""

    day: date
    position: Position
    fills: tuple[TradeFill, ...]


def _unique(fills: list[TradeFill]) -> tuple[TradeFill, ...]:
    known = {}
    result = []
    for fill in fills:
        if fill.trade_id and fill.key in known:
            if known[fill.key] != fill:
                raise QmtError("同一成交号的柜台记录不一致")
            continue
        if fill.trade_id:
            known[fill.key] = fill
        result.append(fill)
    return tuple(result)


def read_snapshot(gateway: QmtGateway, code: str) -> AccountSnapshot:
    """取可核对的柜台快照，有迟到回报时由调用方重试。"""
    day = datetime.now(CHINA_TIME).date()
    before = _unique(gateway.trades(code))
    position = gateway.position(code, require_snapshot=True)
    orders = gateway.orders(code)
    after = _unique(gateway.trades(code))
    if day != datetime.now(CHINA_TIME).date() or Counter(before) != Counter(after):
        raise QmtError("成交仍在更新")
    if not math.isfinite(position.volume) or position.volume < 0:
        raise QmtError("持仓数量无效")
    quantity: Counter[int] = Counter()
    for fill in after:
        quantity[fill.order_id] += fill.volume
    if any(
        order.order_id > 0
        and max(order.traded, order.volume if order.status == 56 else 0) > quantity[order.order_id]
        for order in orders
    ):
        raise QmtError("委托成交量与成交明细不一致")
    return AccountSnapshot(day, position, after)


def reconcile(opening: AccountSnapshot, closing: AccountSnapshot) -> list[TradeFill]:
    """扣除启动前成交，校验本次净成交量与持仓变化一致。"""
    if opening.day != closing.day:
        raise QmtError("柜台只提供当日成交，无法核对跨交易日的运行")
    baseline = Counter(fill.key for fill in opening.fills)
    session = []
    for fill in closing.fills:
        if baseline[fill.key]:
            baseline[fill.key] -= 1
        else:
            session.append(fill)
    if +baseline:
        raise QmtError("柜台成交查询缺少启动前记录")
    if any(fill.is_buy is None or fill.volume <= 0 or not math.isfinite(fill.amount)
           or fill.amount <= 0 for fill in session):
        raise QmtError("成交方向、数量或金额无效")
    change = sum(fill.volume if fill.is_buy else -fill.volume for fill in session)
    if not math.isclose(opening.position.volume + change, closing.position.volume, rel_tol=0.0, abs_tol=1e-6):
        raise QmtError("本次净成交数量与持仓变化不一致")
    return session


def cash_flow(fills: list[TradeFill], fee_rate: float) -> Decimal:
    """按实际回报资金结算，柜台未提供手续费时使用标的费率。"""
    total = Decimal(0)
    rate = Decimal(str(fee_rate))
    for fill in fills:
        amount = Decimal(str(fill.amount))
        fee = amount * rate if fill.commission is None else Decimal(str(fill.commission))
        total += (-amount if fill.is_buy else amount) - fee
    return total
