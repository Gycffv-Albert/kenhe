"""L1 做市策略的实盘执行器。

一轮循环做六件事：读 tick -> 喂策略 -> 查持仓 -> 生成报价 -> 对账挂单 -> 写状态。
所有可停可查的开关都落在 ``runtime/live/`` 下的文件里，方便 PowerShell 从外部控制：

    stop.flag     存在即优雅退出（先撤单）
    panic.flag    存在即立刻撤单 + 清仓
    status.json   每轮覆盖，供 ``run.ps1 <代码> status`` 读取
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import time
from collections import Counter, defaultdict
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np

from qmtmm.l1 import MarketMaker, Snapshot, StrategyConfig, spec_for
from qmtmm.l1.data import load_period, microprice_from_levels
from qmtmm.live.control import TradeControl
from qmtmm.live.gateway import (
    CHINA_TIME,
    OpenOrder,
    QmtError,
    QmtGateway,
    TradeFill,
    code_with_suffix,
)
from qmtmm.live.settlement import AccountSnapshot, cash_flow, read_snapshot, reconcile

__all__ = ["LiveConfig", "LiveRunner"]

# 交易时段（当日秒数）
MORNING_OPEN = 9 * 3600 + 30 * 60
MORNING_CLOSE = 11 * 3600 + 30 * 60
AFTERNOON_OPEN = 13 * 3600
STOP_QUOTE = 14 * 3600 + 57 * 60      # 之后不再报新单
FORCE_FLAT = 14 * 3600 + 58 * 60      # 之后强制清仓
MID_CONFIRM_BEATS = 1                 # 中间价变化需额外持续一拍
# 目标价偏离达到撤单阈值后，还要持续这么久（秒）才真的撤。
# 1 tick 的抖动很常见，立刻撤等于把排队位置反复清零；等 5 秒不回来再撤。
REPRICE_CONFIRM_SECONDS = 5.0
# 偏离超过 reprice_ticks + 该值（tick）时不再等确认：已经明显走远，
# 再等 5 秒会被多扫穿几档。
REPRICE_URGENT_EXTRA_TICKS = 3


@dataclass
class LiveConfig:
    """实盘运行参数。

    Attributes:
        reprice_ticks: 买/卖单允许撤单的最小目标价偏离（tick）。
    """

    code: str
    qmt_path: str
    account: str
    ip: str = "127.0.0.1"
    port: int = 58610
    tick_dir: str = "data"
    params_path: str = "reports/derived_params.json"
    runtime_dir: str = "runtime/live"
    interval_seconds: float = 3.0
    max_position_value: float = 1_000_000.0
    max_day_loss: float = 20_000.0
    flatten_at_close: bool = True
    seed: int = 13
    reprice_ticks: int = 1


@dataclass
class _State:
    """运行时状态。"""

    position_lots: float = 0.0
    sellable_lots: float = 0.0
    day_start_equity: float = 0.0
    rounds: int = 0
    quotes: int = 0
    orders_sent: int = 0
    cancels: int = 0
    errors: list[str] = field(default_factory=list)
    last_error: str = ""
    stopped: bool = False
    stop_reason: str = ""
    started_at: str = ""
    target_bid: float | None = None
    target_ask: float | None = None
    live_bid: float | None = None
    live_ask: float | None = None


class LiveRunner:
    """把 ``MarketMaker`` 接到 QMT 上。"""

    def __init__(self, config: LiveConfig) -> None:
        """准备运行环境（不连接 QMT）。

        Args:
            config: 运行参数。
        """
        self.cfg = config
        self.spec = spec_for(config.code)
        self.runtime = Path(config.runtime_dir)
        self.runtime.mkdir(parents=True, exist_ok=True)
        self.state = _State(started_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        self.mm: MarketMaker | None = None
        self.gw: QmtGateway | None = None
        self._control = TradeControl(config.account, config.code)
        self._submitted: dict[int, float] = {}
        self._cancel_requested: set[int] = set()
        self._log_lock = Lock()
        self._fill_counts: defaultdict[date, Counter[tuple[object, ...]]] = defaultdict(Counter)
        self._opening: AccountSnapshot | None = None
        self._last_tick_ts: float | None = None
        self._stable_mid_ticks: int | None = None
        self._candidate_mid_ticks: int | None = None
        self._candidate_mid_beats = 0
        self._market_paused = False
        self._tail_done: date | None = None
        self._position_warned = False
        # 每边待确认的新目标价：{is_buy: (target_price, first_seen_monotonic)}
        self._reprice_pending: dict[bool, tuple[float, float]] = {}

    # ---------------------------------------------------------------- 初始化

    def prepare(self) -> None:
        """加载历史数据标定模型，并套用推导出的参数。"""
        books = load_period(f"{self.cfg.tick_dir}/{self.cfg.code}/ticks", self.spec)
        if not books:
            raise RuntimeError(f"{self.cfg.code} 没有历史数据，先跑 tools/download_ticks.py")
        cfg = StrategyConfig(
            struct_days=min(15, len(books)),
            short_days=min(5, len(books)),
            max_position_value=self.cfg.max_position_value,
            seed=self.cfg.seed,
        )
        self.mm = MarketMaker.calibrate(self.spec, books, cfg)
        self._apply_params()
        tuning = self.mm.config
        self.cfg.reprice_ticks = int(tuning.reprice_ticks)
        self._log(
            f"{self.cfg.code} 标定完成，已读取 {len(books)} 个交易日"
            f" | IRA {tuning.ira:.2f} | 库存参考 {tuning.target_lots:.0f} 手"
            f" | 盘口参与率 {tuning.max_participation:.0%}"
            f" | 多层轮换 {tuning.hold_snapshots} 拍"
            f" | 撤单阈值 {self.cfg.reprice_ticks} tick"
            f" | 名义单笔 {float(tuning.order_value or 0.0):.0f} 元"
            f" | 锚 {tuning.anchor_mode}"
            f"{' + stale×%.1f' % tuning.stale_widen if tuning.stale_guard else ''}"
        )

    def _apply_params(self) -> None:
        """用 ``derived_params.json`` 覆盖标定默认值。"""
        assert self.mm is not None
        path = Path(self.cfg.params_path)
        if not path.exists():
            self._log(f"未找到 {path}，沿用 StrategyConfig 默认值")
            return
        payload = json.loads(path.read_text(encoding="utf-8"))
        row = payload.get(self.cfg.code)
        if not row:
            self._log(f"{path} 里没有 {self.cfg.code} 的参数，沿用默认值")
            return
        cfg = self.mm.config
        self.mm.config = dataclasses.replace(
            cfg,
            ira=float(row.get("ira", cfg.ira)),
            target_lots=float(row.get("target_lots", cfg.target_lots)),
            hold_snapshots=int(row.get("hold_snapshots", cfg.hold_snapshots)),
            reprice_ticks=int(row.get("reprice_ticks", cfg.reprice_ticks)),
            signal_alpha=float(row.get("signal_alpha", cfg.signal_alpha)),
            max_participation=float(row.get("max_participation", cfg.max_participation)),
            order_value=float(row.get("order_value", 0.0)) or cfg.order_value,
            eod_reduce_minutes=float(row.get("eod_reduce_minutes", cfg.eod_reduce_minutes)),
            eod_bid_scale=float(row.get("eod_bid_scale", cfg.eod_bid_scale)),
            min_delta_ticks=float(row.get("min_delta_ticks", cfg.min_delta_ticks)),
            anchor_mode=str(row.get("anchor_mode", cfg.anchor_mode)),
            stale_guard=bool(row.get("stale_guard", cfg.stale_guard)),
        )

    # ---------------------------------------------------------------- 主循环

    def run(self) -> int:
        """只允许同一账户、同一标的的一个进程实际发单。"""
        with self._control.acquire() as acquired:
            if not acquired:
                raise QmtError(f"同一账户的 {self.cfg.code} 已有交易进程")
            (self.runtime / "stop.flag").unlink(missing_ok=True)
            if not self._panic_requested():
                self.prepare()
            return self._run_locked()

    def _run_locked(self) -> int:
        self.gw = QmtGateway(self.cfg.qmt_path, self.cfg.account, self.cfg.ip, self.cfg.port)
        self._log(f"{self.cfg.code} | 正在连接 MiniQMT | 实盘")
        self.gw.connect(on_trade=self._log_trade)
        started = False
        try:
            if not self._panic_requested():
                if not self._cancel_all():
                    raise QmtError("启动前无法确认在途委托")
                self._opening, _, _ = self._read_settlement()
                self._log("行情与账户连接成功，开始处理快照。")
                self._log(f"{self.cfg.code} | 逐笔成交已开启，回报会写入 run.log。")
                asset = self.gw.asset()
                self.state.day_start_equity = asset["total"]
                self._log(f"账户权益 {asset['total']:.2f}  可用 {asset['cash']:.2f}")
                started = True
                while not self._panic_requested():
                    if self._flag("stop.flag"):
                        self._log("收到 stop.flag，撤单退出")
                        self.state.stop_reason = "用户停止"
                        break
                    self._step()
                    self._write_status()
                    time.sleep(self.cfg.interval_seconds)
        except KeyboardInterrupt:
            self._log("Ctrl+C，撤单退出并保留持仓")
            self.state.stop_reason = "Ctrl+C"
        finally:
            clean = self._shutdown(started=started)
        return 0 if clean else 2

    def request_panic(self) -> int:
        """把请求留给运行中的进程，或在持锁时独立撤单并清仓。"""
        self._control.request_panic()
        for _ in range(31):
            with self._control.acquire() as acquired:
                if acquired:
                    if not self._control.panic.exists():
                        return 0
                    return self._run_locked()
            if not self._control.panic.exists():
                break
            time.sleep(0.1)
        print("已请求运行中的策略停报价并清仓，处理结果见运行日志。")
        return 0

    def _panic_requested(self) -> bool:
        return self._control.panic.exists() or self._flag("panic.flag")

    def _shutdown(self, *, started: bool = True) -> bool:
        """确认撤单后退出；手工退出保留持仓，panic 和风控退出按配置处理。"""
        assert self.gw is not None
        self.state.stopped = True
        report_profit = self.state.stop_reason == "Ctrl+C"
        manual_exit = self.state.stop_reason in {"Ctrl+C", "用户停止"}
        closing: AccountSnapshot | None = None
        fills: list[TradeFill] = []
        cash: Decimal | None = None
        clean = False
        try:
            clean = self._cancel_all()
            emergency = self._panic_requested()
            liquidation = 0
            if emergency:
                self.state.stop_reason = "紧急停止"
                self._log("已停止报价，正在处理紧急清仓请求。")
                self._control.panic.unlink(missing_ok=True)
                (self.runtime / "panic.flag").unlink(missing_ok=True)
                if clean:
                    liquidation = self._flatten("panic")
            elif clean and started and self.cfg.flatten_at_close and not manual_exit:
                liquidation = self._flatten("flatten")
            elif clean and manual_exit:
                self._log("撤单已确认，保留当前持仓。")
            if liquidation is None:
                clean = False
            if liquidation:
                time.sleep(0.5)
            if (report_profit and clean and self._opening is not None
                    and (not liquidation or self._wait_terminal(liquidation))):
                closing, fills, cash = self._read_settlement(self._opening)
        finally:
            try:
                self.gw.close()
            except Exception as exc:  # noqa: BLE001 - 停止交易连接失败时明确标记退出未确认
                clean = False
                cash = None
                self.state.last_error = str(exc)

        if closing is not None and cash is not None:
            available = Counter(fill.key for fill in closing.fills)
            observed = self._fill_counts[closing.day]
            if observed - available:
                cash = None
                self.state.last_error = "退出快照未包含最后收到的成交"
            else:
                already_printed = observed.copy()
                for fill in fills:
                    if already_printed[fill.key]:
                        already_printed[fill.key] -= 1
                    else:
                        self._log_trade(fill)
        self._write_status()
        self._log("已退出" if clean else "已停止报价，撤单或清仓提交未确认")
        if report_profit:
            if cash is None:
                self._log("盈利 暂无法核实")
            else:
                profit = cash.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
                self._log(f"盈利 {abs(profit) if profit.is_zero() else profit:,.2f} 元")
        return clean

    def _read_settlement(
        self, opening: AccountSnapshot | None = None,
    ) -> tuple[AccountSnapshot | None, list[TradeFill], Decimal | None]:
        assert self.gw is not None
        for attempt in range(3):
            try:
                snapshot = read_snapshot(self.gw, self.cfg.code)
                if opening is None:
                    return snapshot, [], None
                fills = reconcile(opening, snapshot)
                cash = cash_flow(fills, self.spec.fee_rate) + self._position_value(snapshot)
                return snapshot, fills, cash
            except Exception as exc:  # noqa: BLE001 - 柜台异常时不输出未经核对的金额
                self.state.last_error = str(exc)
                if attempt < 2:
                    time.sleep(0.3)
        return None, [], None

    def _position_value(self, snapshot: AccountSnapshot) -> Decimal:
        assert self.gw is not None
        position = snapshot.position
        if position.volume == 0:
            return Decimal(0)
        with suppress(Exception):
            tick = self.gw.tick(self.cfg.code)
            last = tick["last"]
            stamp = tick["ts"]
            if (stamp > 0 and datetime.fromtimestamp(stamp, CHINA_TIME).date() == snapshot.day
                    and math.isfinite(last) and last > 0):
                return Decimal(str(position.volume)) * Decimal(str(last))
        if math.isfinite(position.market_value) and position.market_value > 0:
            return Decimal(str(position.market_value))
        raise QmtError("退出时缺少可核对的持仓市值")

    # ---------------------------------------------------------------- 单轮

    def _step(self) -> None:
        """一轮：行情 -> 报价 -> 对账。"""
        assert self.gw is not None and self.mm is not None
        self.state.rounds += 1

        now = datetime.now(CHINA_TIME)
        tod = now.hour * 3600 + now.minute * 60 + now.second
        if not self._in_session(tod):
            return

        if tod >= STOP_QUOTE:
            if self._tail_done == now.date() or not self._cancel_all():
                return
            if self._panic_requested() or self._flag("stop.flag"):
                return
            if not self.cfg.flatten_at_close or self._flatten("flatten") is not None:
                self._tail_done = now.date()
            return

        try:
            tick = self.gw.tick(self.cfg.code)
        except QmtError as exc:
            self._pause_quotes(str(exc))
            return
        if not self._fresh(tick["ts"]) or not 0 < tick["bid"] < tick["ask"] < math.inf:
            self._pause_quotes("盘口时间过期或买卖价无效")
            return
        if self._last_tick_ts is not None and tick["ts"] <= self._last_tick_ts:
            return
        self._last_tick_ts = tick["ts"]
        self._market_paused = False

        snap = Snapshot(
            ts=tick["ts"],
            bid=tick["bid"],
            ask=tick["ask"],
            bid_vol=tick["bid_vol"],
            ask_vol=tick["ask_vol"],
            last=tick["last"] or tick["bid"],
            cum_vol=tick["volume"],
            tod=float(tod),
            bid_px=np.array(tick["bid_px"][:5], dtype=float) if tick["bid_px"] else None,
            ask_px=np.array(tick["ask_px"][:5], dtype=float) if tick["ask_px"] else None,
            bid_sz=np.array(tick["bid_sz"][:5], dtype=float) if tick["bid_sz"] else None,
            ask_sz=np.array(tick["ask_sz"][:5], dtype=float) if tick["ask_sz"] else None,
        )
        try:
            pos = self.gw.position(self.cfg.code, require_snapshot=True)
        except QmtError as exc:
            self._pause_quotes(str(exc))
            return
        pos_lots = pos.volume / self.spec.lot
        sellable_lots = pos.available / self.spec.lot

        # 模拟账户或历史底仓可能远超声明的上限，直接喂进库存项会让报价彻底失真。
        # 超过上限就按上限截断，只告警一次，避免每轮刷屏。
        limit_lots = self.cfg.max_position_value / (
            self.spec.lot * max(tick["bid"], 0.01)
        )
        if abs(pos_lots) > limit_lots:
            if not self._position_warned:
                self._log(
                    f"警告：账户持仓 {pos_lots:,.0f} 手，超过上限 {limit_lots:,.0f} 手，"
                    f"按上限截断后报价（模拟账户常见，实盘请先核对底仓）"
                )
                self._position_warned = True
            pos_lots = math.copysign(limit_lots, pos_lots)
            sellable_lots = min(sellable_lots, limit_lots)

        pending_orders: list[OpenOrder] | None
        unseen: set[int] | None
        try:
            pending_orders, unseen = self._pending_orders()
        except QmtError as exc:
            self.state.last_error = str(exc)
            pending_orders = None
            unseen = None
        if pending_orders is not None:
            sellable_lots = self._effective_sellable_lots(
                pos_lots,
                sellable_lots,
                pending_orders,
            )

        self.state.position_lots = pos_lots
        self.state.sellable_lots = sellable_lots

        # 只喂最新一拍；滚动窗口由 MarketMaker 内部缓冲管理
        self.mm.update(snap)
        if not self.mm.ready:
            return

        quote = self.mm.quote(
            position=self.state.position_lots,
            sellable_lots=self.state.sellable_lots,
        )
        self.state.quotes += 1
        self.state.target_bid = quote.bid_price
        self.state.target_ask = quote.ask_price

        self._reconcile(
            quote,
            tick["ts"],
            orders=pending_orders,
            unseen=unseen,
        )
        self._risk_check(tod)

    def _fresh(self, ts: float) -> bool:
        return math.isfinite(ts) and ts > 0 and abs(time.time() - ts) <= self.spec.max_gap_seconds

    def _mid_ticks(self, snap: Snapshot) -> int:
        """按策略中间价口径换算为 tick 整数（保留备用）。

        撤单现在由 ``_target_needs_cancel`` 的 5 秒确认控制，不再依赖
        mid 的逐拍确认；本方法留作调试与后续 IOPV 锚的接口。

        必须跟 ``anchor_mode`` 一致：报价中心用 micro 锚时，撤单判断也要用
        同一个锚，否则会出现"报价中心没动、撤单判断认为动了"的错位。
        """
        middle = (snap.bid + snap.ask) / 2.0
        use_micro = (
            self.mm is not None
            and getattr(self.mm.config, "anchor_mode", "mid") == "micro"
        )
        if (
            use_micro
            and snap.bid_px is not None
            and snap.ask_px is not None
            and snap.bid_sz is not None
            and snap.ask_sz is not None
        ):
            depth_mid = microprice_from_levels(
                snap.bid_px[:, None],
                snap.ask_px[:, None],
                snap.bid_sz[:, None],
                snap.ask_sz[:, None],
            )[0]
            if np.isfinite(depth_mid):
                middle = float(depth_mid)
        return round(middle / self.spec.tick)

    def _mid_change_settled(self, mid_ticks: int) -> bool:
        """中间价变化连续一拍后才允许按新目标撤单重挂。"""
        if self._stable_mid_ticks is None:
            self._stable_mid_ticks = mid_ticks
            self._candidate_mid_ticks = None
            self._candidate_mid_beats = 0
            return True
        if mid_ticks == self._stable_mid_ticks:
            self._candidate_mid_ticks = None
            self._candidate_mid_beats = 0
            return True

        if mid_ticks == self._candidate_mid_ticks:
            self._candidate_mid_beats += 1
        else:
            self._candidate_mid_ticks = mid_ticks
            self._candidate_mid_beats = 1
        if self._candidate_mid_beats <= MID_CONFIRM_BEATS:
            return False

        self._stable_mid_ticks = mid_ticks
        self._candidate_mid_ticks = None
        self._candidate_mid_beats = 0
        return True

    def _reset_mid_confirmation(self) -> None:
        """行情中断后重新建立中间价确认基线。"""
        self._stable_mid_ticks = None
        self._candidate_mid_ticks = None
        self._candidate_mid_beats = 0

    def _pause_quotes(self, reason: str) -> None:
        if not self._market_paused:
            self._log(f"{reason}，暂停报价并撤单。")
            self._market_paused = True
            assert self.mm is not None
            self.mm.clear()
        self._last_tick_ts = None
        self._reset_mid_confirmation()
        self._cancel_all()

    def _pending_orders(self) -> tuple[list[OpenOrder], set[int]]:
        assert self.gw is not None
        rows = self.gw.orders(self.cfg.code)
        for row in rows:
            if row.terminal:
                self._forget_order(row.order_id)
        unseen = self._submitted.keys() - {row.order_id for row in rows}
        return [row for row in rows if not row.terminal], unseen

    def _forget_order(self, order_id: int) -> None:
        """清理已到终态委托的本地跟踪状态。"""
        self._submitted.pop(order_id, None)
        self._cancel_requested.discard(order_id)

    def _effective_sellable_lots(
        self,
        position_lots: float,
        available_lots: float,
        orders: list[OpenOrder],
    ) -> float:
        """把在途卖单冻结的持仓加回可卖容量，供策略生成目标卖价。"""
        frozen = sum(
            max(order.volume - order.traded, 0.0) / self.spec.lot
            for order in orders
            if order.is_buy is False and not order.terminal
        )
        return min(
            max(position_lots, 0.0),
            max(available_lots, 0.0) + frozen,
        )

    def _request_cancel(self, order_id: int) -> bool:
        """每笔委托只发送一次有效撤单请求，失败时允许下轮重试。"""
        if order_id in self._cancel_requested:
            return False
        assert self.gw is not None
        if self.gw.cancel(order_id):
            self._cancel_requested.add(order_id)
            self.state.cancels += 1
            return True
        return False

    def _target_needs_cancel(
        self,
        order: OpenOrder,
        target: float | None,
        now: float | None = None,
    ) -> bool:
        """判断买/卖单的目标价偏离是否达到撤单阈值。

        偏离刚达到阈值时不立刻撤：1 tick 的中价抖动很常见，撤了再挂等于
        把排队位置清零。要求新的目标价持续 ``REPRICE_CONFIRM_SECONDS``
        秒仍未回到原挂单价，才真正撤单；期间价格若回头，计时清零。

        偏离超过 ``reprice_ticks + REPRICE_URGENT_EXTRA_TICKS`` 档时不等
        确认，直接撤——那种幅度已经不属于抖动。
        """
        if order.order_id in self._cancel_requested:
            return True
        if target is None:
            self._reprice_pending.pop(order.is_buy, None)
            return order.is_buy is True

        moment = time.monotonic() if now is None else now
        distance = max(self.cfg.reprice_ticks, 1) * self.spec.tick
        gap = abs(order.price - target)
        if gap + 1e-9 < distance:
            # 目标价回到阈值内，之前的等待作废
            self._reprice_pending.pop(order.is_buy, None)
            return False

        urgent = (max(self.cfg.reprice_ticks, 1) + REPRICE_URGENT_EXTRA_TICKS) * self.spec.tick
        if gap + 1e-9 >= urgent:
            self._reprice_pending.pop(order.is_buy, None)
            return True

        pending = self._reprice_pending.get(order.is_buy)
        if pending is None or abs(pending[0] - target) >= self.spec.tick * 0.5:
            # 第一次看到这个新目标价：开始计时，本轮不撤
            self._reprice_pending[order.is_buy] = (target, moment)
            return False
        if moment - pending[1] < REPRICE_CONFIRM_SECONDS:
            return False
        self._reprice_pending.pop(order.is_buy, None)
        return True

    def _reconcile(
        self,
        quote: Any,
        ts: float,
        *,
        orders: list[OpenOrder] | None = None,
        unseen: set[int] | None = None,
    ) -> None:
        """让策略委托跟随目标价；同价旧单保留队列优先级。"""
        assert self.gw is not None and self.mm is not None
        if orders is None:
            try:
                orders, unseen = self._pending_orders()
            except QmtError as exc:
                self.state.last_error = str(exc)
                return
        elif unseen is None:
            unseen = set()
        occupied: set[bool] = set()
        replacing = bool(unseen)
        for order in orders:
            if order.is_buy is None:
                occupied.update((True, False))
                continue
            occupied.add(order.is_buy)
            target = quote.bid_price if order.is_buy else quote.ask_price
            needs_cancel = self._target_needs_cancel(order, target)
            if needs_cancel:
                replacing = True
                self._request_cancel(order.order_id)
        if replacing:
            return
        for is_buy, price, lots in (
            (True, quote.bid_price, quote.bid_lots),
            (False, quote.ask_price, quote.ask_lots),
        ):
            if self._panic_requested() or self._flag("stop.flag") or not self._fresh(ts):
                return
            if is_buy not in occupied and price is not None and lots > 0:
                volume = int(lots) * self.spec.lot
                if volume >= self.spec.lot:
                    self._submit(is_buy, volume, price)

    def _submit(self, is_buy: bool, volume: int, price: float, remark: str = "l1mm") -> int:
        assert self.gw is not None
        send = self.gw.buy if is_buy else self.gw.sell
        order_id = send(self.cfg.code, volume, price, remark=remark)
        if order_id > 0:
            self.state.orders_sent += 1
            self._submitted[order_id] = time.time()
        return order_id

    def _risk_check(self, tod: int) -> None:
        """持仓与亏损上限。"""
        assert self.gw is not None
        limit_lots = self.cfg.max_position_value / (
            self.spec.lot * max(self.state.target_bid or 1.0, 0.01)
        )
        if abs(self.state.position_lots) > limit_lots:
            self._log(f"持仓 {self.state.position_lots:.0f} 手超上限 {limit_lots:.0f}，只报减仓方向")
        try:
            asset = self.gw.asset()
        except QmtError:
            return
        loss = self.state.day_start_equity - asset["total"]
        if self.cfg.max_day_loss > 0 and loss > self.cfg.max_day_loss:
            self._log(f"当日亏损 {loss:.0f} 元超限，停止交易")
            self.state.stop_reason = f"日亏损 {loss:.0f} 元"
            self._cancel_all()
            raise SystemExit(0)

    # ---------------------------------------------------------------- 工具

    def _cancel_all(self, rounds: int = 10, wait: float = 0.3) -> bool:
        """从柜台复查所有未确认委托，直到全部到达终态。"""
        assert self.gw is not None
        for attempt in range(rounds + 1):
            try:
                orders, unseen = self._pending_orders()
                pending = {order.order_id for order in orders} | unseen
                if not pending:
                    return True
            except Exception as exc:  # noqa: BLE001 - 查询失败也能尝试撤掉本进程已知的订单
                self.state.last_error = str(exc)
                pending = set(self._submitted)
            if attempt == rounds:
                break
            for order_id in pending:
                if order_id > 0 and self.gw.cancel(order_id):
                    self.state.cancels += 1
            time.sleep(wait)
        self.state.last_error = "柜台未确认全部委托已撤或成交"
        self._log(self.state.last_error)
        return False

    def _wait_terminal(self, order_id: int) -> bool:
        """等待退出清仓单确认终态，保留在途的清仓委托。"""
        assert self.gw is not None
        for attempt in range(11):
            with suppress(Exception):
                if any(order.order_id == order_id and order.terminal
                       for order in self.gw.orders(self.cfg.code)):
                    return True
            if attempt < 10:
                time.sleep(0.3)
        self.state.last_error = f"清仓委托 {order_id} 仍待柜台确认"
        self._log(self.state.last_error)
        return False

    def _flatten(self, remark: str) -> int | None:
        """只在撤单已确认、有有效对手价时提交清仓。"""
        assert self.gw is not None
        try:
            pos = self.gw.position(self.cfg.code, require_snapshot=True)
            if pos.available <= 0:
                self._log("当前没有可卖持仓。")
                return 0
            tick = self.gw.tick(self.cfg.code)
            offset = 5 if remark == "panic" else 2
            price = round(tick["bid"] - offset * self.spec.tick, 3)
            if not self._fresh(tick["ts"]) or not 0 < price < math.inf:
                raise QmtError("缺少有效行情，无法提交清仓卖单")
            if remark != "panic" and self._panic_requested():
                return None
            order_id = self._submit(False, int(pos.available), price, remark)
            if order_id <= 0:
                raise QmtError(f"柜台拒绝清仓委托，返回 {order_id}")
            self._log(f"已提交清仓卖单 {int(pos.available)} 份，限价 {price:.3f}，委托号 {order_id}。")
            return order_id
        except Exception as exc:  # noqa: BLE001
            self.state.last_error = str(exc)
            self._log(f"清仓失败，{exc}")
            return None

    def _in_session(self, tod: int) -> bool:
        """是否在连续竞价时段。"""
        return (MORNING_OPEN <= tod < MORNING_CLOSE) or (AFTERNOON_OPEN <= tod < FORCE_FLAT)

    def _flag(self, name: str) -> bool:
        """检查控制开关。"""
        return (self.runtime / name).exists()

    def _log_trade(self, trade: TradeFill) -> None:
        """逐笔记录当前标的的成交，结算时也会补写柜台查到的漏报。"""
        if trade.code != code_with_suffix(self.cfg.code):
            return
        day = datetime.now(CHINA_TIME).date()
        counts = self._fill_counts[day]
        if trade.trade_id and counts[trade.key]:
            return
        counts[trade.key] += 1
        side = {True: "买入", False: "卖出", None: "方向未知"}[trade.is_buy]
        self._log(
            f"成交 | {trade.code} | {side} | 价格 {trade.price:.3f}"
            f" | 数量 {trade.volume:,} | 金额 {trade.amount:,.2f} 元"
            f" | 委托号 {trade.order_id} | 成交号 {trade.trade_id or '—'}"
        )

    def _log(self, message: str) -> None:
        """同时打印并落盘；stdout 断管(父进程退出)不应拖垮策略。"""
        with self._log_lock:
            line = f"[{datetime.now():%H:%M:%S}] {message}"
            with suppress(Exception):  # 控制台断开时继续写文件
                print(line, flush=True)
            with suppress(OSError), (self.runtime / "run.log").open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")

    def _write_status(self) -> None:
        """写状态文件供外部读取。"""
        payload = {
            "code": self.cfg.code,
            "mode": "live",
            "started_at": self.state.started_at,
            "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "stopped": self.state.stopped,
            "stop_reason": self.state.stop_reason,
            "rounds": self.state.rounds,
            "quotes": self.state.quotes,
            "orders_sent": self.state.orders_sent,
            "cancels": self.state.cancels,
            "position_lots": round(self.state.position_lots, 1),
            "sellable_lots": round(self.state.sellable_lots, 1),
            "target_bid": self.state.target_bid,
            "target_ask": self.state.target_ask,
            "last_error": self.state.last_error,
        }
        target = self.runtime / "status.json"
        temporary = self.runtime / f"status.{os.getpid()}.tmp"
        with suppress(OSError):
            temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            temporary.replace(target)
        with suppress(OSError):
            temporary.unlink(missing_ok=True)
