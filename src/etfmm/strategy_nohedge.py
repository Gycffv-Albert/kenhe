# ruff: noqa
# fmt: off
# -*- coding: utf-8 -*-
"""159981 ETF 单腿做市的 MiniQMT xtquant 运行时策略。

策略不依赖 PCF、期货、做空或对冲，仅使用 ETF Tick 行情运行。

CODE_VERSION=159981_NO_HEDGE_QMT_V12_UNCAPPED_EXIT
"""

# 运行时依赖由 etfmm.engine 通过构造参数显式传入，不使用全局注入。
from builtins import abs, any, max, min, round, sum
import bisect
from types import SimpleNamespace
from collections.abc import Iterable, MutableMapping, Sequence
from typing import Any, TypedDict, cast
import datetime as dt
import math

import numpy as np

from etfmm.models import LimitOrderStyle, SubPortfolioConfig


CODE_VERSION = '159981_NO_HEDGE_QMT_V12_UNCAPPED_EXIT'
STRATEGY_TIMEZONE = dt.timezone(dt.timedelta(hours=8))

class CFGType(TypedDict):
    """策略配置项的类型声明。"""

    etf: str
    fee: float
    etf_tick: float
    etf_lot: int
    max_order_notional: float
    max_inventory_notional: float
    max_quote_shares: int
    target_inventory_fraction: float
    inventory_skew_reference_fraction: float
    inventory_skew_bps: float
    minimum_edge_bps: float
    trend_window_seconds: int
    trend_pause_bps: float
    fair_ema_alpha: float
    history_seconds: int
    daily_loss_fraction: float
    drawdown_fraction: float
    process_interval_seconds: float
    exit_process_interval_seconds: float
    record_interval_seconds: float
    diagnostic_interval_seconds: float
    quote_ttl_seconds: float
    exit_order_ttl_seconds: float
    exit_alert_interval_seconds: float
    quote_reprice_seconds: float
    quote_reprice_ticks: int
    cancel_wait_seconds: float
    exit_limit_ticks: int
    quote_max_age_seconds: float
    position_stop_bps: float
    position_stop_seconds: float
    order_query_failure_limit: int
    adverse_selection_enabled: bool
    adverse_markout_horizons: tuple[int, ...]
    adverse_markout_window: int
    adverse_live_window_seconds: float
    adverse_markout_warn_bps: float
    adverse_markout_pause_bps: float
    adverse_markout_max_widen_ticks: int
    adverse_size_floor: float
    adverse_flow_window_seconds: float
    adverse_imbalance_threshold: float
    adverse_ofi_threshold: float
    adverse_flow_confirm_bps: float
    markout_mid_tolerance_seconds: float
    trade_time_future_tolerance_seconds: float
    position_cost_sanity_bps: float
    markout_snapshot_tolerance_seconds: float
    watchdog_cancel_retry_seconds: float
    half_spread_factor: float
    history_grace_seconds: float
    log_throttle_seconds: float
    decision_log_interval_seconds: float
    exit_cancel_alert_attempts: int
    adverse_ofi_clip: float
    adverse_live_markout_weight: float
    before_market_time: str
    break_exit_time: str
    close_exit_time: str
    close_cancel_time: str
    watchdog_start_time: str
    watchdog_morning_end: str
    watchdog_afternoon_start: str
    watchdog_afternoon_end: str
    watchdog_grid_minutes: int
    open_silence_until: str
    quote_open_time: str
    quote_morning_end: str
    quote_afternoon_start: str
    quote_afternoon_end: str
    session_morning_start: str
    session_morning_end: str
    session_afternoon_start: str
    session_afternoon_end: str
    stop_cooldown_seconds: float
    stop_cooldown_max_seconds: float
    stop_resume_max_times: int
    stop_resume_grace_seconds: float
    cancel_confirm_seconds: float
    cancel_max_attempts: int
    stuck_orders_max: int


CFG: CFGType = {
    'etf': '159981.XSHE',
    'fee': 0.0001,
    'etf_tick': 0.001,
    'etf_lot': 100,
    'max_order_notional': 5000.0,
    'max_inventory_notional': 100000.0,
    'max_quote_shares': 30000,
    'target_inventory_fraction': 0.0,
    'inventory_skew_reference_fraction': 0.05,
    'inventory_skew_bps': 18.0,
    'minimum_edge_bps': 1.0,
    'trend_window_seconds': 30,
    'trend_pause_bps': 15.0,
    'fair_ema_alpha': 0.05,
    'history_seconds': 120,
    'daily_loss_fraction': 0.0025,
    'drawdown_fraction': 0.0125,
    # 取值为零时，每个 ETF Tick 都会进入完整决策流程。
    'process_interval_seconds': 0.0,
    'exit_process_interval_seconds': 0.25,
    'record_interval_seconds': 5.0,
    'diagnostic_interval_seconds': 30.0,
    'quote_ttl_seconds': 60.0,
    'exit_order_ttl_seconds': 1.5,
    'exit_alert_interval_seconds': 5.0,
    'quote_reprice_seconds': 2.0,
    'quote_reprice_ticks': 1,
    'cancel_wait_seconds': 0.5,
    'exit_limit_ticks': 1,
    'quote_max_age_seconds': 4.0,
    'position_stop_bps': 50.0,
    'position_stop_seconds': 30.0,
    'order_query_failure_limit': 3,
    'adverse_selection_enabled': True,
    'adverse_markout_horizons': (1, 3, 9, 30, 60),
    'adverse_markout_window': 50,
    'adverse_live_window_seconds': 300.0,
    'adverse_markout_warn_bps': 4.0,
    'adverse_markout_pause_bps': 8.0,
    'adverse_markout_max_widen_ticks': 3,
    'adverse_size_floor': 0.25,
    'adverse_flow_window_seconds': 30.0,
    'adverse_imbalance_threshold': 0.5,
    'adverse_ofi_threshold': 2.0,
    'adverse_flow_confirm_bps': 4.0,
    'markout_mid_tolerance_seconds': 2.0,
    # 成交回报时间戳超前容差：柜台时钟可能比本地快若干秒，超前在此范围内的
    # 成交按“刚成交”处理，不整笔丢弃，否则成交账本会长期为空。
    'trade_time_future_tolerance_seconds': 30.0,
    # 持仓成本合理性上限（基点）：QMT 返回的 avg_price 可能是账户级混合成本，
    # 偏离现价超过该比例时判定失真，不用它触发持仓止损。
    'position_cost_sanity_bps': 3000.0,
    'markout_snapshot_tolerance_seconds': 2.0,
    'watchdog_cancel_retry_seconds': 2.0,
    'half_spread_factor': 0.5,
    'history_grace_seconds': 60.0,
    'log_throttle_seconds': 5.0,
    # 同一决策原因（如订单查询阻塞）持续存在时的重复提醒间隔。
    'decision_log_interval_seconds': 60.0,
    'exit_cancel_alert_attempts': 3,
    'adverse_ofi_clip': 3.0,
    'adverse_live_markout_weight': 0.5,
    'before_market_time': '09:10',
    'break_exit_time': '11:25',
    'close_exit_time': '14:45',
    'close_cancel_time': '14:55',
    'watchdog_start_time': '09:16',
    'watchdog_morning_end': '11:30',
    'watchdog_afternoon_start': '13:01',
    'watchdog_afternoon_end': '15:00',
    'watchdog_grid_minutes': 1,
    'open_silence_until': '09:31',
    'quote_open_time': '09:31',
    'quote_morning_end': '11:25',
    'quote_afternoon_start': '13:31',
    'quote_afternoon_end': '14:45',
    'session_morning_start': '09:15',
    'session_morning_end': '11:30',
    'session_afternoon_start': '13:00',
    'session_afternoon_end': '15:00',
    # 风控停机后的冷却恢复：到点解除只减仓，冷却逐次翻倍并限制次数，
    # 避免一次触发把当日剩余时段完全锁死。
    'stop_cooldown_seconds': 300.0,
    'stop_cooldown_max_seconds': 1800.0,
    'stop_resume_max_times': 6,
    'stop_resume_grace_seconds': 120.0,
    # 撤单确认：发出后等待券商回报，期间不重发；多次无效后判定券商撤单
    # 失效，忽略该委托继续报价（模拟环境常见）。
    'cancel_confirm_seconds': 3.0,
    'cancel_max_attempts': 3,
    'stuck_orders_max': 3,
}

def configure(params: dict[str, Any] | None = None) -> None:
    """应用来自 config/settings.yaml 的参数覆盖。

    Args:
        params: 需要覆盖的配置项；为空时不改动默认值。
    """
    if not params:
        return
    writable = cast("MutableMapping[str, Any]", CFG)
    for key, value in params.items():
        if key in CFG:
            writable[key] = value


def _clock(context: Any):
    value = context.current_dt
    return dt.datetime(
        int(value.year),
        int(value.month),
        int(value.day),
        int(value.hour),
        int(value.minute),
        int(value.second),
        int(value.microsecond),
    )

def _position(context: Any):
    positions = context.subportfolios[0].long_positions
    return positions.get(CFG['etf'])

def _tick_value(tick: Any, names: tuple[str, ...], default: Any =None):
    for name in names:
        if hasattr(tick, name):
            return getattr(tick, name)
        try:
            if name in tick:
                return tick[name]
        except (TypeError, KeyError):
            pass
    return default

def _finite(value: Any):
    try:
        number = float(value)
        return number if np.isfinite(number) else None
    except (TypeError, ValueError):
        return None

def _cfg_time(key: str):
    parts = str(cast("dict[str, Any]", CFG)[key]).split(':')
    seconds = int(parts[2]) if len(parts) > 2 else 0
    return dt.time(int(parts[0]), int(parts[1]), seconds)

def _round_price(price: float, buy: bool):
    tick = CFG['etf_tick']
    units = (
        math.floor(price / tick + 1e-9)
        if buy
        else math.ceil(price / tick - 1e-9)
    )
    return round(units * tick, 6)

def _max_order_qty(price: float):
    if price <= 0:
        return 0
    return min(int(CFG['max_order_notional'] / price), CFG['max_quote_shares'])

def _coerce_datetime(value: Any, fallback: Any):
    if value is None:
        return fallback
    parsed = None
    if isinstance(value, dt.datetime):
        parsed = value
    elif hasattr(value, 'to_pydatetime'):
        try:
            parsed = value.to_pydatetime()
        except Exception:
            pass
    if parsed is None and isinstance(value, (int, float)):
        stamp = float(value)
        if abs(stamp) > 1e11:
            stamp /= 1000.0
        try:
            parsed = dt.datetime.fromtimestamp(
                stamp,
                tz=STRATEGY_TIMEZONE,
            ).replace(tzinfo=None)
        except (OverflowError, OSError, ValueError):
            return fallback
    if parsed is None:
        try:
            parsed = dt.datetime.fromisoformat(
                str(value).replace('Z', '+00:00')
            )
        except (TypeError, ValueError):
            return fallback
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone(STRATEGY_TIMEZONE).replace(tzinfo=None)
    return parsed

def _mid_history_keep_seconds():
    horizons = tuple(
        int(value) for value in CFG['adverse_markout_horizons']
    )
    return max(
        max(horizons) if horizons else CFG['adverse_markout_horizons'][-1],
        int(CFG['adverse_live_window_seconds']),
    )+CFG['history_grace_seconds']

def _trade_values(raw: Any) -> list[Any]:
    if raw is None:
        return []
    if hasattr(raw, 'values'):
        return list(raw.values())
    return list(raw)

def _markout_bps(side: str, fill_price: float, mid_price: float):
    if fill_price <= 0 or mid_price <= 0:
        return 0.0
    direction = 1.0 if side == 'buy' else -1.0
    return direction*(mid_price-fill_price)/fill_price*10000.0

def _weighted_mean(values: Sequence[tuple[float, Any]]) -> float | None:
    total_weight = sum(max(0.0, float(weight)) for _, weight in values)
    if total_weight <= 0:
        return None
    return sum(value*max(0.0, float(weight))
               for value, weight in values)/total_weight

def _adverse_widen_ticks(risk_bps: float):
    warn = float(CFG['adverse_markout_warn_bps'])
    pause = float(CFG['adverse_markout_pause_bps'])
    if risk_bps <= warn:
        return 0
    ratio = (risk_bps-warn)/max(pause-warn, 1e-9)
    return min(
        int(CFG['adverse_markout_max_widen_ticks']),
        int(math.floor(
            ratio*CFG['adverse_markout_max_widen_ticks']+0.5
        )),
    )


class StrategyState(SimpleNamespace):
    """策略运行期状态。字段由 initialize() 建立，生命周期与策略实例一致。"""

    latest: dict[str, Any]
    exit_reason: str | None
    forced_exit: bool
    day_start: float
    position_stop_active: bool
    day_stop: bool
    cancel_until: dict[Any, Any]
    history: list[Any]
    global_stop: bool
    fair: float | None
    position_stop_since: Any
    peak_equity: float
    exit_started_at: Any
    exit_last_alert_at: Any
    exit_cancel_attempts: int
    adverse_ofi_history: list[Any]
    orders: dict[Any, Any]
    order_query_failures: int
    exit_blocked_since: Any
    trade_query_failures: int
    model_ready_logged: bool
    last_record_at: Any
    last_process_at: Any
    last_diagnostic_at: Any
    last_adverse_diag_at: Any
    watchdog_last_cancel_at: Any
    seen_codes: set[str]
    runtime_feed_stalled: bool
    feed_quote_paused: bool
    internal_qty: int
    internal_cost: float
    position_cost_suspect: bool
    trade_time_clamped_logged: bool
    feed_stall_cancelled: bool
    quote_session: str | None
    order_query_unknown: bool
    mid_history: list[Any]
    last_trade_query_error_at: Any
    last_order_query_ok: bool
    last_date: str | None
    known_orders: dict[Any, Any]
    exit_submitted: bool
    adverse_last_inventory: int
    adverse_book: Any
    seen_trade_ids: set[Any]
    last_submitted_price: dict[Any, Any]
    last_open_orders: list[Any]
    invalid_tick_count: int
    decision_state: dict[Any, Any]
    adverse_state: Any
    adverse_fill_events: list[Any]
    last_order_query_error: str | None
    unresolved_trade_ids: set[Any]
    last_order_query_error_at: Any
    last_order_history_error_at: Any
    day_stop_since: Any
    global_stop_since: Any
    stop_resume_count: int
    stop_cooldown_seconds: float
    stop_grace_until: Any
    cancel_attempts: dict[Any, Any]
    stuck_orders: set[Any]


class NoHedgeStrategy:
    """159981 单腿 ETF 做市策略（显式依赖，无全局注入）。

    构造时传入行情上下文与交易网关，状态存放在 ``self.state``。
    """

    ctx: Any
    log: Any
    order: Any
    cancel_order: Any
    run_daily: Any
    subscribe: Any
    get_open_orders: Any
    get_orders: Any
    get_trades: Any
    record: Any
    set_subportfolios: Any
    state: StrategyState

    def __init__(self, context: Any, gateway: Any) -> None:
        self.ctx = context
        self.state = StrategyState()
        for name in (
            "order", "cancel_order", "run_daily", "subscribe",
            "get_open_orders", "get_orders", "get_trades", "record",
            "set_subportfolios", "log",
        ):
            setattr(self, name, getattr(gateway, name))


    def initialize(self):
        """初始化策略状态和每日调度。

        Raises:
            ValueError: 运行频率不是 Tick 时抛出。
        """
        frequency = getattr(getattr(self.ctx, 'run_params', None), 'frequency', None)
        if frequency != 'tick':
            raise ValueError('请选择 Tick 行情')
        cash = float(self.ctx.portfolio.starting_cash)
        self.set_subportfolios([
            SubPortfolioConfig(cash=cash, type='stock'),
        ])

        self.state.last_date = None
        self.state.last_process_at = None
        self.state.last_record_at = None
        self.state.last_diagnostic_at = None
        self.state.day_start = cash
        self.state.peak_equity = cash
        self.state.day_stop = False
        self.state.global_stop = False
        self.state.forced_exit = False
        self.state.exit_reason = None
        self.state.day_stop_since = None
        self.state.global_stop_since = None
        self.state.stop_resume_count = 0
        self.state.stop_cooldown_seconds = CFG['stop_cooldown_seconds']
        self.state.stop_grace_until = None
        self.state.cancel_attempts = {}
        self.state.stuck_orders = set()
        self.state.quote_session = None
        self.state.history = []
        self.state.fair = None
        self.state.latest = {}
        self.state.orders = {}
        self.state.cancel_until = {}
        self.state.seen_codes = set()
        self.state.model_ready_logged = False
        self.state.exit_started_at = None
        self.state.exit_blocked_since = None
        self.state.exit_last_alert_at = None
        self.state.runtime_feed_stalled = False
        self.state.feed_quote_paused = False
        self.state.feed_stall_cancelled = False
        self.state.internal_qty = 0
        self.state.internal_cost = 0.0
        self.state.position_cost_suspect = False
        self.state.trade_time_clamped_logged = False
        self.state.last_open_orders = []
        self.state.known_orders = {}
        self.state.order_query_failures = 0
        self.state.order_query_unknown = False
        self.state.last_order_query_ok = False
        self.state.position_stop_since = None
        self.state.position_stop_active = False
        self.state.exit_cancel_attempts = 0
        self.state.adverse_last_inventory = self._etf_qty()
        self.state.adverse_fill_events = []
        self.state.mid_history = []
        self.state.seen_trade_ids = set()
        self.state.trade_query_failures = 0
        self.state.last_trade_query_error_at = None
        self.state.adverse_book = None
        self.state.adverse_ofi_history = []
        self.state.last_submitted_price = {'buy': None, 'sell': None}
        self.state.last_adverse_diag_at = None
        self.state.adverse_state = None
        self.state.watchdog_last_cancel_at = None
        self.state.decision_state = {}
        self.state.exit_submitted = False
        self.state.invalid_tick_count = 0

        self._subscribe_codes([CFG['etf']])
        self.run_daily(
            self._before_market,
            time=CFG['before_market_time'],
            reference_security=CFG['etf'],
        )
        self.run_daily(
            self._request_break_exit,
            time=CFG['break_exit_time'],
            reference_security=CFG['etf'],
        )
        self.run_daily(
            self._request_close_exit,
            time=CFG['close_exit_time'],
            reference_security=CFG['etf'],
        )
        self.run_daily(
            self._cancel_for_close,
            time=CFG['close_cancel_time'],
            reference_security=CFG['etf'],
        )
        for watchdog_time in self._watchdog_times():
            self.run_daily(
                self._feed_watchdog,
                time=watchdog_time,
                reference_security=CFG['etf'],
            )
        self.log.info(
            'STRATEGY_START 策略启动 CODE_VERSION=%s venue=QMT assets=ETF_ONLY '
            'futures=NONE pcf=NONE soft_inventory=OFF '
            'max_inventory_notional=%.2f max_order_notional=%.2f exit_notional_cap=OFF',
            CODE_VERSION,
            CFG['max_inventory_notional'],
            CFG['max_order_notional'],
        )

    def _decision_log(
        self,
        key: str | tuple[str, str],
        reason: str | None,
        message: str,
        *args: Any,
        level: str = 'info',
        repeat_seconds: float | None = None,
    ) -> None:
        """只在决策原因变化时输出日志，必要时按间隔重复提醒。

        Args:
            key: 决策点标识，同一关键点共用一个状态槽。
            reason: 当前决策原因；与上次相同时默认不再输出。
            message: 百分号格式化的日志模板。
            *args: 日志模板参数。
            level: ``info``/``warning``/``error``。
            repeat_seconds: 原因不变时的重复提醒间隔；None 表示不重复。
        """
        state = getattr(self.state, 'decision_state', None)
        if state is None:
            state = {}
            self.state.decision_state = state
        now_wall = dt.datetime.now()
        previous = state.get(key)
        if previous is not None:
            previous_reason, previous_at = previous
            if previous_reason == reason:
                if repeat_seconds is None:
                    return
                if (now_wall-previous_at).total_seconds() < repeat_seconds:
                    return
        state[key] = (reason, now_wall)
        writer = {
            'warning': self.log.warn,
            'error': self.log.error,
        }.get(level, self.log.info)
        writer(message, *args)

    def _reset_decision(self, *keys: Iterable[str]):
        """清除决策日志状态，使下一次进入该状态时重新输出。"""
        state = getattr(self.state, 'decision_state', None)
        if not state:
            return
        for key in keys:
            state.pop(key, None)

    def _subscribe_codes(self, codes: Sequence[str]):
        for code in codes:
            self.subscribe(code, 'tick')

    def before_trading_start(self):
        """在每个交易日开始前重置策略状态。"""
        self._start_day()

    def _before_market(self):
        self._start_day()
        self._subscribe_codes([CFG['etf']])

    def _start_day(self):
        now = _clock(self.ctx)
        day = now.strftime('%Y-%m-%d')
        if self.state.last_date == day:
            return
        self.state.last_date = day
        self.state.last_process_at = None
        self.state.last_record_at = None
        self.state.last_diagnostic_at = None
        self.state.day_stop = False
        self.state.forced_exit = False
        self.state.exit_reason = None
        self.state.quote_session = None
        self.state.history = []
        self.state.fair = None
        self.state.latest = {}
        self.state.orders = {}
        self.state.cancel_until = {}
        self.state.seen_codes = set()
        self.state.model_ready_logged = False
        self.state.exit_started_at = None
        self.state.exit_blocked_since = None
        self.state.exit_last_alert_at = None
        self.state.runtime_feed_stalled = False
        self.state.feed_quote_paused = False
        self.state.feed_stall_cancelled = False
        self.state.internal_qty = 0
        self.state.internal_cost = 0.0
        self.state.position_cost_suspect = False
        self.state.trade_time_clamped_logged = False
        self.state.last_open_orders = []
        self.state.known_orders = {}
        self.state.order_query_failures = 0
        self.state.order_query_unknown = False
        self.state.last_order_query_ok = False
        self.state.position_stop_since = None
        self.state.position_stop_active = False
        self.state.exit_cancel_attempts = 0
        self.state.adverse_last_inventory = self._etf_qty()
        self.state.adverse_fill_events = []
        self.state.mid_history = []
        self.state.seen_trade_ids = set()
        self.state.trade_query_failures = 0
        self.state.last_trade_query_error_at = None
        self.state.adverse_book = None
        self.state.adverse_ofi_history = []
        self.state.last_submitted_price = {'buy': None, 'sell': None}
        self.state.last_adverse_diag_at = None
        self.state.adverse_state = None
        self.state.watchdog_last_cancel_at = None
        self.state.decision_state = {}
        self.state.exit_submitted = False
        self.state.invalid_tick_count = 0
        self.state.day_stop_since = None
        self.state.global_stop_since = None
        self.state.stop_resume_count = 0
        self.state.stop_cooldown_seconds = CFG['stop_cooldown_seconds']
        self.state.stop_grace_until = None
        self.state.cancel_attempts = {}
        self.state.stuck_orders = set()
        self.state.day_start = float(self.ctx.portfolio.total_value)
        # 回撤熔断按“当日能否自动恢复：否”设计：峰值与 global_stop 每日重置，
        # 否则一次 1.25% 峰值回撤会让策略此后每天开市即只减仓，直到重启进程。
        self.state.peak_equity = self.state.day_start
        self.state.global_stop = False
        q = self._etf_qty()
        if q:
            self.state.day_stop = True
            self.state.day_stop_since = now
            self.state.forced_exit = True
            self.state.exit_reason = 'carry'
            self.log.warn(
                '%s ETF_CARRY_INVENTORY 检测到隔夜ETF库存 q=%d sellable=%d；'
                '今天只减仓，不新开买入。',
                now.strftime('%H:%M:%S'),
                q,
                self._sellable(),
            )
        self.log.info(
            '%s ETF_ONLY 日启动 day_start=%.2f available_cash=%.2f q=%d '
            'global_stop=%s',
            day,
            self.state.day_start,
            float(self.ctx.portfolio.available_cash),
            q,
            self.state.global_stop,
        )

    def _etf_qty(self):
        position = _position(self.ctx)
        return int(position.total_amount) if position is not None else 0

    def _sellable(self):
        position = _position(self.ctx)
        if position is None:
            return 0
        return max(0, int(position.closeable_amount))

    def _store_tick(self, tick: Any, now: dt.datetime | None = None):
        bid = _finite(_tick_value(tick, ('b1_p', 'bid1_price', 'bidPrice')))
        ask = _finite(_tick_value(tick, ('a1_p', 'ask1_price', 'askPrice')))
        # 双边有效盘口直接接受；单边盘口（涨跌停）与停牌 Tick 也接受，
        # 缺失边记 0 交由 _quote_unavailable_reason 拦截报价，
        # 否则涨跌停/停牌期间行情中断会误触发看门狗与撤单。
        if (
            bid is None
            or ask is None
            or bid < 0
            or ask < 0
            or (bid <= 0 and ask <= 0)
            or (bid > 0 and ask > 0 and ask < bid)
        ):
            count = int(getattr(self.state, 'invalid_tick_count', 0)) + 1
            self.state.invalid_tick_count = count
            if count == 1 or count % 200 == 0:
                stamp = now or self._clock_from_tick(tick) or dt.datetime.now()
                self.log.warn(
                    '%s ETF_TICK_INVALID 无效盘口 Tick 已忽略 count=%d bid=%s ask=%s',
                    stamp.strftime('%H:%M:%S'),
                    count,
                    bid,
                    ask,
                )
            return
        last = _finite(
            _tick_value(tick, ('current', 'last_price', 'lastPrice'))
        )
        if last is None or last <= 0:
            last = (
                (bid + ask) / 2.0
                if bid > 0 and ask > 0
                else max(bid, ask)
            )
        if last <= 0:
            return
        tick_at = self._clock_from_tick(tick)
        self.state.latest = {
            'bid': bid,
            'ask': ask,
            'last': last,
            'bid_volume': max(
                0.0,
                float(
                    _finite(
                        _tick_value(tick, ('b1_v', 'bid1_volume', 'bidVol'))
                    )
                    or 0.0
                ),
            ),
            'ask_volume': max(
                0.0,
                float(
                    _finite(
                        _tick_value(tick, ('a1_v', 'ask1_volume', 'askVol'))
                    )
                    or 0.0
                ),
            ),
            'dt': tick_at,
            'event_at': tick_at,
            'received_wall_at': dt.datetime.now(),
            'high_limit': _finite(
                _tick_value(
                    tick,
                    ('high_limit', 'highLimit', 'limit_up', 'up_limit'),
                )
            ),
            'low_limit': _finite(
                _tick_value(
                    tick,
                    ('low_limit', 'lowLimit', 'limit_down', 'down_limit'),
                )
            ),
            'paused': bool(_tick_value(tick, ('paused',), False)),
        }

    def _clock_from_tick(self, tick: Any):
        value = _tick_value(tick, ('dt', 'time', 'datetime'))
        return _coerce_datetime(value, None)

    def _quote_age_seconds(self, now: dt.datetime):
        if not self.state.latest:
            return float('inf')
        event_at = self.state.latest.get('event_at')
        if event_at is None:
            return float('inf')
        event_age = max(0.0, (now-event_at).total_seconds())
        received_wall_at = self.state.latest.get('received_wall_at')
        wall_age = (
            max(0.0, (dt.datetime.now()-received_wall_at).total_seconds())
            if received_wall_at is not None
            else event_age
        )
        return max(event_age, wall_age)

    def _quote_unavailable_reason(self, now: dt.datetime):
        """返回当前不可报价的原因；行情可用时返回 None。"""
        if not self.state.latest:
            return 'missing'
        if self.state.latest.get('paused'):
            return 'paused'
        if (
            float(self.state.latest.get('bid', 0.0)) <= 0
            or float(self.state.latest.get('ask', 0.0)) <= 0
        ):
            # 单边盘口（涨跌停/停牌）：保留行情观测但禁止双边报价。
            return 'book'
        if self._quote_age_seconds(now) > CFG['quote_max_age_seconds']:
            return 'stale'
        return None

    def _fresh_quote(self, now: dt.datetime):
        return self._quote_unavailable_reason(now) is None

    def _tick_code(self, tick: Any):
        value = _tick_value(tick, ('code', 'security', 'symbol'), '')
        return str(value).upper()

    def _watchdog_times(self):
        values = []
        step = dt.timedelta(minutes=CFG['watchdog_grid_minutes'])
        for start, end in (
            (_cfg_time('watchdog_start_time'), _cfg_time('watchdog_morning_end')),
            (_cfg_time('watchdog_afternoon_start'), _cfg_time('watchdog_afternoon_end')),
        ):
            cursor = dt.datetime.combine(dt.date(2000, 1, 1), start)
            boundary = dt.datetime.combine(dt.date(2000, 1, 1), end)
            while cursor < boundary:
                values.append(cursor.strftime('%H:%M'))
                cursor += step
        return tuple(values)

    def _feed_watchdog(self):
        now = _clock(self.ctx)
        if not self._session(now):
            return
        if not self._quote_window(now) and not self.state.forced_exit:
            return
        if not self.state.latest:
            if now.time() < _cfg_time('open_silence_until'):
                return
            age = float('inf')
        else:
            age = self._quote_age_seconds(now)
        if age <= CFG['quote_max_age_seconds']:
            return
        if not getattr(self.state, 'runtime_feed_stalled', False):
            self.state.runtime_feed_stalled = True
            self.log.error(
                '%s FEED_WATCHDOG_STALL 行情看门狗检测到停滞 '
                'age=%.3fs max=%.3fs；开始重试撤单。',
                now.strftime('%H:%M:%S'),
                age,
                CFG['quote_max_age_seconds'],
            )
        last_cancel = getattr(self.state, 'watchdog_last_cancel_at', None)
        if (
            last_cancel is None
            or (now-last_cancel).total_seconds()
            >= CFG['watchdog_cancel_retry_seconds']
        ):
            self.state.watchdog_last_cancel_at = now
            self._cancel_all(etf_only=True)

    def _session(self, clock: dt.datetime):
        value = clock.time()
        return (
            _cfg_time('session_morning_start') <= value < _cfg_time('session_morning_end')
            or _cfg_time('session_afternoon_start') <= value < _cfg_time('session_afternoon_end')
        )

    def _quote_window(self, clock: dt.datetime):
        value = clock.time()
        return (
            _cfg_time('quote_open_time') <= value < _cfg_time('quote_morning_end')
            or _cfg_time('quote_afternoon_start') <= value < _cfg_time('quote_afternoon_end')
        )

    def _request_break_exit(self):
        self.state.forced_exit = True
        self.state.exit_reason = self.state.exit_reason or 'session_break'
        self.log.warn(
            '%s ETF_BREAK_EXIT 午间退出窗口 q=%d sellable=%d reason=%s；只减仓。',
            _clock(self.ctx).strftime('%H:%M:%S'),
            self._etf_qty(),
            self._sellable(),
            self.state.exit_reason,
        )

    def _request_close_exit(self):
        self.state.forced_exit = True
        self.state.exit_reason = self.state.exit_reason or 'close'
        self.log.warn(
            '%s ETF_CLOSE_EXIT 尾盘退出窗口 q=%d sellable=%d reason=%s；只减仓。',
            _clock(self.ctx).strftime('%H:%M:%S'),
            self._etf_qty(),
            self._sellable(),
            self.state.exit_reason,
        )

    def _cancel_for_close(self):
        self._cancel_all()

    def _normalize_orders(self, raw: Any):
        if raw is None:
            raise RuntimeError('订单查询返回空对象')
        orders = []
        if hasattr(raw, 'items'):
            for key, order in raw.items():
                if self._order_id(order, None) is None:
                    try:
                        order.order_id = key
                    except Exception:
                        pass
                orders.append(order)
        elif hasattr(raw, 'values'):
            orders = list(raw.values())
        else:
            orders = list(raw)
        known = getattr(self.state, 'known_orders', None)
        if known is None:
            known = {}
            self.state.known_orders = known
        for order in orders:
            order_id = self._order_id(order, None)
            if order_id is not None:
                known[order_id] = order
        return orders

    def _open_orders(self, include_stuck: bool = False):
        try:
            raw = self.get_open_orders()
            orders = self._normalize_orders(raw)
        except Exception as exc:
            self.state.last_order_query_ok = False
            self.state.last_order_query_error = str(exc) or type(exc).__name__
            self.state.order_query_failures = int(
                getattr(self.state, 'order_query_failures', 0)
            ) + 1
            if self.state.order_query_failures >= CFG['order_query_failure_limit']:
                self.state.order_query_unknown = True
            last_log = getattr(self.state, 'last_order_query_error_at', None)
            now_wall = dt.datetime.now()
            if (last_log is None
                    or (now_wall-last_log).total_seconds()
                    >= CFG['log_throttle_seconds']):
                self.log.error(
                    'ETF_ORDER_QUERY_FAILED 订单查询失败 count=%d error=%s；'
                    '继续使用上次订单快照',
                    self.state.order_query_failures,
                    exc,
                )
                self.state.last_order_query_error_at = now_wall
            return list(getattr(self.state, 'last_open_orders', []))
        previous_failures = int(getattr(self.state, 'order_query_failures', 0))
        previous_unknown = bool(getattr(self.state, 'order_query_unknown', False))
        self.state.order_query_failures = 0
        self.state.order_query_unknown = False
        self.state.last_order_query_ok = True
        self.state.last_order_query_error = None
        self.state.last_open_orders = list(orders)
        if not include_stuck and self.state.stuck_orders:
            # 撤单确认失效的委托不再参与报价与撤单判断，否则每 tick 都会
            # 重试撤单并永久占用报价额度。
            orders = [
                order
                for order in orders
                if self._order_id(order, None) not in self.state.stuck_orders
            ]
        if previous_failures or previous_unknown:
            self.log.warn(
                '%s ETF_ORDER_QUERY_RECOVERED 订单查询恢复 failures=%d '
                'unknown=%s open=%d；报价限制解除。',
                dt.datetime.now().strftime('%H:%M:%S'),
                previous_failures,
                previous_unknown,
                len(orders),
            )
        return orders

    def _open_orders_snapshot(self, include_stuck: bool = False):
        orders = self._open_orders(include_stuck=include_stuck)
        return orders, bool(getattr(self.state, 'last_order_query_ok', False))

    def _all_orders(self):
        try:
            raw = self.get_orders()
            orders = self._normalize_orders(raw)
        except Exception as exc:
            last_log = getattr(self.state, 'last_order_history_error_at', None)
            now_wall = dt.datetime.now()
            if (
                last_log is None
                or (now_wall-last_log).total_seconds()
                >= CFG['log_throttle_seconds']
            ):
                self.log.error(
                    'ETF_ORDER_HISTORY_QUERY_FAILED 历史订单查询失败 error=%s；'
                    '成交方向可能暂时无法确定。',
                    exc,
                )
                self.state.last_order_history_error_at = now_wall
            return list(getattr(self.state, 'known_orders', {}).values())
        return orders

    def _order_map(self):
        values = {}
        for order in self._all_orders():
            order_id = self._order_id(order, None)
            if order_id is not None:
                values[order_id] = order
        for order in self._open_orders():
            order_id = self._order_id(order, None)
            if order_id is not None:
                values[order_id] = order
        return values

    def _order_security(self, order: Any):
        return str(_tick_value(
            order,
            ('security', 'symbol', 'stock_code'),
            '',
        )).upper()

    def _order_is_buy(self, order: Any):
        value = _tick_value(order, ('is_buy',), None)
        if value is not None:
            return bool(value)
        side = str(_tick_value(order, ('side', 'order_side'), '')).upper()
        return side in ('BUY', 'BID', 'LONG', 'OPEN_LONG')

    def _order_remaining(self, order: Any):
        remaining = _finite(_tick_value(order, ('remaining',), None))
        if remaining is not None:
            return max(0, int(remaining))
        amount = _finite(_tick_value(order, ('amount', 'quantity'), None))
        filled = _finite(_tick_value(order, ('filled', 'traded_volume'), 0))
        if amount is None:
            return 0
        return max(0, int(amount)-int(filled or 0))

    def _order_limit(self, order: Any):
        return _finite(_tick_value(
            order,
            ('limit_price', 'price', 'order_price'),
            None,
        ))

    def _order_id(self, order: Any, default: Any =-1):
        value = _tick_value(order, ('order_id', 'id'), default)
        if value is None:
            return default
        try:
            return int(value)
        except (TypeError, ValueError):
            return default

    def _remember(self, order: Any, now: dt.datetime, limit: float):
        if order is None:
            return
        order_id = self._order_id(order, None)
        if order_id is not None:
            self.state.known_orders[int(order_id)] = order
            self.state.orders[int(order_id)] = (now, float(limit))

    def _cleanup_orders(self, now: dt.datetime):
        orders, query_ok = self._open_orders_snapshot(include_stuck=True)
        if not query_ok:
            return
        active = {self._order_id(order) for order in orders}
        for order_id in list(self.state.orders):
            if order_id not in active:
                del self.state.orders[order_id]
        for order_id in list(self.state.cancel_until):
            if order_id not in active and now >= self.state.cancel_until[order_id]:
                del self.state.cancel_until[order_id]
        # 委托真正结束后清除撤单计数与卡单标记，避免集合无限增长。
        for order_id in list(self.state.cancel_attempts):
            if order_id not in active:
                self.state.cancel_attempts.pop(order_id, None)
        for order_id in list(self.state.stuck_orders):
            if order_id not in active:
                self.state.stuck_orders.discard(order_id)

    def _cancel_all(self, etf_only: bool =False):
        targets = []
        for order in list(self._open_orders()):
            if etf_only and self._order_security(order) != CFG['etf']:
                continue
            targets.append(order)
        if targets:
            self._decision_log(
                'cancel_all',
                '%s:%d' % (bool(etf_only), len(targets)),
                'ETF_CANCEL_ALL 撤销全部挂单 etf_only=%s count=%d',
                etf_only,
                len(targets),
                repeat_seconds=CFG['decision_log_interval_seconds'],
            )
        for order in targets:
            try:
                self.cancel_order(order)
            except Exception as exc:
                self.log.error(
                    'ETF_CANCEL_FAILED 撤单失败 order_id=%s error=%s',
                    self._order_id(order),
                    exc,
                )

    def _risk_stop(self):
        now = _clock(self.ctx)
        if self.state.stop_grace_until is not None:
            if now < self.state.stop_grace_until:
                # 刚恢复的宽限期内不重复触发，否则恢复后下一 Tick 立刻再停。
                return False
            self.state.stop_grace_until = None
        equity = float(self.ctx.portfolio.total_value)
        self.state.peak_equity = max(self.state.peak_equity, equity)
        if not self.state.day_stop and equity <= self.state.day_start * (1.0 - CFG['daily_loss_fraction']):
            self.state.day_stop = True
            self.state.day_stop_since = now
            self.state.exit_reason = self.state.exit_reason or 'daily_loss'
            self.log.error(
                '%s ETF_DAY_STOP 触发当日亏损停止 equity=%.2f day_start=%.2f '
                'loss_bp=%.1f limit=%.2f；转为只减仓。',
                _clock(self.ctx).strftime('%H:%M:%S'),
                equity,
                self.state.day_start,
                (equity/self.state.day_start-1.0)*10000.0,
                self.state.day_start * (1.0 - CFG['daily_loss_fraction']),
            )
        if not self.state.global_stop and equity <= self.state.peak_equity * (1.0 - CFG['drawdown_fraction']):
            self.state.global_stop = True
            self.state.global_stop_since = now
            self.state.exit_reason = self.state.exit_reason or 'drawdown'
            self.log.error(
                '%s ETF_DRAWDOWN_STOP 触发回撤停止 equity=%.2f peak=%.2f '
                'drawdown_bp=%.1f limit=%.2f；转为只减仓。',
                _clock(self.ctx).strftime('%H:%M:%S'),
                equity,
                self.state.peak_equity,
                (equity/self.state.peak_equity-1.0)*10000.0,
                self.state.peak_equity * (1.0 - CFG['drawdown_fraction']),
            )
        if self.state.day_stop or self.state.global_stop:
            self.state.forced_exit = True
        return self.state.day_stop or self.state.global_stop

    def _maybe_resume_operational_exit(self, stopped: bool, now: dt.datetime):
        if (
            stopped
            or not self.state.forced_exit
            or self.state.exit_reason not in (
                'position_stop',
                'session_break',
            )
            or not self._quote_window(now)
            or self._etf_qty() > 0
            or self._open_orders()
        ):
            return False
        previous_reason = self.state.exit_reason
        self.state.forced_exit = False
        self.state.exit_reason = None
        self.state.position_stop_since = None
        self.state.position_stop_active = False
        self.log.info(
            '%s ETF_OPERATIONAL_EXIT_CLEARED 操作型退出已解除 reason=%s；恢复报价。',
            now.strftime('%H:%M:%S'),
            previous_reason,
        )
        return True

    def _maybe_resume_from_stop(self, now: dt.datetime) -> bool:
        """风控停机冷却到点后恢复报价。

        日损、回撤、隔夜库存和库存硬上限都会把当日切到只减仓；若一次触发
        就锁死到收盘，一次行情抖动会让剩下半天完全停摆。这里在清仓完成、
        无挂单且冷却到期后解除，冷却逐次翻倍并限制恢复次数，避免同一风险
        反复触发。

        Args:
            now: 当前策略时间。

        Returns:
            True 表示仍处于停止状态，False 表示已恢复报价。
        """
        if not (self.state.day_stop or self.state.global_stop):
            return False
        since = self.state.day_stop_since or self.state.global_stop_since
        if since is None:
            return False
        if self.state.stop_resume_count >= CFG['stop_resume_max_times']:
            self._decision_log(
                'stop_resume',
                'exhausted',
                '%s ETF_STOP_RESUME_EXHAUSTED 当日恢复次数已用尽 times=%d；'
                '保持只减仓到收盘。',
                now.strftime('%H:%M:%S'),
                self.state.stop_resume_count,
                repeat_seconds=CFG['decision_log_interval_seconds'],
            )
            return True
        elapsed = (now-since).total_seconds()
        if elapsed < self.state.stop_cooldown_seconds:
            return True
        try:
            has_orders = bool(self._open_orders(include_stuck=True))
        except Exception:
            # 委托状态不可确认时不能恢复报价。
            has_orders = True
        if has_orders or self._etf_qty() > 0 or not self._quote_window(now):
            return True
        previous_reason = self.state.exit_reason
        self.state.day_stop = False
        self.state.global_stop = False
        self.state.forced_exit = False
        self.state.exit_reason = None
        self.state.day_stop_since = None
        self.state.global_stop_since = None
        self.state.stop_resume_count += 1
        self.state.stop_cooldown_seconds = min(
            self.state.stop_cooldown_seconds*2.0,
            CFG['stop_cooldown_max_seconds'],
        )
        self.state.stop_grace_until = now+dt.timedelta(
            seconds=CFG['stop_resume_grace_seconds']
        )
        self.log.warn(
            '%s ETF_STOP_RESUMED 冷却结束恢复报价 reason=%s elapsed=%.0fs '
            'times=%d next_cooldown=%.0fs',
            now.strftime('%H:%M:%S'),
            previous_reason,
            elapsed,
            self.state.stop_resume_count,
            self.state.stop_cooldown_seconds,
        )
        self._reset_decision('exit', 'exit_quote')
        return False

    def _liquidate(self):
        now = _clock(self.ctx)
        if self.state.exit_started_at is None:
            self.state.exit_started_at = now
        active = self._open_orders()
        if not getattr(self.state, 'last_order_query_ok', False):
            self._decision_log(
                'exit_block',
                'order_query',
                '%s ETF_EXIT_WAIT_ORDER_QUERY 等待订单查询；'
                '暂不提交新的退出委托 | 原因=%s',
                now.strftime('%H:%M:%S'),
                getattr(self.state, 'last_order_query_error', None) or '尚未取得有效委托快照',
                level='error',
                repeat_seconds=CFG['exit_alert_interval_seconds'],
            )
            return
        if active:
            for active_order in active:
                order_id = self._order_id(active_order)
                stamp = self.state.orders.get(order_id, (None, 0.0))[0]
                cancel_after = self.state.cancel_until.get(order_id)
                exit_ttl_elapsed = (
                    stamp is None
                    or (now-stamp).total_seconds()
                    >= CFG['exit_order_ttl_seconds']
                )
                # TTL 对所有撤单生效（含首次）：刚提交的清仓单若立即被撤，
                # 会形成 0.25 秒一轮的撤单-重挂循环，反复丢失排队位置。
                if exit_ttl_elapsed and (
                    cancel_after is None or now >= cancel_after
                ):
                    self.state.cancel_until[order_id] = now + dt.timedelta(
                        seconds=CFG['cancel_wait_seconds']
                    )
                    try:
                        self.cancel_order(active_order)
                        self.state.exit_cancel_attempts = int(
                            getattr(self.state, 'exit_cancel_attempts', 0)
                        ) + 1
                        self.log.info(
                            '%s ETF_EXIT_CANCEL 退出阶段撤单 order_id=%s '
                            'remaining=%d attempts=%d',
                            now.strftime('%H:%M:%S'),
                            order_id,
                            self._order_remaining(active_order),
                            self.state.exit_cancel_attempts,
                        )
                    except Exception as exc:
                        self.log.error(
                            'ETF_EXIT_CANCEL_FAILED 退出阶段撤单失败 '
                            'order_id=%s error=%s',
                            order_id,
                            exc,
                        )
            if (
                self.state.exit_cancel_attempts >= CFG['exit_cancel_alert_attempts']
                and (
                    self.state.exit_last_alert_at is None
                    or (now-self.state.exit_last_alert_at).total_seconds()
                    >= CFG['exit_alert_interval_seconds']
                )
            ):
                self.log.error(
                    '%s ETF_EXIT_CANCEL_ESCALATE 撤单升级 active=%d attempts=%d；'
                    '订单状态未确认，不重复提交卖出委托。',
                    now.strftime('%H:%M:%S'),
                    len(active),
                    self.state.exit_cancel_attempts,
                )
                self.state.exit_last_alert_at = now
            if (
                self.state.exit_last_alert_at is None
                or (now-self.state.exit_last_alert_at).total_seconds()
                >= CFG['exit_alert_interval_seconds']
            ):
                self.log.error(
                    '%s ETF_EXIT_WAIT_CANCEL 等待撤单完成 '
                    'active=%d elapsed=%.1fs',
                    now.strftime('%H:%M:%S'),
                    len(active),
                    (now-self.state.exit_started_at).total_seconds(),
                )
                self.state.exit_last_alert_at = now
            return
        q = self._etf_qty()
        if q <= 0:
            if getattr(self.state, 'exit_submitted', False):
                elapsed = (
                    (now-self.state.exit_started_at).total_seconds()
                    if self.state.exit_started_at is not None
                    else 0.0
                )
                self.log.info(
                    '%s ETF_EXIT_COMPLETE 退出完成 reason=%s elapsed=%.1fs',
                    now.strftime('%H:%M:%S'),
                    self.state.exit_reason,
                    elapsed,
                )
                self.state.exit_submitted = False
            if self.state.forced_exit and self.state.exit_reason not in (
                'position_stop',
                'session_break',
            ):
                # 清仓已经完成但退出状态按设计不可自动解除（carry/daily_loss/
                # drawdown/inventory_hard/close）。这里必须显式说明，否则整个
                # 交易时段既无买单也无卖单，看起来像卡死。
                self._decision_log(
                    'exit_idle',
                    self.state.exit_reason,
                    '%s ETF_EXIT_IDLE 退出已完成且不可自动解除 '
                    'reason=%s day_stop=%s global_stop=%s；'
                    '本时段不再报价，等待下一次日初重置。',
                    now.strftime('%H:%M:%S'),
                    self.state.exit_reason,
                    bool(self.state.day_stop),
                    bool(self.state.global_stop),
                    level='warning',
                    repeat_seconds=CFG['decision_log_interval_seconds'],
                )
            self.state.exit_started_at = None
            self.state.exit_blocked_since = None
            self.state.exit_cancel_attempts = 0
            self.state.position_stop_active = False
            return
        if getattr(self.state, 'order_query_unknown', False):
            self._decision_log(
                'exit_block',
                'order_query_unknown',
                '%s ETF_EXIT_BLOCKED 退出被阻止 q=%d '
                'reason=order_query_unknown；订单状态未知时重复清仓不安全。',
                now.strftime('%H:%M:%S'),
                q,
                level='error',
                repeat_seconds=CFG['exit_alert_interval_seconds'],
            )
            return
        quote = self.state.latest
        if not quote:
            self._decision_log(
                'exit_block',
                'missing_quote',
                '%s ETF_EXIT_BLOCKED 退出被阻止 q=%d reason=missing_quote '
                'exit_reason=%s',
                now.strftime('%H:%M:%S'),
                q,
                self.state.exit_reason,
                level='error',
                repeat_seconds=CFG['exit_alert_interval_seconds'],
            )
            return
        quote_state = self._quote_unavailable_reason(now)
        if quote_state is not None:
            self._decision_log(
                'exit_block',
                'quote_%s' % quote_state,
                '%s ETF_EXIT_WAIT_QUOTE 等待有效行情 state=%s age=%.3fs；'
                '暂不提交退出委托。',
                now.strftime('%H:%M:%S'),
                quote_state,
                self._quote_age_seconds(now),
                level='warning',
                repeat_seconds=CFG['exit_alert_interval_seconds'],
            )
            return
        amount = min(q, self._sellable())
        if amount <= 0:
            if (
                self.state.exit_blocked_since is None
                or (now-self.state.exit_blocked_since).total_seconds()
                >= CFG['exit_alert_interval_seconds']
            ):
                self.log.error(
                    '%s ETF_EXIT_BLOCKED 退出被阻止 q=%d sellable=%d reason=%s；'
                    '请检查 T+1、冻结数量或账户查询状态。',
                    now.strftime('%H:%M:%S'),
                    q,
                    self._sellable(),
                    self.state.exit_reason,
                )
                self.state.exit_blocked_since = now
            return
        limit = float(quote['bid']) - CFG['exit_limit_ticks'] * CFG['etf_tick']
        low_limit = _finite(quote.get('low_limit'))
        floor = (
            float(low_limit)
            if low_limit is not None and float(low_limit) > 0
            else CFG['etf_tick']
        )
        limit = _round_price(max(limit, floor), True)
        submitted = self.order(
            CFG['etf'],
            -amount,
            style=LimitOrderStyle(limit),
            pindex=0,
        )
        self._remember(submitted, _clock(self.ctx), limit)
        if submitted is None:
            self.log.error(
                'ETF_EXIT_REJECT 退出委托被拒绝 q=%d amount=%d limit=%.6f',
                q,
                amount,
                limit,
            )
        else:
            self.state.exit_cancel_attempts = 0
            self.state.exit_submitted = True
            self.log.warn(
                'ETF_EXIT 提交退出委托 q=%d amount=%d limit=%.6f reason=%s',
                q,
                amount,
                limit,
                self.state.exit_reason,
            )

    def _quote_side(self, buy: bool, price: float, amount: int, risk_reduction: bool =False, active_orders: list[Any] | None =None):
        security = CFG['etf']
        side = '买入' if buy else '卖出'
        side_key = 'buy' if buy else 'sell'
        now = _clock(self.ctx)
        stamp = now.strftime('%H:%M:%S')
        if getattr(self.state, 'feed_quote_paused', False):
            # 行情停滞只暂停新增报价：既不报新单，也不撤已有挂单。
            # 委托是否撤销由引擎在持续停滞达到阈值后统一决定。
            self._decision_log(
                ('quote_paused', side_key),
                'feed_stall',
                '%s ETF_QUOTE_PAUSED 行情停滞，暂停报价 side=%s；'
                '不撤单、不新增委托，等待行情恢复或人工接管。',
                stamp,
                side,
                level='warn',
                repeat_seconds=CFG['decision_log_interval_seconds'],
            )
            return
        if active_orders is None:
            active_orders, query_ok = self._open_orders_snapshot()
        else:
            query_ok = bool(getattr(self.state, 'last_order_query_ok', False))
        if not query_ok:
            self._decision_log(
                ('quote_blocked', side_key),
                'order_query',
                '%s ETF_QUOTE_BLOCKED_ORDER_QUERY 订单查询不可用 side=%s；'
                '暂不提交委托。',
                stamp,
                side,
                level='error',
                repeat_seconds=CFG['decision_log_interval_seconds'],
            )
            return
        active = [
            order
            for order in active_orders
            if self._order_security(order) == security and self._order_is_buy(order) == buy
        ]
        quote = self.state.latest
        if not quote:
            self._decision_log(
                ('quote_skip', side_key),
                'no_quote',
                '%s ETF_QUOTE_SKIP 无盘口行情 side=%s；暂不提交委托。',
                stamp,
                side,
                repeat_seconds=CFG['decision_log_interval_seconds'],
            )
            return
        mid = (quote['bid'] + quote['ask']) / 2.0
        inventory_room = 0.0
        if buy:
            inventory_room = CFG['max_inventory_notional'] - self._etf_qty() * mid
            reserved_notional = 0.0
            for active_order in active:
                limit = self._order_limit(active_order)
                if limit is None or limit <= 0:
                    amount = 0
                    self._decision_log(
                        ('quote_skip', side_key),
                        'active_limit_unknown',
                        '%s ETF_QUOTE_SKIP 挂单价格未知 side=%s；'
                        '先确认订单状态再报价。',
                        stamp,
                        side,
                        repeat_seconds=CFG['decision_log_interval_seconds'],
                    )
                    break
                reserved_notional += self._order_remaining(active_order) * max(mid, limit)
            inventory_room -= reserved_notional
            if inventory_room < -1e-6:
                amount = 0
        for active_order in active:
            order_id = self._order_id(active_order)
            stamp_at, old_price = self.state.orders.get(order_id, (None, float('nan')))
            age = (
                float('inf')
                if stamp_at is None
                else max(0.0, (now - stamp_at).total_seconds())
            )
            if not buy and risk_reduction and np.isfinite(old_price):
                repricing = (
                    old_price-price
                    >= CFG['quote_reprice_ticks']*CFG['etf_tick']
                )
            else:
                repricing = (
                    np.isfinite(old_price)
                    and age >= CFG['quote_reprice_seconds']
                    and abs(old_price - price)
                    >= CFG['quote_reprice_ticks'] * CFG['etf_tick']
                )
            cancel_reason = None
            if amount <= 0:
                cancel_reason = 'target_zero'
            elif self._order_remaining(active_order) > amount:
                cancel_reason = 'downsize'
            elif repricing:
                cancel_reason = 'reprice'
            elif age >= CFG['quote_ttl_seconds']:
                cancel_reason = 'ttl'
            if cancel_reason is None:
                continue
            attempts, last_at = self.state.cancel_attempts.get(order_id, (0, None))
            if attempts >= CFG['cancel_max_attempts']:
                if len(self.state.stuck_orders) >= CFG['stuck_orders_max']:
                    self._decision_log(
                        ('cancel_stuck', 'limit'),
                        'limit',
                        '%s ETF_CANCEL_STUCK_LIMIT 撤单失效委托已达上限 %d 笔；'
                        '停止报价，请人工处理券商端挂单。',
                        stamp,
                        len(self.state.stuck_orders),
                        level='error',
                        repeat_seconds=CFG['decision_log_interval_seconds'],
                    )
                    return
                # 多次撤单后券商侧委托仍未结束：判定撤单接口失效。
                # 忽略该委托，不再重发、不再占用额度，让策略继续运行。
                self.state.stuck_orders.add(order_id)
                self.state.cancel_attempts.pop(order_id, None)
                self._decision_log(
                    ('cancel_stuck', side_key),
                    'stuck:%d' % order_id,
                    '%s ETF_CANCEL_STUCK 撤单 %d 次未生效，已忽略该委托 '
                    'order_id=%s remaining=%d；策略继续报价，请在券商端人工核对。',
                    stamp,
                    attempts,
                    order_id,
                    self._order_remaining(active_order),
                    level='error',
                    repeat_seconds=CFG['decision_log_interval_seconds'],
                )
                continue
            if (last_at is not None
                    and (now-last_at).total_seconds() < CFG['cancel_confirm_seconds']):
                # 撤单已发出，等待券商回报，期间不重复发送。
                return
            self.state.cancel_attempts[order_id] = (attempts+1, now)
            self.state.cancel_until[order_id] = now + dt.timedelta(
                seconds=CFG['cancel_confirm_seconds']
            )
            try:
                self.cancel_order(active_order)
                self.log.info(
                    '%s ETF_QUOTE_CANCEL 撤销报价 side=%s order_id=%s reason=%s '
                    'order_price=%.6f target_price=%.6f remaining=%d age=%.1fs',
                    stamp,
                    side,
                    order_id,
                    cancel_reason,
                    old_price,
                    price,
                    self._order_remaining(active_order),
                    age,
                )
            except Exception as exc:
                self.log.error(
                    'ETF_QUOTE_CANCEL_FAILED 报价撤单失败 side=%s order_id=%s '
                    'error=%s',
                    side,
                    order_id,
                    exc,
                )
            return
        if active or any(until > now for until in self.state.cancel_until.values()):
            self._decision_log(
                ('quote_wait', side_key),
                'active' if active else 'cooldown',
                '%s ETF_QUOTE_WAIT 等待挂单状态确认 side=%s active=%d '
                'pending_cancel=%d；不重复下单。',
                stamp,
                side,
                len(active),
                sum(1 for until in self.state.cancel_until.values() if until > now),
                repeat_seconds=CFG['decision_log_interval_seconds'],
            )
            return
        self._reset_decision(('quote_wait', side_key))
        if amount <= 0:
            self._decision_log(
                ('quote_skip', side_key),
                'target_zero',
                '%s ETF_QUOTE_SKIP 目标报价量为零 side=%s price=%.6f；'
                '趋势/逆向选择/库存限制所致。',
                stamp,
                side,
                price,
                repeat_seconds=CFG['decision_log_interval_seconds'],
            )
            return
        self._reset_decision(('quote_skip', side_key))
        if buy or risk_reduction:
            price = min(price, quote['bid'])
        else:
            price = max(price, quote['ask'])
        for other_order in active_orders:
            if (
                self._order_security(other_order) != security
                or self._order_is_buy(other_order) == buy
            ):
                continue
            other = self._order_limit(other_order)
            if other is None:
                self._decision_log(
                    ('quote_skip', side_key),
                    'opposite_limit_unknown',
                    '%s ETF_QUOTE_SKIP 对手方向挂单价格未知 side=%s；'
                    '暂不提交委托。',
                    stamp,
                    side,
                    repeat_seconds=CFG['decision_log_interval_seconds'],
                )
                return
            if not buy and risk_reduction:
                other_id = self._order_id(other_order)
                self.state.cancel_until[other_id] = now + dt.timedelta(
                    seconds=CFG['cancel_wait_seconds']
                )
                try:
                    self.cancel_order(other_order)
                except Exception:
                    pass
                return
            guarded = (
                min(price, other - CFG['etf_tick'])
                if buy
                else max(price, other + CFG['etf_tick'])
            )
            if guarded != price:
                self._decision_log(
                    ('quote_opposite', side_key),
                    'spread_guard',
                    '%s ETF_QUOTE_SPREAD_GUARD 反向挂单价差保护 side=%s '
                    'price=%.6f->%.6f opposite=%.6f',
                    stamp,
                    side,
                    price,
                    guarded,
                    other,
                )
                price = guarded
        price = _round_price(price, buy)
        amount_before_cap = amount
        amount = min(amount, _max_order_qty(price))
        if amount < amount_before_cap:
            self._decision_log(
                ('quote_cap', side_key),
                'max_order_notional',
                '%s ETF_QUOTE_CAP 单笔金额上限 side=%s amount=%d->%d '
                'price=%.6f max_notional=%.2f',
                stamp,
                side,
                int(amount_before_cap),
                int(amount),
                price,
                CFG['max_order_notional'],
                repeat_seconds=CFG['decision_log_interval_seconds'],
            )
        if amount <= 0:
            self._decision_log(
                ('quote_skip', side_key),
                'max_qty_zero',
                '%s ETF_QUOTE_SKIP 价格过高导致可报数量为零 side=%s price=%.6f',
                stamp,
                side,
                price,
                repeat_seconds=CFG['decision_log_interval_seconds'],
            )
            return
        if buy:
            cash = float(self.ctx.subportfolios[0].available_cash)
            cash_qty = int(
                cash / (price * (1.0 + CFG['fee'])) / CFG['etf_lot']
            ) * CFG['etf_lot']
            room_qty = max(0.0, inventory_room) / max(mid, price)
            capped = min(amount, room_qty, cash_qty)
            if capped < amount:
                self._decision_log(
                    ('quote_cap', side_key),
                    'inventory_room' if room_qty <= cash_qty else 'cash',
                    '%s ETF_QUOTE_CAP 买入额度受限 side=%s reason=%s '
                    'amount=%d->%d inventory_room=%.2f room_qty=%.0f '
                    'cash=%.2f cash_qty=%d price=%.6f',
                    stamp,
                    side,
                    'inventory_room' if room_qty <= cash_qty else 'cash',
                    int(amount),
                    int(capped),
                    inventory_room,
                    room_qty,
                    cash,
                    cash_qty,
                    price,
                    repeat_seconds=CFG['decision_log_interval_seconds'],
                )
            amount = int(capped)
        else:
            sellable = self._sellable()
            if sellable < amount:
                self._decision_log(
                    ('quote_cap', side_key),
                    'sellable',
                    '%s ETF_QUOTE_CAP 卖出数量受限 side=%s amount=%d->%d '
                    'sellable=%d',
                    stamp,
                    side,
                    int(amount),
                    int(min(amount, sellable)),
                    sellable,
                    repeat_seconds=CFG['decision_log_interval_seconds'],
                )
            amount = min(amount, sellable)
        amount = int(amount / CFG['etf_lot']) * CFG['etf_lot']
        if amount <= 0:
            self._decision_log(
                ('quote_skip', side_key),
                'lot_rounding',
                '%s ETF_QUOTE_SKIP 数量取整后为零 side=%s cash=%.2f '
                'inventory_room=%.2f sellable=%d price=%.6f',
                stamp,
                side,
                float(self.ctx.subportfolios[0].available_cash),
                inventory_room if buy else 0.0,
                self._sellable(),
                price,
                repeat_seconds=CFG['decision_log_interval_seconds'],
            )
            return
        submitted = self.order(
            security,
            amount if buy else -amount,
            style=LimitOrderStyle(price),
            pindex=0,
        )
        self._remember(submitted, now, price)
        if submitted is None:
            self.log.warn(
                '%s ETF_ORDER_REJECT 委托被拒绝 side=%s price=%.6f amount=%d',
                stamp,
                side,
                price,
                amount,
            )
            return
        self.state.last_submitted_price['buy' if buy else 'sell'] = float(price)
        self._reset_decision(
            ('quote_skip', side_key),
            ('quote_cap', side_key),
            ('quote_wait', side_key),
        )
        self.log.info(
            '%s ETF_QUOTE 提交报价 side=%s price=%.6f amount=%d bid=%.6f ask=%.6f',
            stamp,
            side,
            price,
            amount,
            quote['bid'],
            quote['ask'],
        )

    def _latest_mid(self):
        """返回当前盘口的中间价；单边盘口用存留边，缺盘口返回 0.0。"""
        if not self.state.latest:
            return 0.0
        bid = float(self.state.latest['bid'])
        ask = float(self.state.latest['ask'])
        if bid > 0 and ask > 0:
            return (bid + ask) / 2.0
        return max(bid, ask)

    def _append_history(self, now: dt.datetime):
        if not self.state.latest:
            return
        mid = self._latest_mid()
        bid_volume = self.state.latest['bid_volume']
        ask_volume = self.state.latest['ask_volume']
        total_volume = bid_volume + ask_volume
        micro = (
            (self.state.latest['bid'] * ask_volume + self.state.latest['ask'] * bid_volume)
            / total_volume
            if total_volume > 0 and self.state.latest['bid'] > 0 and self.state.latest['ask'] > 0
            else mid
        )
        self.state.history.append((now, mid, micro))
        cutoff = now - dt.timedelta(seconds=CFG['history_seconds'])
        self.state.history = [item for item in self.state.history if item[0] >= cutoff]
        if self.state.fair is None:
            self.state.fair = micro
        else:
            alpha = CFG['fair_ema_alpha']
            self.state.fair = (1.0 - alpha) * self.state.fair + alpha * micro

    def _trend_bps(self, now: dt.datetime):
        if len(self.state.history) < 2:
            return 0.0
        target = now - dt.timedelta(seconds=CFG['trend_window_seconds'])
        older = [item for item in self.state.history if item[0] <= target]
        reference = older[-1] if older else self.state.history[0]
        if reference[1] <= 0:
            return 0.0
        return (self.state.history[-1][1] / reference[1] - 1.0) * 10000.0

    def _record_mid_snapshot(self, event_time: dt.datetime, mid: float) -> bool:
        event_at = _coerce_datetime(event_time, None)
        value = _finite(mid)
        if event_at is None or value is None or value <= 0:
            return False
        history = getattr(self.state, 'mid_history', None)
        if history is None:
            history = []
            self.state.mid_history = history
        if history and history[-1][0] == event_at:
            history[-1] = (event_at, float(value))
        else:
            bisect.insort(history, (event_at, float(value)))
        latest = history[-1][0]
        cutoff = latest-dt.timedelta(seconds=_mid_history_keep_seconds())
        self.state.mid_history = [row for row in history if row[0] >= cutoff]
        return True

    def _snapshot_nearest(self, target_time: dt.datetime, tolerance_seconds: float):
        history = getattr(self.state, 'mid_history', [])
        if not history:
            return None
        index = bisect.bisect_left(history, (target_time, float('-inf')))
        best = None
        best_gap = float('inf')
        for candidate in (index-1, index):
            if candidate < 0 or candidate >= len(history):
                continue
            stamp, mid = history[candidate]
            gap = abs((stamp-target_time).total_seconds())
            if gap <= tolerance_seconds and gap < best_gap:
                best = (stamp, mid)
                best_gap = gap
        return best

    def _snapshot_at_or_after(self, target_time: dt.datetime, tolerance_seconds: float):
        history = getattr(self.state, 'mid_history', [])
        if not history:
            return None
        index = bisect.bisect_left(history, (target_time, float('-inf')))
        if index >= len(history):
            return None
        stamp, mid = history[index]
        if (stamp-target_time).total_seconds() <= tolerance_seconds:
            return stamp, mid
        return None

    def _query_trade_records(self) -> list[Any]:
        try:
            raw = self.get_trades()
        except Exception as exc:
            self.state.trade_query_failures = int(
                getattr(self.state, 'trade_query_failures', 0)
            ) + 1
            now_wall = dt.datetime.now()
            last_log = getattr(self.state, 'last_trade_query_error_at', None)
            if (
                last_log is None
                or (now_wall-last_log).total_seconds()
                >= CFG['log_throttle_seconds']
            ):
                self.log.error(
                    'TRADE_QUERY_FAILED 成交查询失败 count=%d error=%s；'
                    '不会把库存变化直接视为成交。',
                    self.state.trade_query_failures,
                    exc,
                )
                self.state.last_trade_query_error_at = now_wall
            return []
        self.state.trade_query_failures = 0
        self.state.last_trade_query_error_at = None
        return _trade_values(raw)

    def _resolve_trade_side(self, trade: Any, order_map: dict[int, Any]):
        order_id = _finite(_tick_value(trade, ('order_id',), None))
        order = (
            order_map.get(int(order_id))
            if order_id is not None
            else None
        )
        if order is not None:
            is_buy = _tick_value(order, ('is_buy',), None)
            if is_buy is not None:
                return 'buy' if bool(is_buy) else 'sell'
        is_buy = _tick_value(trade, ('is_buy',), None)
        if is_buy is not None:
            return 'buy' if bool(is_buy) else 'sell'
        if order is None:
            return None
        side = str(_tick_value(order, ('side', 'order_side'), '')).upper()
        if side in ('BID', 'BUY', 'LONG', 'OPEN_LONG'):
            return 'buy'
        if side in ('ASK', 'SELL', 'SHORT', 'OPEN_SHORT'):
            return 'sell'
        return None

    def _ingest_trade_events(self, now: dt.datetime, mid: float):
        events = getattr(self.state, 'adverse_fill_events', [])
        seen = getattr(self.state, 'seen_trade_ids', None)
        if seen is None:
            seen = set()
            self.state.seen_trade_ids = seen
        unresolved = getattr(self.state, 'unresolved_trade_ids', None)
        if unresolved is None:
            unresolved = set()
            self.state.unresolved_trade_ids = unresolved
        added = []
        order_map = None
        for trade in self._query_trade_records():
            security = str(_tick_value(
                trade,
                ('security', 'symbol', 'stock_code'),
                '',
            )).upper()
            amount = abs(int(_finite(_tick_value(
                trade,
                ('amount', 'volume', 'traded_volume'),
                0,
            )) or 0))
            price = _finite(_tick_value(
                trade,
                ('price', 'traded_price'),
                None,
            ))
            raw_time = _tick_value(
                trade,
                ('time', 'trade_time', 'traded_time', 'dt'),
                None,
            )
            event_time = _coerce_datetime(raw_time, None)
            trade_id = _tick_value(
                trade,
                ('trade_id', 'traded_id', 'id'),
                None,
            )
            if trade_id is None:
                trade_id = (
                    _tick_value(trade, ('order_id',), ''),
                    str(raw_time),
                    security,
                    amount,
                    price,
                )
            trade_id = str(trade_id)
            if trade_id in seen:
                continue
            if security != CFG['etf'] or amount <= 0 or price is None or price <= 0:
                seen.add(trade_id)
                continue
            if order_map is None:
                order_map = self._order_map()
            side = self._resolve_trade_side(trade, order_map)
            if side is None:
                if trade_id not in unresolved:
                    self.log.error(
                        'TRADE_DIRECTION_UNRESOLVED 成交方向未确定 '
                        'trade_id=%s order_id=%s；该成交将重试，暂不计入。',
                        trade_id,
                        _tick_value(trade, ('order_id',), ''),
                    )
                    unresolved.add(trade_id)
                continue
            if event_time is None:
                self.log.error(
                    'TRADE_TIME_INVALID 成交时间无效 '
                    'trade_id=%s value=%s；该成交已丢弃。',
                    trade_id,
                    raw_time,
                )
                seen.add(trade_id)
                continue
            future_seconds = (event_time-now).total_seconds()
            if future_seconds > CFG['trade_time_future_tolerance_seconds']:
                self.log.error(
                    'TRADE_TIME_FUTURE 成交时间超出容差 '
                    'trade_id=%s value=%s ahead=%.1fs max=%.0fs；该成交已丢弃。',
                    trade_id,
                    raw_time,
                    future_seconds,
                    CFG['trade_time_future_tolerance_seconds'],
                )
                seen.add(trade_id)
                continue
            if future_seconds > 0:
                # 柜台时钟偏快属于环境问题，不能因此丢掉成交：
                # 夹到当前时间后照常入账，保证持仓与成本账本连续。
                if not self.state.trade_time_clamped_logged:
                    self.state.trade_time_clamped_logged = True
                    self.log.warn(
                        'TRADE_TIME_CLAMPED 成交时间超前 %.1fs，按当前时间入账 '
                        'trade_id=%s；柜台时钟与本地不一致，仅告警一次。',
                        future_seconds,
                        trade_id,
                    )
                event_time = now
            unresolved.discard(trade_id)
            mid_at_fill = self._snapshot_nearest(
                event_time,
                CFG['markout_mid_tolerance_seconds'],
            )
            fill_mid = float(mid_at_fill[1]) if mid_at_fill else None
            spread_capture = None
            if fill_mid is not None:
                spread_capture = (
                    (fill_mid-price)/price*10000.0
                    if side == 'buy'
                    else (price-fill_mid)/price*10000.0
                )
            event = {
                'time': event_time,
                'side': side,
                'qty': amount,
                'price': float(price),
                'mid_at_fill': fill_mid,
                'spread_capture_bps': (
                    float(spread_capture)
                    if spread_capture is not None
                    else None
                ),
                'marks': dict[str, Any](),
                'mark_actual_seconds': dict[str, Any](),
                'missed': set(),
            }
            events.append(event)
            added.append(event)
            self._apply_internal_fill(side, amount, float(price))
            seen.add(trade_id)
            self.log.warn(
                'ETF_FILL 成交回报 side=%s qty=%d price=%.6f mid=%.6f '
                'spread_capture_bp=%.2f order_id=%s',
                side,
                amount,
                float(price),
                fill_mid if fill_mid is not None else 0.0,
                float(spread_capture) if spread_capture is not None else 0.0,
                _tick_value(trade, ('order_id',), ''),
            )
        self.state.adverse_fill_events = events
        return added

    def _apply_internal_fill(self, side: str, amount: int, price: float) -> None:
        """按成交回报维护本地移动加权成本。

        QMT 的持仓 ``avg_price`` 在多标的账户里可能是账户级混合成本，不能直接
        当作本标的成本；这里用成交流水自己记账，作为止损判定的第一数据源。

        Args:
            side: 成交方向，``buy`` 或 ``sell``。
            amount: 成交数量。
            price: 成交价格。
        """
        qty = int(self.state.internal_qty)
        cost = float(self.state.internal_cost)
        if side == 'buy':
            new_qty = qty+amount
            if new_qty <= 0:
                return
            self.state.internal_cost = (cost*qty+price*amount)/new_qty
            self.state.internal_qty = new_qty
            return
        self.state.internal_qty = max(0, qty-amount)
        if self.state.internal_qty == 0:
            # 清仓后成本归零，避免残差被摊到下一轮极小持仓上。
            self.state.internal_cost = 0.0

    def _position_cost(self, mid: float):
        """返回用于风控的持仓成本。

        Args:
            mid: 当前中间价。

        Returns:
            ``(avg_cost, source)``；成本不可信时返回 ``(None, reason)``。
        """
        position = _position(self.ctx)
        if self.state.internal_qty > 0 and self.state.internal_cost > 0:
            if position is None:
                # 柜台暂无持仓快照时不推翻本地账本，避免查询空窗误清成本。
                return float(self.state.internal_cost), 'internal'
            broker_qty = int(getattr(position, 'total_amount', 0) or 0)
            # 账本数量与柜台持仓严重不一致时说明有成交回报漏记，
            # 此时本地成本同样不可信，回落到柜台成本并做合理性校验。
            gap = abs(self.state.internal_qty-broker_qty)
            tolerance = max(100, int(broker_qty*0.2))
            if gap <= tolerance:
                return float(self.state.internal_cost), 'internal'
            self.log.warn(
                'POSITION_LEDGER_MISMATCH 本地成交账本与柜台持仓不一致 '
                'internal_qty=%d broker_qty=%d；改用柜台成本并校验。',
                self.state.internal_qty,
                broker_qty,
            )
            self.state.internal_qty = broker_qty
            self.state.internal_cost = 0.0
        if position is None:
            return None, 'no_position'
        avg_cost = float(getattr(position, 'avg_cost', 0.0) or 0.0)
        if avg_cost <= 0:
            return None, 'no_cost'
        sanity_bps = CFG['position_cost_sanity_bps']
        deviation_bps = abs(avg_cost/mid-1.0)*10000.0 if mid > 0 else 0.0
        if deviation_bps > sanity_bps:
            if not self.state.position_cost_suspect:
                self.state.position_cost_suspect = True
                self.log.error(
                    'POSITION_COST_SUSPECT 持仓成本与现价严重偏离，判定不可信；'
                    '本次不触发持仓止损 avg_cost=%.6f mid=%.6f deviation=%.0fbp '
                    'max=%.0fbp；请核对账户持仓成本口径。',
                    avg_cost,
                    mid,
                    deviation_bps,
                    sanity_bps,
                )
            return None, 'suspect'
        self.state.position_cost_suspect = False
        return avg_cost, 'broker'

    def _fill_due_markouts(self, event: dict[str, Any], now: dt.datetime, horizons: Sequence[int]):
        tolerance = float(CFG['markout_snapshot_tolerance_seconds'])
        marks = event.setdefault('marks', {})
        actual = event.setdefault('mark_actual_seconds', {})
        missed = event.setdefault('missed', set())
        for horizon in horizons:
            key = str(horizon)
            if key in marks or key in missed:
                continue
            target = event['time']+dt.timedelta(seconds=horizon)
            if now < target:
                continue
            snapshot = self._snapshot_at_or_after(target, tolerance)
            if snapshot is not None:
                stamp, observed_mid = snapshot
                marks[key] = _markout_bps(
                    event['side'],
                    event['price'],
                    observed_mid,
                )
                actual[key] = (stamp-event['time']).total_seconds()
            elif now > target+dt.timedelta(seconds=tolerance):
                missed.add(key)

    def _refresh_trade_markouts(self, now: dt.datetime, mid: float):
        horizons = tuple(
            int(value) for value in CFG['adverse_markout_horizons']
        )
        self._ingest_trade_events(now, mid)
        events = getattr(self.state, 'adverse_fill_events', [])
        for event in events:
            self._fill_due_markouts(event, now, horizons)
        return events

    def _update_adverse_selection(self, now: dt.datetime, q: int, mid: float, trend_bps: float):
        neutral = {
            'buy_markout_bps': 0.0,
            'sell_markout_bps': 0.0,
            'buy_risk_bps': 0.0,
            'sell_risk_bps': 0.0,
            'buy_widen_ticks': 0,
            'sell_widen_ticks': 0,
            'buy_size_mult': 1.0,
            'sell_size_mult': 1.0,
            'buy_pause': False,
            'sell_pause': False,
            'imbalance': 0.0,
            'ofi_norm': 0.0,
            'negative_flow': False,
            'positive_flow': False,
        }
        if not CFG['adverse_selection_enabled']:
            self.state.adverse_last_inventory = q
            return neutral

        horizons = tuple(int(value) for value in CFG['adverse_markout_horizons'])
        events = self._refresh_trade_markouts(now, mid)

        self.state.adverse_last_inventory = q

        max_horizon = (
            max(horizons) if horizons else CFG['adverse_markout_horizons'][-1]
        )
        keep_seconds = max(
            max_horizon+CFG['history_grace_seconds'],
            float(CFG['adverse_live_window_seconds'])
            +CFG['history_grace_seconds'],
        )
        events[:] = [
            event for event in events
            if (now-event['time']).total_seconds() <= keep_seconds
        ][-int(CFG['adverse_markout_window']):]

        recent = [
            event for event in events
            if (now-event['time']).total_seconds()
            <= CFG['adverse_live_window_seconds']
        ]
        live_values = {'buy': [], 'sell': []}
        live_decay = {'buy': 0.0, 'sell': 0.0}
        completed_values = {'buy': [], 'sell': []}
        spread_capture_values = {'buy': [], 'sell': []}
        for event in recent:
            age = (now-event['time']).total_seconds()
            age_weight = max(
                0.0,
                1.0-age/max(CFG['adverse_live_window_seconds'], 1.0),
            )
            live_decay[event['side']] = max(
                live_decay[event['side']],
                age_weight,
            )
            live_values[event['side']].append((
                _markout_bps(event['side'], event['price'], mid),
                event['qty']*age_weight,
            ))
            if event.get('spread_capture_bps') is not None:
                spread_capture_values[event['side']].append((
                    event['spread_capture_bps'],
                    event['qty']*age_weight,
                ))
            completed = [
                float(value) for value in event['marks'].values()
            ]
            if completed:
                completed_values[event['side']].append((
                    sum(completed)/len(completed),
                    event['qty']*age_weight,
                ))

        buy_live = _weighted_mean(live_values['buy'])
        sell_live = _weighted_mean(live_values['sell'])
        buy_completed = _weighted_mean(completed_values['buy'])
        sell_completed = _weighted_mean(completed_values['sell'])
        buy_spread_capture = _weighted_mean(spread_capture_values['buy'])
        sell_spread_capture = _weighted_mean(spread_capture_values['sell'])
        if buy_live is not None:
            buy_live *= live_decay['buy']
        if sell_live is not None:
            sell_live *= live_decay['sell']
        if buy_completed is not None:
            buy_completed *= live_decay['buy']
        if sell_completed is not None:
            sell_completed *= live_decay['sell']
        live_weight = CFG['adverse_live_markout_weight']
        completed_weight = 1.0 - live_weight
        buy_markout = (
            live_weight*buy_live+completed_weight*buy_completed
            if buy_live is not None and buy_completed is not None
            else buy_live if buy_live is not None
            else buy_completed if buy_completed is not None
            else 0.0
        )
        sell_markout = (
            live_weight*sell_live+completed_weight*sell_completed
            if sell_live is not None and sell_completed is not None
            else sell_live if sell_live is not None
            else sell_completed if sell_completed is not None
            else 0.0
        )
        buy_risk = max(0.0, -float(buy_markout))
        sell_risk = max(0.0, -float(sell_markout))

        bid = self.state.latest['bid']
        ask = self.state.latest['ask']
        bid_volume = self.state.latest['bid_volume']
        ask_volume = self.state.latest['ask_volume']
        total_depth = bid_volume+ask_volume
        imbalance = (
            (bid_volume-ask_volume)/total_depth if total_depth > 0 else 0.0
        )
        current_book = {
            'bid': bid, 'ask': ask,
            'bid_volume': bid_volume, 'ask_volume': ask_volume,
        }
        previous_book = self.state.adverse_book
        ofi = 0.0
        if previous_book is not None:
            if bid > previous_book['bid']:
                ofi += bid_volume
            elif bid < previous_book['bid']:
                ofi -= previous_book['bid_volume']
            else:
                ofi += bid_volume-previous_book['bid_volume']
            if ask < previous_book['ask']:
                ofi -= ask_volume
            elif ask > previous_book['ask']:
                ofi += previous_book['ask_volume']
            else:
                ofi -= ask_volume-previous_book['ask_volume']
        self.state.adverse_book = current_book
        self.state.adverse_ofi_history.append((now, ofi, max(total_depth, 1.0)))
        cutoff = now-dt.timedelta(seconds=CFG['adverse_flow_window_seconds'])
        self.state.adverse_ofi_history = [
            row for row in self.state.adverse_ofi_history if row[0] >= cutoff
        ]
        depth_average = max(
            1.0,
            sum(row[2] for row in self.state.adverse_ofi_history)
            / max(len(self.state.adverse_ofi_history), 1),
        )
        ofi_clip = CFG['adverse_ofi_clip']
        ofi_norm = float(np.clip(
            sum(row[1] for row in self.state.adverse_ofi_history)/depth_average,
            -ofi_clip, ofi_clip,
        ))
        negative_flow = bool(
            imbalance <= -CFG['adverse_imbalance_threshold']
            and ofi_norm <= -CFG['adverse_ofi_threshold']
        )
        positive_flow = bool(
            imbalance >= CFG['adverse_imbalance_threshold']
            and ofi_norm >= CFG['adverse_ofi_threshold']
        )
        trend_down = trend_bps <= -CFG['trend_pause_bps']
        trend_up = trend_bps >= CFG['trend_pause_bps']

        buy_pause = bool(
            buy_risk >= CFG['adverse_markout_pause_bps']
            or trend_down
            or (
                negative_flow
                and buy_risk >= CFG['adverse_flow_confirm_bps']
            )
        )
        sell_pause = bool(
            sell_risk >= CFG['adverse_markout_pause_bps']
            or trend_up
            or (
                positive_flow
                and sell_risk >= CFG['adverse_flow_confirm_bps']
            )
        )
        size_floor = float(CFG['adverse_size_floor'])
        buy_size_mult = max(
            size_floor,
            min(
                1.0,
                1.0-(1.0-size_floor)
                * buy_risk/CFG['adverse_markout_pause_bps'],
            ),
        )
        sell_size_mult = max(
            size_floor,
            min(
                1.0,
                1.0-(1.0-size_floor)
                * sell_risk/CFG['adverse_markout_pause_bps'],
            ),
        )
        state = dict(
            neutral,
            buy_markout_bps=float(buy_markout),
            sell_markout_bps=float(sell_markout),
            buy_risk_bps=float(buy_risk),
            sell_risk_bps=float(sell_risk),
            buy_spread_capture_bps=float(buy_spread_capture or 0.0),
            sell_spread_capture_bps=float(sell_spread_capture or 0.0),
            buy_widen_ticks=_adverse_widen_ticks(buy_risk),
            sell_widen_ticks=_adverse_widen_ticks(sell_risk),
            buy_size_mult=float(0.0 if buy_pause else buy_size_mult),
            sell_size_mult=float(0.0 if sell_pause else sell_size_mult),
            buy_pause=buy_pause,
            sell_pause=sell_pause,
            imbalance=float(imbalance),
            ofi_norm=float(ofi_norm),
            negative_flow=negative_flow,
            positive_flow=positive_flow,
        )
        previous_state = getattr(self.state, 'adverse_state', None)
        if previous_state is not None:
            paused_now = (
                (buy_pause and not previous_state.get('buy_pause'))
                or (sell_pause and not previous_state.get('sell_pause'))
            )
            resumed = (
                (previous_state.get('buy_pause') and not buy_pause)
                or (previous_state.get('sell_pause') and not sell_pause)
            )
            widened = (
                previous_state.get('buy_widen_ticks') != state['buy_widen_ticks']
                or previous_state.get('sell_widen_ticks') != state['sell_widen_ticks']
            )
            flow_changed = (
                previous_state.get('negative_flow') != negative_flow
                or previous_state.get('positive_flow') != positive_flow
            )
            if paused_now or resumed or widened or flow_changed:
                writer = self.log.warn if (paused_now or widened) else self.log.info
                writer(
                    '%s ADVERSE_STATE_CHANGE 逆向选择状态变化 '
                    'buy_pause=%s->%s sell_pause=%s->%s '
                    'buy_widen=%d->%d sell_widen=%d->%d '
                    'buy_risk_bp=%.2f sell_risk_bp=%.2f imbalance=%.3f ofi=%.3f '
                    'negative_flow=%s positive_flow=%s',
                    now.strftime('%H:%M:%S'),
                    previous_state.get('buy_pause'),
                    buy_pause,
                    previous_state.get('sell_pause'),
                    sell_pause,
                    previous_state.get('buy_widen_ticks'),
                    state['buy_widen_ticks'],
                    previous_state.get('sell_widen_ticks'),
                    state['sell_widen_ticks'],
                    buy_risk,
                    sell_risk,
                    imbalance,
                    ofi_norm,
                    negative_flow,
                    positive_flow,
                )
        self.state.adverse_state = state
        diagnostic_due = (
            self.state.last_adverse_diag_at is None
            or (now-self.state.last_adverse_diag_at).total_seconds()
            >= CFG['diagnostic_interval_seconds']
        )
        if diagnostic_due and (events or negative_flow or positive_flow):
            self.log.info(
                '%s ADVERSE_SELECTION 逆向选择诊断 buy_mark_bp=%.2f sell_mark_bp=%.2f '
                'buy_spread_bp=%.2f sell_spread_bp=%.2f '
                'buy_risk_bp=%.2f sell_risk_bp=%.2f imbalance=%.3f '
                'ofi=%.3f buy_pause=%s sell_pause=%s buy_widen=%d sell_widen=%d',
                now.strftime('%H:%M:%S'),
                state['buy_markout_bps'],
                state['sell_markout_bps'],
                state['buy_spread_capture_bps'],
                state['sell_spread_capture_bps'],
                state['buy_risk_bps'],
                state['sell_risk_bps'],
                imbalance,
                ofi_norm,
                buy_pause,
                sell_pause,
                state['buy_widen_ticks'],
                state['sell_widen_ticks'],
            )
            self.state.last_adverse_diag_at = now
        return state

    def _handle_decision(self):
        now = _clock(self.ctx)
        stamp = now.strftime('%H:%M:%S')
        self._cleanup_orders(now)
        if (
            getattr(self.state, 'order_query_unknown', False)
            or not getattr(self.state, 'last_order_query_ok', False)
        ):
            self._decision_log(
                'order_query',
                'blocked',
                '%s ETF_ORDER_QUERY_BLOCK 订单查询不可用；已暂停报价 '
                'failures=%d unknown=%s | 原因=%s',
                stamp,
                int(getattr(self.state, 'order_query_failures', 0)),
                bool(getattr(self.state, 'order_query_unknown', False)),
                getattr(self.state, 'last_order_query_error', None) or '尚未取得有效委托快照',
                level='error',
                repeat_seconds=CFG['decision_log_interval_seconds'],
            )
            return
        if not self._session(now):
            self._decision_log(
                'session',
                'closed',
                '%s ETF_SESSION_CLOSED 非交易时段；停止报价并撤销挂单。',
                stamp,
            )
            self._reset_decision('exit', 'quote', 'window')
            self._cancel_all(etf_only=True)
            return
        self._decision_log(
            'session',
            'open',
            '%s ETF_SESSION_OPEN 交易时段内；决策循环运行中。',
            stamp,
        )

        session = 'morning' if now.time() < dt.time(11, 30) else 'afternoon'
        if session != self.state.quote_session:
            if (
                not self.state.day_stop
                and not self.state.global_stop
                and self._etf_qty() == 0
            ):
                previous_reason = self.state.exit_reason
                self.state.forced_exit = False
                self.state.exit_reason = None
                if previous_reason is not None:
                    self.log.info(
                        '%s ETF_SESSION_RESET 切换交易时段 session=%s；'
                        '已清除退出原因 %s。',
                        stamp,
                        session,
                        previous_reason,
                    )
                    self._reset_decision('exit', 'exit_quote')
            self.state.quote_session = session

        stopped = self._risk_stop()
        if stopped:
            stopped = self._maybe_resume_from_stop(now)
        self._maybe_resume_operational_exit(stopped, now)
        if stopped or self.state.forced_exit:
            exit_reason = self.state.exit_reason or 'risk_stop'
            self._decision_log(
                'exit',
                exit_reason,
                '%s ETF_LIQUIDATE_ENTER 进入只减仓模式 reason=%s q=%d '
                'sellable=%d equity=%.2f open_orders=%d',
                stamp,
                exit_reason,
                self._etf_qty(),
                self._sellable(),
                float(self.ctx.portfolio.total_value),
                len(getattr(self.state, 'last_open_orders', [])),
                level='warning',
            )
            self._liquidate()
            return
        self._reset_decision('exit')

        quote_state = self._quote_unavailable_reason(now)
        if quote_state is not None:
            self._decision_log(
                'quote',
                quote_state,
                '%s ETF_QUOTE_UNAVAILABLE 行情不可用 state=%s age=%.3fs '
                'max=%.3fs；撤销挂单并等待。',
                stamp,
                quote_state,
                self._quote_age_seconds(now),
                CFG['quote_max_age_seconds'],
                level='warning',
                repeat_seconds=CFG['decision_log_interval_seconds'],
            )
            self._cancel_all(etf_only=True)
            return
        self._reset_decision('quote')

        if not self._quote_window(now):
            self._decision_log(
                'window',
                'closed',
                '%s ETF_QUOTE_WINDOW_CLOSED 不在报价窗口；撤销挂单。',
                stamp,
            )
            self._cancel_all(etf_only=True)
            return
        self._reset_decision('window')

        self._append_history(now)
        if self.state.fair is None:
            self._decision_log(
                'model',
                'warmup',
                '%s MODEL_WARMUP 公允价值尚未就绪 history=%d；暂不报价。',
                stamp,
                len(self.state.history),
            )
            return
        self._reset_decision('model')
        q = self._etf_qty()
        equity = float(self.ctx.portfolio.total_value)
        price = (self.state.latest['bid'] + self.state.latest['ask']) / 2.0
        if price <= 0:
            return
        position = _position(self.ctx)
        if q == 0:
            if self.state.position_stop_active:
                self.log.info(
                    '%s ETF_POSITION_STOP_CLEARED 持仓止损解除 reason=flat',
                    stamp,
                )
            self.state.position_stop_since = None
            self.state.position_stop_active = False
        elif position is not None and float(position.avg_cost) > 0:
            avg_cost, cost_source = self._position_cost(price)
            if avg_cost is None:
                # 成本不可信时不能拿它触发止损，否则会误判成巨亏并反复锁死买入。
                self.state.position_stop_since = None
                self.state.position_stop_active = False
                return
            position_loss_bps = (
                price/avg_cost-1.0
            )*10000.0
            if position_loss_bps <= -CFG['position_stop_bps']:
                if not self.state.position_stop_active:
                    self.log.warn(
                        '%s ETF_POSITION_STOP_ARMED 持仓浮亏超限，暂停买入 '
                        'loss_bp=%.1f avg_cost=%.6f mid=%.6f hold=%.0fs source=%s',
                        stamp,
                        position_loss_bps,
                        avg_cost,
                        price,
                        CFG['position_stop_seconds'],
                        cost_source,
                    )
                self.state.position_stop_active = True
                if self.state.position_stop_since is None:
                    self.state.position_stop_since = now
                if (
                    (now-self.state.position_stop_since).total_seconds()
                    >= CFG['position_stop_seconds']
                ):
                    self.state.forced_exit = True
                    self.state.exit_reason = self.state.exit_reason or 'position_stop'
                    self.log.warn(
                        '%s ETF_POSITION_STOP 持仓止损触发 '
                        'loss_bp=%.1f elapsed=%.0fs',
                        now.strftime('%H:%M:%S'),
                        position_loss_bps,
                        (now-self.state.position_stop_since).total_seconds(),
                    )
                    self._liquidate()
                    return
            else:
                if self.state.position_stop_active:
                    self.log.info(
                        '%s ETF_POSITION_STOP_CLEARED 持仓止损解除 '
                        'loss_bp=%.1f；恢复买入。',
                        stamp,
                        position_loss_bps,
                    )
                self.state.position_stop_since = None
                self.state.position_stop_active = False
        skew_scale_qty = max(
            int(equity * CFG['inventory_skew_reference_fraction'] / price / CFG['etf_lot'])
            * CFG['etf_lot'],
            CFG['etf_lot'],
        )
        target_q = int(
            equity * CFG['target_inventory_fraction'] / price / CFG['etf_lot']
        ) * CFG['etf_lot']
        inventory_value = q * price
        if inventory_value > CFG['max_inventory_notional'] + 1e-6:
            self.state.day_stop = True
            self.state.forced_exit = True
            self.state.exit_reason = self.state.exit_reason or 'inventory_hard'
            self._decision_log(
                'inventory',
                'hard_breach',
                '%s ETF_INVENTORY_HARD_BREACH 库存市值超硬上限 q=%d '
                'inventory_value=%.2f max=%.2f；转为只减仓。',
                stamp,
                q,
                inventory_value,
                CFG['max_inventory_notional'],
                level='error',
            )
            self._liquidate()
            return
        self._reset_decision('inventory')

        inventory_ratio = (q - target_q) / float(skew_scale_qty)
        reservation = self.state.fair * (
            1.0 - CFG['inventory_skew_bps'] * inventory_ratio * 1e-4
        )
        half = max(
            CFG['etf_tick'],
            price
            * (
                CFG['fee']
                + CFG['minimum_edge_bps'] * CFG['half_spread_factor'] * 1e-4
            ),
        )
        buy_price = _round_price(
            min(reservation - half, self.state.latest['bid']),
            True,
        )
        sell_price = _round_price(
            max(reservation + half, self.state.latest['ask']),
            False,
        )
        high_limit = _finite(self.state.latest.get('high_limit'))
        low_limit = _finite(self.state.latest.get('low_limit'))
        if high_limit is not None and float(high_limit) > 0:
            buy_price = min(buy_price, float(high_limit))
            sell_price = min(sell_price, float(high_limit))
        if low_limit is not None and float(low_limit) > 0:
            buy_price = max(buy_price, float(low_limit))
            sell_price = max(sell_price, float(low_limit))
        trend = self._trend_bps(now)
        adverse = self._update_adverse_selection(now, q, price, trend)
        if adverse['buy_widen_ticks']:
            buy_price = _round_price(
                buy_price-adverse['buy_widen_ticks']*CFG['etf_tick'],
                True,
            )
        if adverse['sell_widen_ticks']:
            sell_price = _round_price(
                sell_price+adverse['sell_widen_ticks']*CFG['etf_tick'],
                False,
            )
        if high_limit is not None and float(high_limit) > 0:
            buy_price = min(buy_price, float(high_limit))
            sell_price = min(sell_price, float(high_limit))
        if low_limit is not None and float(low_limit) > 0:
            buy_price = max(buy_price, float(low_limit))
            sell_price = max(sell_price, float(low_limit))

        order_snapshot, order_snapshot_ok = self._open_orders_snapshot()
        if not order_snapshot_ok:
            self.log.error(
                '%s ETF_ORDER_SNAPSHOT_BLOCK 订单快照不可用；暂不提交新报价。',
                now.strftime('%H:%M:%S'),
            )
            return
        lot = CFG['etf_lot']
        buy_block = ''
        if trend < -CFG['trend_pause_bps']:
            buy_block = 'trend_down'
        elif adverse['buy_pause']:
            buy_block = 'adverse_selection'
        elif self.state.position_stop_active:
            buy_block = 'position_stop'
        buy_qty = 0
        if not buy_block:
            buy_qty = int(_max_order_qty(buy_price) * adverse['buy_size_mult'] / lot) * lot
        sell_block = ''
        if q <= target_q:
            sell_block = 'no_inventory'
        elif trend > CFG['trend_pause_bps']:
            sell_block = 'trend_up'
        elif adverse['sell_pause']:
            sell_block = 'adverse_selection'
        elif self._sellable() <= 0:
            sell_block = 'not_sellable'
        sell_qty = 0
        if not sell_block:
            sell_qty = int(min(q, _max_order_qty(sell_price) * adverse['sell_size_mult']) / lot) * lot

        diagnostic_due = (
            self.state.last_diagnostic_at is None
            or (now - self.state.last_diagnostic_at).total_seconds()
            >= CFG['diagnostic_interval_seconds']
        )
        if diagnostic_due:
            self.log.info(
                '%s ETF_DIAG 策略诊断 q=%d inventory_value=%.2f '
                'max_inventory_notional=%.2f fair=%.6f bid=%.6f ask=%.6f '
                'trend_bp=%.3f skew=%.3f reservation=%.6f half=%.6f '
                'buy=%d@%.6f sell=%d@%.6f buy_block=%s sell_block=%s '
                'equity=%.2f available_cash=%.2f',
                now.strftime('%H:%M:%S'),
                q,
                inventory_value,
                CFG['max_inventory_notional'],
                self.state.fair,
                self.state.latest['bid'],
                self.state.latest['ask'],
                trend,
                inventory_ratio,
                reservation,
                half,
                buy_qty,
                buy_price,
                sell_qty,
                sell_price,
                buy_block or '-',
                sell_block or '-',
                equity,
                float(self.ctx.subportfolios[0].available_cash),
            )
            self.state.last_diagnostic_at = now
            if not self.state.model_ready_logged:
                self.log.info('%s MODEL_READY 模型就绪 mode=ETF_ONLY_NO_HEDGE',
                         now.strftime('%H:%M:%S'))
                self.state.model_ready_logged = True

        before = self._etf_qty()
        self._quote_side(
            False,
            sell_price,
            sell_qty,
            active_orders=order_snapshot,
        )
        if self._etf_qty() == before:
            buy_snapshot, buy_snapshot_ok = self._open_orders_snapshot()
            if not buy_snapshot_ok:
                self.log.error(
                    '%s ETF_BUY_SNAPSHOT_BLOCK 买单快照不可用；暂不提交买单。',
                    now.strftime('%H:%M:%S'),
                )
                return
            self._quote_side(
                True,
                buy_price,
                buy_qty,
                active_orders=buy_snapshot,
            )
        else:
            self._cancel_all(etf_only=True)

        if (
            self.state.last_record_at is None
            or (now - self.state.last_record_at).total_seconds()
            >= CFG['record_interval_seconds']
        ):
            self.record(
                etf_qty=q,
                fair=self.state.fair,
                mid=price,
                trend_bps=trend,
                equity=equity,
                inventory_value=inventory_value,
                max_inventory_notional=CFG['max_inventory_notional'],
                forced_exit=self.state.forced_exit,
                adverse_buy_bps=adverse['buy_markout_bps'],
                adverse_sell_bps=adverse['sell_markout_bps'],
                adverse_buy_pause=int(adverse['buy_pause']),
                adverse_sell_pause=int(adverse['sell_pause']),
            )
            self.state.last_record_at = now

    def handle_tick(self, tick: Any):
        """处理单个 ETF Tick 并驱动策略决策。

        Args:
            tick: 最新 Tick 行情对象。
        """
        code = self._tick_code(tick)
        if not code:
            return
        now = _clock(self.ctx)
        if self.state.last_date != now.strftime('%Y-%m-%d'):
            self._start_day()
            self._subscribe_codes([CFG['etf']])
        if code != CFG['etf']:
            return
        self._store_tick(tick, now)
        tick_at = self.state.latest.get('event_at')
        if tick_at is not None:
            mid = self._latest_mid()
            self._record_mid_snapshot(tick_at, mid)
            self._refresh_trade_markouts(now, mid)
        recovered_from_feed_stall = getattr(self.state, 'runtime_feed_stalled', False)
        if recovered_from_feed_stall:
            self.state.runtime_feed_stalled = False
            self.state.feed_quote_paused = False
            self.state.watchdog_last_cancel_at = None
            if self.state.feed_stall_cancelled:
                # 持续停滞期间引擎已撤销全部委托，恢复后先确认无残留。
                self.state.feed_stall_cancelled = False
                if self.state.forced_exit:
                    self.log.warn(
                        '%s FEED_RECOVERED 行情已恢复；继续执行清仓。',
                        now.strftime('%H:%M:%S'),
                    )
                    self._liquidate()
                else:
                    self._cancel_all(etf_only=True)
                    self.log.warn(
                        '%s FEED_RECOVERED 行情已恢复；已撤销委托，'
                        '预热 Tick 不提交报价。',
                        now.strftime('%H:%M:%S'),
                    )
                return
            self.log.warn(
                '%s FEED_RESUME 行情恢复且未触发撤单；解除报价暂停，'
                '已有委托保持原状。',
                now.strftime('%H:%M:%S'),
            )
        if code not in self.state.seen_codes:
            self.state.seen_codes.add(code)
            self.log.info(
                '%s TICK_FEED 收到 Tick %s bid=%.6f ask=%.6f',
                now.strftime('%H:%M:%S'),
                code,
                self.state.latest.get('bid', 0.0),
                self.state.latest.get('ask', 0.0),
            )
        interval = (
            CFG['exit_process_interval_seconds']
            if self.state.forced_exit
            else CFG['process_interval_seconds']
        )
        if (
            self.state.last_process_at is not None
            and (now - self.state.last_process_at).total_seconds() < interval
        ):
            return
        self.state.last_process_at = now
        self._handle_decision()

    def after_trading_end(self):
        """撤销未完成委托并记录日终结果。"""
        self._cancel_all()
        q = self._etf_qty()
        equity = float(self.ctx.portfolio.total_value)
        pnl = equity - self.state.day_start
        position = _position(self.ctx)
        if q:
            self.log.error(
                'ETF_DAY_RESIDUAL 收盘仍有ETF库存 q=%d sellable=%d avg_cost=%.6f；'
                '按平台权益计损益。',
                q,
                self._sellable(),
                float(position.avg_cost) if position is not None else 0.0,
            )
        self.log.info(
            '日终 ETF_ONLY equity=%.2f day_start=%.2f pnl=%.2f pnl_bp=%.1f q=%d '
            'exit_reason=%s day_stop=%s global_stop=%s forced_exit=%s',
            equity,
            self.state.day_start,
            pnl,
            (pnl/self.state.day_start*10000.0) if self.state.day_start > 0 else 0.0,
            q,
            self.state.exit_reason,
            self.state.day_stop,
            self.state.global_stop,
            self.state.forced_exit,
        )
        self.record(
            day_pnl=pnl,
            residual_etf=q,
            ending_equity=equity,
            model_ready=1.0 if self.state.model_ready_logged else 0.0,
        )
