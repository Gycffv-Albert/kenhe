# ruff: noqa
# fmt: off
# -*- coding: utf-8 -*-
"""159981 ETF 单腿做市的 MiniQMT xtquant 运行时策略。

策略不依赖 PCF、期货、做空或对冲，仅使用 ETF Tick 行情运行。

CODE_VERSION=159981_NO_HEDGE_QMT_V12_UNCAPPED_EXIT
"""

# JoinQuant 全局对象由 etfmm.engine 在加载策略时注入。
from builtins import abs, any, max, min, round, sum
import bisect
import datetime as dt
import math

import numpy as np


CODE_VERSION = '159981_NO_HEDGE_QMT_V12_UNCAPPED_EXIT'
STRATEGY_TIMEZONE = dt.timezone(dt.timedelta(hours=8))

CFG = {
    'etf': '159981.XSHE',
    'benchmark': '000300.XSHG',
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
}

# 引擎会在模块主体执行前注入来自 config/settings.yaml 的 STRATEGY_PARAMS。
CFG.update(globals().get('STRATEGY_PARAMS') or {})


def initialize(context):
    """初始化策略全局状态和每日调度。

    Args:
        context: JoinQuant 兼容的运行时上下文。

    Raises:
        ValueError: 运行频率不是 Tick 时抛出。
    """
    frequency = getattr(getattr(context, 'run_params', None), 'frequency', None)
    if frequency != 'tick':
        raise ValueError('请选择 Tick 模拟或 Tick 回测')
    set_benchmark(CFG['benchmark'])
    set_option('use_real_price', True)
    set_option('avoid_future_data', True)
    cash = float(context.portfolio.starting_cash)
    set_subportfolios([
        SubPortfolioConfig(cash=cash, type='stock'),
    ])
    for asset_type in ('stock', 'fund'):
        set_order_cost(
            OrderCost(
                open_tax=0,
                close_tax=0,
                open_commission=CFG['fee'],
                close_commission=CFG['fee'],
                close_today_commission=CFG['fee'],
                min_commission=0,
            ),
            type=asset_type,
        )
    set_slippage(FixedSlippage(0))

    g.last_date = None
    g.last_process_at = None
    g.last_record_at = None
    g.last_diagnostic_at = None
    g.day_start = cash
    g.peak_equity = cash
    g.day_stop = False
    g.global_stop = False
    g.forced_exit = False
    g.exit_reason = None
    g.quote_session = None
    g.history = []
    g.fair = None
    g.latest = {}
    g.orders = {}
    g.cancel_until = {}
    g.seen_codes = set()
    g.model_ready_logged = False
    g.exit_started_at = None
    g.exit_blocked_since = None
    g.exit_last_alert_at = None
    g.runtime_feed_stalled = False
    g.last_open_orders = []
    g.known_orders = {}
    g.order_query_failures = 0
    g.order_query_unknown = False
    g.last_order_query_ok = False
    g.position_stop_since = None
    g.position_stop_active = False
    g.exit_cancel_attempts = 0
    g.adverse_last_inventory = _etf_qty(context)
    g.adverse_fill_events = []
    g.mid_history = []
    g.seen_trade_ids = set()
    g.trade_query_failures = 0
    g.last_trade_query_error_at = None
    g.adverse_book = None
    g.adverse_ofi_history = []
    g.last_submitted_price = {'buy': None, 'sell': None}
    g.last_adverse_diag_at = None
    g.adverse_state = None
    g.watchdog_last_cancel_at = None
    g.decision_state = {}
    g.exit_submitted = False
    g.invalid_tick_count = 0

    _subscribe_codes([CFG['etf']])
    run_daily(
        _before_market,
        time=CFG['before_market_time'],
        reference_security=CFG['etf'],
    )
    run_daily(
        _request_break_exit,
        time=CFG['break_exit_time'],
        reference_security=CFG['etf'],
    )
    run_daily(
        _request_close_exit,
        time=CFG['close_exit_time'],
        reference_security=CFG['etf'],
    )
    run_daily(
        _cancel_for_close,
        time=CFG['close_cancel_time'],
        reference_security=CFG['etf'],
    )
    for watchdog_time in _watchdog_times():
        run_daily(
            _feed_watchdog,
            time=watchdog_time,
            reference_security=CFG['etf'],
        )
    log.info(
        'STRATEGY_START 策略启动 CODE_VERSION=%s venue=QMT assets=ETF_ONLY '
        'futures=NONE pcf=NONE soft_inventory=OFF '
        'max_inventory_notional=%.2f max_order_notional=%.2f exit_notional_cap=OFF',
        CODE_VERSION,
        CFG['max_inventory_notional'],
        CFG['max_order_notional'],
    )


def _clock(context):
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


def _decision_log(key, reason, message, *args, level='info', repeat_seconds=None):
    """只在决策原因变化时输出日志，必要时按间隔重复提醒。

    Args:
        key: 决策点标识，同一关键点共用一个状态槽。
        reason: 当前决策原因；与上次相同时默认不再输出。
        message: 百分号格式化的日志模板。
        *args: 日志模板参数。
        level: ``info``/``warning``/``error``。
        repeat_seconds: 原因不变时的重复提醒间隔；None 表示不重复。
    """
    state = getattr(g, 'decision_state', None)
    if state is None:
        state = {}
        g.decision_state = state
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
        'warning': log.warn,
        'error': log.error,
    }.get(level, log.info)
    writer(message, *args)


def _reset_decision(*keys):
    """清除决策日志状态，使下一次进入该状态时重新输出。"""
    state = getattr(g, 'decision_state', None)
    if not state:
        return
    for key in keys:
        state.pop(key, None)


def _subscribe_codes(codes):
    for code in codes:
        subscribe(code, 'tick')


def before_trading_start(context):
    """在每个交易日开始前重置策略状态。

    Args:
        context: JoinQuant 兼容的运行时上下文。
    """
    _start_day(context)


def _before_market(context):
    _start_day(context)
    _subscribe_codes([CFG['etf']])


def _start_day(context):
    now = _clock(context)
    day = now.strftime('%Y-%m-%d')
    if g.last_date == day:
        return
    g.last_date = day
    g.last_process_at = None
    g.last_record_at = None
    g.last_diagnostic_at = None
    g.day_stop = False
    g.forced_exit = False
    g.exit_reason = None
    g.quote_session = None
    g.history = []
    g.fair = None
    g.latest = {}
    g.orders = {}
    g.cancel_until = {}
    g.seen_codes = set()
    g.model_ready_logged = False
    g.exit_started_at = None
    g.exit_blocked_since = None
    g.exit_last_alert_at = None
    g.runtime_feed_stalled = False
    g.last_open_orders = []
    g.known_orders = {}
    g.order_query_failures = 0
    g.order_query_unknown = False
    g.last_order_query_ok = False
    g.position_stop_since = None
    g.position_stop_active = False
    g.exit_cancel_attempts = 0
    g.adverse_last_inventory = _etf_qty(context)
    g.adverse_fill_events = []
    g.mid_history = []
    g.seen_trade_ids = set()
    g.trade_query_failures = 0
    g.last_trade_query_error_at = None
    g.adverse_book = None
    g.adverse_ofi_history = []
    g.last_submitted_price = {'buy': None, 'sell': None}
    g.last_adverse_diag_at = None
    g.adverse_state = None
    g.watchdog_last_cancel_at = None
    g.decision_state = {}
    g.exit_submitted = False
    g.invalid_tick_count = 0
    g.day_start = float(context.portfolio.total_value)
    # 回撤熔断按“当日能否自动恢复：否”设计：峰值与 global_stop 每日重置，
    # 否则一次 1.25% 峰值回撤会让策略此后每天开市即只减仓，直到重启进程。
    g.peak_equity = g.day_start
    g.global_stop = False
    q = _etf_qty(context)
    if q:
        g.day_stop = True
        g.forced_exit = True
        g.exit_reason = 'carry'
        log.warn(
            '%s ETF_CARRY_INVENTORY 检测到隔夜ETF库存 q=%d sellable=%d；'
            '今天只减仓，不新开买入。',
            now.strftime('%H:%M:%S'),
            q,
            _sellable(context),
        )
    log.info(
        '%s ETF_ONLY 日启动 day_start=%.2f available_cash=%.2f q=%d '
        'global_stop=%s',
        day,
        g.day_start,
        float(context.portfolio.available_cash),
        q,
        g.global_stop,
    )


def _position(context):
    positions = context.subportfolios[0].long_positions
    return positions.get(CFG['etf'])


def _etf_qty(context):
    position = _position(context)
    return int(position.total_amount) if position is not None else 0


def _sellable(context):
    position = _position(context)
    if position is None:
        return 0
    return max(0, int(position.closeable_amount))


def _tick_value(tick, names, default=None):
    for name in names:
        if hasattr(tick, name):
            return getattr(tick, name)
        try:
            if name in tick:
                return tick[name]
        except (TypeError, KeyError):
            pass
    return default


def _finite(value):
    try:
        number = float(value)
        return number if np.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def _store_tick(tick, now=None):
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
        count = int(getattr(g, 'invalid_tick_count', 0)) + 1
        g.invalid_tick_count = count
        if count == 1 or count % 200 == 0:
            stamp = now or _clock_from_tick(tick) or dt.datetime.now()
            log.warn(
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
    tick_at = _clock_from_tick(tick)
    g.latest = {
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


def _clock_from_tick(tick):
    value = _tick_value(tick, ('dt', 'time', 'datetime'))
    return _coerce_datetime(value, None)


def _quote_age_seconds(now):
    if not g.latest:
        return float('inf')
    event_at = g.latest.get('event_at')
    if event_at is None:
        return float('inf')
    event_age = max(0.0, (now-event_at).total_seconds())
    received_wall_at = g.latest.get('received_wall_at')
    wall_age = (
        max(0.0, (dt.datetime.now()-received_wall_at).total_seconds())
        if received_wall_at is not None
        else event_age
    )
    return max(event_age, wall_age)


def _quote_unavailable_reason(now):
    """返回当前不可报价的原因；行情可用时返回 None。"""
    if not g.latest:
        return 'missing'
    if g.latest.get('paused'):
        return 'paused'
    if (
        float(g.latest.get('bid', 0.0)) <= 0
        or float(g.latest.get('ask', 0.0)) <= 0
    ):
        # 单边盘口（涨跌停/停牌）：保留行情观测但禁止双边报价。
        return 'book'
    if _quote_age_seconds(now) > CFG['quote_max_age_seconds']:
        return 'stale'
    return None


def _fresh_quote(now):
    return _quote_unavailable_reason(now) is None


def _tick_code(tick):
    value = _tick_value(tick, ('code', 'security', 'symbol'), '')
    return str(value).upper()


def _cfg_time(key):
    parts = str(CFG[key]).split(':')
    seconds = int(parts[2]) if len(parts) > 2 else 0
    return dt.time(int(parts[0]), int(parts[1]), seconds)


def _watchdog_times():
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


def _feed_watchdog(context):
    now = _clock(context)
    if not _session(now):
        return
    if not _quote_window(now) and not g.forced_exit:
        return
    if not g.latest:
        if now.time() < _cfg_time('open_silence_until'):
            return
        age = float('inf')
    else:
        age = _quote_age_seconds(now)
    if age <= CFG['quote_max_age_seconds']:
        return
    if not getattr(g, 'runtime_feed_stalled', False):
        g.runtime_feed_stalled = True
        log.error(
            '%s FEED_WATCHDOG_STALL 行情看门狗检测到停滞 '
            'age=%.3fs max=%.3fs；开始重试撤单。',
            now.strftime('%H:%M:%S'),
            age,
            CFG['quote_max_age_seconds'],
        )
    last_cancel = getattr(g, 'watchdog_last_cancel_at', None)
    if (
        last_cancel is None
        or (now-last_cancel).total_seconds()
        >= CFG['watchdog_cancel_retry_seconds']
    ):
        g.watchdog_last_cancel_at = now
        _cancel_all(etf_only=True)


def _session(clock):
    value = clock.time()
    return (
        _cfg_time('session_morning_start') <= value < _cfg_time('session_morning_end')
        or _cfg_time('session_afternoon_start') <= value < _cfg_time('session_afternoon_end')
    )


def _quote_window(clock):
    value = clock.time()
    return (
        _cfg_time('quote_open_time') <= value < _cfg_time('quote_morning_end')
        or _cfg_time('quote_afternoon_start') <= value < _cfg_time('quote_afternoon_end')
    )


def _request_break_exit(context):
    g.forced_exit = True
    g.exit_reason = g.exit_reason or 'session_break'
    log.warn(
        '%s ETF_BREAK_EXIT 午间退出窗口 q=%d sellable=%d reason=%s；只减仓。',
        _clock(context).strftime('%H:%M:%S'),
        _etf_qty(context),
        _sellable(context),
        g.exit_reason,
    )


def _request_close_exit(context):
    g.forced_exit = True
    g.exit_reason = g.exit_reason or 'close'
    log.warn(
        '%s ETF_CLOSE_EXIT 尾盘退出窗口 q=%d sellable=%d reason=%s；只减仓。',
        _clock(context).strftime('%H:%M:%S'),
        _etf_qty(context),
        _sellable(context),
        g.exit_reason,
    )


def _cancel_for_close(context):
    _cancel_all()


def _normalize_orders(raw):
    if raw is None:
        raise RuntimeError('订单查询返回空对象')
    orders = []
    if hasattr(raw, 'items'):
        for key, order in raw.items():
            if _order_id(order, None) is None:
                try:
                    order.order_id = key
                except Exception:
                    pass
            orders.append(order)
    elif hasattr(raw, 'values'):
        orders = list(raw.values())
    else:
        orders = list(raw)
    known = getattr(g, 'known_orders', None)
    if known is None:
        known = {}
        g.known_orders = known
    for order in orders:
        order_id = _order_id(order, None)
        if order_id is not None:
            known[order_id] = order
    return orders


def _open_orders():
    try:
        raw = get_open_orders()
        orders = _normalize_orders(raw)
    except Exception as exc:
        g.last_order_query_ok = False
        g.last_order_query_error = str(exc) or type(exc).__name__
        g.order_query_failures = int(
            getattr(g, 'order_query_failures', 0)
        ) + 1
        if g.order_query_failures >= CFG['order_query_failure_limit']:
            g.order_query_unknown = True
        last_log = getattr(g, 'last_order_query_error_at', None)
        now_wall = dt.datetime.now()
        if (last_log is None
                or (now_wall-last_log).total_seconds()
                >= CFG['log_throttle_seconds']):
            log.error(
                'ETF_ORDER_QUERY_FAILED 订单查询失败 count=%d error=%s；'
                '继续使用上次订单快照',
                g.order_query_failures,
                exc,
            )
            g.last_order_query_error_at = now_wall
        return list(getattr(g, 'last_open_orders', []))
    previous_failures = int(getattr(g, 'order_query_failures', 0))
    previous_unknown = bool(getattr(g, 'order_query_unknown', False))
    g.order_query_failures = 0
    g.order_query_unknown = False
    g.last_order_query_ok = True
    g.last_order_query_error = None
    g.last_open_orders = list(orders)
    if previous_failures or previous_unknown:
        log.warn(
            '%s ETF_ORDER_QUERY_RECOVERED 订单查询恢复 failures=%d '
            'unknown=%s open=%d；报价限制解除。',
            dt.datetime.now().strftime('%H:%M:%S'),
            previous_failures,
            previous_unknown,
            len(orders),
        )
    return orders


def _open_orders_snapshot():
    orders = _open_orders()
    return orders, bool(getattr(g, 'last_order_query_ok', False))


def _all_orders():
    try:
        raw = get_orders()
        orders = _normalize_orders(raw)
    except Exception as exc:
        last_log = getattr(g, 'last_order_history_error_at', None)
        now_wall = dt.datetime.now()
        if (
            last_log is None
            or (now_wall-last_log).total_seconds()
            >= CFG['log_throttle_seconds']
        ):
            log.error(
                'ETF_ORDER_HISTORY_QUERY_FAILED 历史订单查询失败 error=%s；'
                '成交方向可能暂时无法确定。',
                exc,
            )
            g.last_order_history_error_at = now_wall
        return list(getattr(g, 'known_orders', {}).values())
    return orders


def _order_map():
    values = {}
    for order in _all_orders():
        order_id = _order_id(order, None)
        if order_id is not None:
            values[order_id] = order
    for order in _open_orders():
        order_id = _order_id(order, None)
        if order_id is not None:
            values[order_id] = order
    return values


def _order_security(order):
    return str(_tick_value(
        order,
        ('security', 'symbol', 'stock_code'),
        '',
    )).upper()


def _order_is_buy(order):
    value = _tick_value(order, ('is_buy',), None)
    if value is not None:
        return bool(value)
    side = str(_tick_value(order, ('side', 'order_side'), '')).upper()
    return side in ('BUY', 'BID', 'LONG', 'OPEN_LONG')


def _order_remaining(order):
    remaining = _finite(_tick_value(order, ('remaining',), None))
    if remaining is not None:
        return max(0, int(remaining))
    amount = _finite(_tick_value(order, ('amount', 'quantity'), None))
    filled = _finite(_tick_value(order, ('filled', 'traded_volume'), 0))
    if amount is None:
        return 0
    return max(0, int(amount)-int(filled or 0))


def _order_limit(order):
    return _finite(_tick_value(
        order,
        ('limit_price', 'price', 'order_price'),
        None,
    ))


def _order_id(order, default=-1):
    value = _tick_value(order, ('order_id', 'id'), default)
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _remember(order, now, limit):
    if order is None:
        return
    order_id = _order_id(order, None)
    if order_id is not None:
        g.known_orders[int(order_id)] = order
        g.orders[int(order_id)] = (now, float(limit))


def _cleanup_orders(now):
    orders, query_ok = _open_orders_snapshot()
    if not query_ok:
        return
    active = {_order_id(order) for order in orders}
    for order_id in list(g.orders):
        if order_id not in active:
            del g.orders[order_id]
    for order_id in list(g.cancel_until):
        if order_id not in active and now >= g.cancel_until[order_id]:
            del g.cancel_until[order_id]


def _cancel_all(etf_only=False):
    targets = []
    for order in list(_open_orders()):
        if etf_only and _order_security(order) != CFG['etf']:
            continue
        targets.append(order)
    if targets:
        _decision_log(
            'cancel_all',
            '%s:%d' % (bool(etf_only), len(targets)),
            'ETF_CANCEL_ALL 撤销全部挂单 etf_only=%s count=%d',
            etf_only,
            len(targets),
            repeat_seconds=CFG['decision_log_interval_seconds'],
        )
    for order in targets:
        try:
            cancel_order(order)
        except Exception as exc:
            log.error(
                'ETF_CANCEL_FAILED 撤单失败 order_id=%s error=%s',
                _order_id(order),
                exc,
            )


def _round_price(price, buy):
    tick = CFG['etf_tick']
    units = (
        math.floor(price / tick + 1e-9)
        if buy
        else math.ceil(price / tick - 1e-9)
    )
    return round(units * tick, 6)


def _max_order_qty(price):
    if price <= 0:
        return 0
    return min(int(CFG['max_order_notional'] / price), CFG['max_quote_shares'])


def _risk_stop(context):
    equity = float(context.portfolio.total_value)
    g.peak_equity = max(g.peak_equity, equity)
    if not g.day_stop and equity <= g.day_start * (1.0 - CFG['daily_loss_fraction']):
        g.day_stop = True
        g.exit_reason = g.exit_reason or 'daily_loss'
        log.error(
            '%s ETF_DAY_STOP 触发当日亏损停止 equity=%.2f day_start=%.2f '
            'loss_bp=%.1f limit=%.2f；转为只减仓。',
            _clock(context).strftime('%H:%M:%S'),
            equity,
            g.day_start,
            (equity/g.day_start-1.0)*10000.0,
            g.day_start * (1.0 - CFG['daily_loss_fraction']),
        )
    if not g.global_stop and equity <= g.peak_equity * (1.0 - CFG['drawdown_fraction']):
        g.global_stop = True
        g.exit_reason = g.exit_reason or 'drawdown'
        log.error(
            '%s ETF_DRAWDOWN_STOP 触发回撤停止 equity=%.2f peak=%.2f '
            'drawdown_bp=%.1f limit=%.2f；转为只减仓。',
            _clock(context).strftime('%H:%M:%S'),
            equity,
            g.peak_equity,
            (equity/g.peak_equity-1.0)*10000.0,
            g.peak_equity * (1.0 - CFG['drawdown_fraction']),
        )
    if g.day_stop or g.global_stop:
        g.forced_exit = True
    return g.day_stop or g.global_stop


def _maybe_resume_operational_exit(context, stopped, now):
    if (
        stopped
        or not g.forced_exit
        or g.exit_reason not in (
            'position_stop',
            'session_break',
        )
        or not _quote_window(now)
        or _etf_qty(context) > 0
        or _open_orders()
    ):
        return False
    previous_reason = g.exit_reason
    g.forced_exit = False
    g.exit_reason = None
    g.position_stop_since = None
    g.position_stop_active = False
    log.info(
        '%s ETF_OPERATIONAL_EXIT_CLEARED 操作型退出已解除 reason=%s；恢复报价。',
        now.strftime('%H:%M:%S'),
        previous_reason,
    )
    return True


def _liquidate(context):
    now = _clock(context)
    if g.exit_started_at is None:
        g.exit_started_at = now
    active = _open_orders()
    if not getattr(g, 'last_order_query_ok', False):
        _decision_log(
            'exit_block',
            'order_query',
            '%s ETF_EXIT_WAIT_ORDER_QUERY 等待订单查询；'
            '暂不提交新的退出委托 | 原因=%s',
            now.strftime('%H:%M:%S'),
            getattr(g, 'last_order_query_error', None) or '尚未取得有效委托快照',
            level='error',
            repeat_seconds=CFG['exit_alert_interval_seconds'],
        )
        return
    if active:
        for active_order in active:
            order_id = _order_id(active_order)
            stamp = g.orders.get(order_id, (None, 0.0))[0]
            cancel_after = g.cancel_until.get(order_id)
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
                g.cancel_until[order_id] = now + dt.timedelta(
                    seconds=CFG['cancel_wait_seconds']
                )
                try:
                    cancel_order(active_order)
                    g.exit_cancel_attempts = int(
                        getattr(g, 'exit_cancel_attempts', 0)
                    ) + 1
                    log.info(
                        '%s ETF_EXIT_CANCEL 退出阶段撤单 order_id=%s '
                        'remaining=%d attempts=%d',
                        now.strftime('%H:%M:%S'),
                        order_id,
                        _order_remaining(active_order),
                        g.exit_cancel_attempts,
                    )
                except Exception as exc:
                    log.error(
                        'ETF_EXIT_CANCEL_FAILED 退出阶段撤单失败 '
                        'order_id=%s error=%s',
                        order_id,
                        exc,
                    )
        if (
            g.exit_cancel_attempts >= CFG['exit_cancel_alert_attempts']
            and (
                g.exit_last_alert_at is None
                or (now-g.exit_last_alert_at).total_seconds()
                >= CFG['exit_alert_interval_seconds']
            )
        ):
            log.error(
                '%s ETF_EXIT_CANCEL_ESCALATE 撤单升级 active=%d attempts=%d；'
                '订单状态未确认，不重复提交卖出委托。',
                now.strftime('%H:%M:%S'),
                len(active),
                g.exit_cancel_attempts,
            )
            g.exit_last_alert_at = now
        if (
            g.exit_last_alert_at is None
            or (now-g.exit_last_alert_at).total_seconds()
            >= CFG['exit_alert_interval_seconds']
        ):
            log.error(
                '%s ETF_EXIT_WAIT_CANCEL 等待撤单完成 '
                'active=%d elapsed=%.1fs',
                now.strftime('%H:%M:%S'),
                len(active),
                (now-g.exit_started_at).total_seconds(),
            )
            g.exit_last_alert_at = now
        return
    q = _etf_qty(context)
    if q <= 0:
        if getattr(g, 'exit_submitted', False):
            elapsed = (
                (now-g.exit_started_at).total_seconds()
                if g.exit_started_at is not None
                else 0.0
            )
            log.info(
                '%s ETF_EXIT_COMPLETE 退出完成 reason=%s elapsed=%.1fs',
                now.strftime('%H:%M:%S'),
                g.exit_reason,
                elapsed,
            )
            g.exit_submitted = False
        if g.forced_exit and g.exit_reason not in (
            'position_stop',
            'session_break',
        ):
            # 清仓已经完成但退出状态按设计不可自动解除（carry/daily_loss/
            # drawdown/inventory_hard/close）。这里必须显式说明，否则整个
            # 交易时段既无买单也无卖单，看起来像卡死。
            _decision_log(
                'exit_idle',
                g.exit_reason,
                '%s ETF_EXIT_IDLE 退出已完成且不可自动解除 '
                'reason=%s day_stop=%s global_stop=%s；'
                '本时段不再报价，等待下一次日初重置。',
                now.strftime('%H:%M:%S'),
                g.exit_reason,
                bool(g.day_stop),
                bool(g.global_stop),
                level='warning',
                repeat_seconds=CFG['decision_log_interval_seconds'],
            )
        g.exit_started_at = None
        g.exit_blocked_since = None
        g.exit_cancel_attempts = 0
        g.position_stop_active = False
        return
    if getattr(g, 'order_query_unknown', False):
        _decision_log(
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
    quote = g.latest
    if not quote:
        _decision_log(
            'exit_block',
            'missing_quote',
            '%s ETF_EXIT_BLOCKED 退出被阻止 q=%d reason=missing_quote '
            'exit_reason=%s',
            now.strftime('%H:%M:%S'),
            q,
            g.exit_reason,
            level='error',
            repeat_seconds=CFG['exit_alert_interval_seconds'],
        )
        return
    quote_state = _quote_unavailable_reason(now)
    if quote_state is not None:
        _decision_log(
            'exit_block',
            'quote_%s' % quote_state,
            '%s ETF_EXIT_WAIT_QUOTE 等待有效行情 state=%s age=%.3fs；'
            '暂不提交退出委托。',
            now.strftime('%H:%M:%S'),
            quote_state,
            _quote_age_seconds(now),
            level='warning',
            repeat_seconds=CFG['exit_alert_interval_seconds'],
        )
        return
    amount = min(q, _sellable(context))
    if amount <= 0:
        if (
            g.exit_blocked_since is None
            or (now-g.exit_blocked_since).total_seconds()
            >= CFG['exit_alert_interval_seconds']
        ):
            log.error(
                '%s ETF_EXIT_BLOCKED 退出被阻止 q=%d sellable=%d reason=%s；'
                '请检查 T+1、冻结数量或账户查询状态。',
                now.strftime('%H:%M:%S'),
                q,
                _sellable(context),
                g.exit_reason,
            )
            g.exit_blocked_since = now
        return
    limit = float(quote['bid']) - CFG['exit_limit_ticks'] * CFG['etf_tick']
    low_limit = _finite(quote.get('low_limit'))
    floor = (
        float(low_limit)
        if low_limit is not None and float(low_limit) > 0
        else CFG['etf_tick']
    )
    limit = _round_price(max(limit, floor), True)
    submitted = order(
        CFG['etf'],
        -amount,
        style=LimitOrderStyle(limit),
        pindex=0,
    )
    _remember(submitted, _clock(context), limit)
    if submitted is None:
        log.error(
            'ETF_EXIT_REJECT 退出委托被拒绝 q=%d amount=%d limit=%.6f',
            q,
            amount,
            limit,
        )
    else:
        g.exit_cancel_attempts = 0
        g.exit_submitted = True
        log.warn(
            'ETF_EXIT 提交退出委托 q=%d amount=%d limit=%.6f reason=%s',
            q,
            amount,
            limit,
            g.exit_reason,
        )


def _quote_side(
    context,
    buy,
    price,
    amount,
    risk_reduction=False,
    active_orders=None,
):
    security = CFG['etf']
    side = '买入' if buy else '卖出'
    side_key = 'buy' if buy else 'sell'
    now = _clock(context)
    stamp = now.strftime('%H:%M:%S')
    if active_orders is None:
        active_orders, query_ok = _open_orders_snapshot()
    else:
        query_ok = bool(getattr(g, 'last_order_query_ok', False))
    if not query_ok:
        _decision_log(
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
        if _order_security(order) == security and _order_is_buy(order) == buy
    ]
    quote = g.latest
    if not quote:
        _decision_log(
            ('quote_skip', side_key),
            'no_quote',
            '%s ETF_QUOTE_SKIP 无盘口行情 side=%s；暂不提交委托。',
            stamp,
            side,
            repeat_seconds=CFG['decision_log_interval_seconds'],
        )
        return
    mid = (quote['bid'] + quote['ask']) / 2.0
    if buy:
        inventory_room = CFG['max_inventory_notional'] - _etf_qty(context) * mid
        reserved_notional = 0.0
        for active_order in active:
            limit = _order_limit(active_order)
            if limit is None or limit <= 0:
                amount = 0
                _decision_log(
                    ('quote_skip', side_key),
                    'active_limit_unknown',
                    '%s ETF_QUOTE_SKIP 挂单价格未知 side=%s；'
                    '先确认订单状态再报价。',
                    stamp,
                    side,
                    repeat_seconds=CFG['decision_log_interval_seconds'],
                )
                break
            reserved_notional += _order_remaining(active_order) * max(mid, limit)
        inventory_room -= reserved_notional
        if inventory_room < -1e-6:
            amount = 0
    for active_order in active:
        order_id = _order_id(active_order)
        stamp_at, old_price = g.orders.get(order_id, (None, float('nan')))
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
        elif _order_remaining(active_order) > amount:
            cancel_reason = 'downsize'
        elif repricing:
            cancel_reason = 'reprice'
        elif age >= CFG['quote_ttl_seconds']:
            cancel_reason = 'ttl'
        if cancel_reason is None:
            continue
        g.cancel_until[order_id] = now + dt.timedelta(
            seconds=CFG['cancel_wait_seconds']
        )
        try:
            cancel_order(active_order)
            log.info(
                '%s ETF_QUOTE_CANCEL 撤销报价 side=%s order_id=%s reason=%s '
                'order_price=%.6f target_price=%.6f remaining=%d age=%.1fs',
                stamp,
                side,
                order_id,
                cancel_reason,
                old_price,
                price,
                _order_remaining(active_order),
                age,
            )
        except Exception as exc:
            log.error(
                'ETF_QUOTE_CANCEL_FAILED 报价撤单失败 side=%s order_id=%s '
                'error=%s',
                side,
                order_id,
                exc,
            )
        return
    if active or any(until > now for until in g.cancel_until.values()):
        _decision_log(
            ('quote_wait', side_key),
            'active' if active else 'cooldown',
            '%s ETF_QUOTE_WAIT 等待挂单状态确认 side=%s active=%d '
            'pending_cancel=%d；不重复下单。',
            stamp,
            side,
            len(active),
            sum(1 for until in g.cancel_until.values() if until > now),
            repeat_seconds=CFG['decision_log_interval_seconds'],
        )
        return
    _reset_decision(('quote_wait', side_key))
    if amount <= 0:
        _decision_log(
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
    _reset_decision(('quote_skip', side_key))
    if buy or risk_reduction:
        price = min(price, quote['bid'])
    else:
        price = max(price, quote['ask'])
    for other_order in active_orders:
        if (
            _order_security(other_order) != security
            or _order_is_buy(other_order) == buy
        ):
            continue
        other = _order_limit(other_order)
        if other is None:
            _decision_log(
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
            other_id = _order_id(other_order)
            g.cancel_until[other_id] = now + dt.timedelta(
                seconds=CFG['cancel_wait_seconds']
            )
            try:
                cancel_order(other_order)
            except Exception:
                pass
            return
        guarded = (
            min(price, other - CFG['etf_tick'])
            if buy
            else max(price, other + CFG['etf_tick'])
        )
        if guarded != price:
            _decision_log(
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
        _decision_log(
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
        _decision_log(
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
        cash = float(context.subportfolios[0].available_cash)
        cash_qty = int(
            cash / (price * (1.0 + CFG['fee'])) / CFG['etf_lot']
        ) * CFG['etf_lot']
        room_qty = max(0.0, inventory_room) / max(mid, price)
        capped = min(amount, room_qty, cash_qty)
        if capped < amount:
            _decision_log(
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
        amount = capped
    else:
        sellable = _sellable(context)
        if sellable < amount:
            _decision_log(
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
        _decision_log(
            ('quote_skip', side_key),
            'lot_rounding',
            '%s ETF_QUOTE_SKIP 数量取整后为零 side=%s cash=%.2f '
            'inventory_room=%.2f sellable=%d price=%.6f',
            stamp,
            side,
            float(context.subportfolios[0].available_cash),
            inventory_room if buy else 0.0,
            _sellable(context),
            price,
            repeat_seconds=CFG['decision_log_interval_seconds'],
        )
        return
    submitted = order(
        security,
        amount if buy else -amount,
        style=LimitOrderStyle(price),
        pindex=0,
    )
    _remember(submitted, now, price)
    if submitted is None:
        log.warn(
            '%s ETF_ORDER_REJECT 委托被拒绝 side=%s price=%.6f amount=%d',
            stamp,
            side,
            price,
            amount,
        )
        return
    g.last_submitted_price['buy' if buy else 'sell'] = float(price)
    _reset_decision(
        ('quote_skip', side_key),
        ('quote_cap', side_key),
        ('quote_wait', side_key),
    )
    log.info(
        '%s ETF_QUOTE 提交报价 side=%s price=%.6f amount=%d bid=%.6f ask=%.6f',
        stamp,
        side,
        price,
        amount,
        quote['bid'],
        quote['ask'],
    )


def _latest_mid():
    """返回当前盘口的中间价；单边盘口用存留边，缺盘口返回 0.0。"""
    if not g.latest:
        return 0.0
    bid = float(g.latest['bid'])
    ask = float(g.latest['ask'])
    if bid > 0 and ask > 0:
        return (bid + ask) / 2.0
    return max(bid, ask)


def _append_history(now):
    if not g.latest:
        return
    mid = _latest_mid()
    bid_volume = g.latest['bid_volume']
    ask_volume = g.latest['ask_volume']
    total_volume = bid_volume + ask_volume
    micro = (
        (g.latest['bid'] * ask_volume + g.latest['ask'] * bid_volume)
        / total_volume
        if total_volume > 0 and g.latest['bid'] > 0 and g.latest['ask'] > 0
        else mid
    )
    g.history.append((now, mid, micro))
    cutoff = now - dt.timedelta(seconds=CFG['history_seconds'])
    g.history = [item for item in g.history if item[0] >= cutoff]
    if g.fair is None:
        g.fair = micro
    else:
        alpha = CFG['fair_ema_alpha']
        g.fair = (1.0 - alpha) * g.fair + alpha * micro


def _trend_bps(now):
    if len(g.history) < 2:
        return 0.0
    target = now - dt.timedelta(seconds=CFG['trend_window_seconds'])
    older = [item for item in g.history if item[0] <= target]
    reference = older[-1] if older else g.history[0]
    if reference[1] <= 0:
        return 0.0
    return (g.history[-1][1] / reference[1] - 1.0) * 10000.0


def _coerce_datetime(value, fallback):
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


def _record_mid_snapshot(event_time, mid):
    event_time = _coerce_datetime(event_time, None)
    mid = _finite(mid)
    if event_time is None or mid is None or mid <= 0:
        return False
    history = getattr(g, 'mid_history', None)
    if history is None:
        history = []
        g.mid_history = history
    if history and history[-1][0] == event_time:
        history[-1] = (event_time, float(mid))
    else:
        bisect.insort(history, (event_time, float(mid)))
    latest = history[-1][0]
    cutoff = latest-dt.timedelta(seconds=_mid_history_keep_seconds())
    g.mid_history = [row for row in history if row[0] >= cutoff]
    return True


def _snapshot_nearest(target_time, tolerance_seconds):
    history = getattr(g, 'mid_history', [])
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


def _snapshot_at_or_after(target_time, tolerance_seconds):
    history = getattr(g, 'mid_history', [])
    if not history:
        return None
    index = bisect.bisect_left(history, (target_time, float('-inf')))
    if index >= len(history):
        return None
    stamp, mid = history[index]
    if (stamp-target_time).total_seconds() <= tolerance_seconds:
        return stamp, mid
    return None


def _trade_values(raw):
    if raw is None:
        return []
    if hasattr(raw, 'values'):
        return list(raw.values())
    return list(raw)


def _query_trade_records():
    try:
        raw = get_trades()
    except Exception as exc:
        g.trade_query_failures = int(
            getattr(g, 'trade_query_failures', 0)
        ) + 1
        now_wall = dt.datetime.now()
        last_log = getattr(g, 'last_trade_query_error_at', None)
        if (
            last_log is None
            or (now_wall-last_log).total_seconds()
            >= CFG['log_throttle_seconds']
        ):
            log.error(
                'TRADE_QUERY_FAILED 成交查询失败 count=%d error=%s；'
                '不会把库存变化直接视为成交。',
                g.trade_query_failures,
                exc,
            )
            g.last_trade_query_error_at = now_wall
        return []
    g.trade_query_failures = 0
    g.last_trade_query_error_at = None
    return _trade_values(raw)


def _resolve_trade_side(trade, order_map):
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


def _ingest_trade_events(now, mid):
    events = getattr(g, 'adverse_fill_events', [])
    seen = getattr(g, 'seen_trade_ids', None)
    if seen is None:
        seen = set()
        g.seen_trade_ids = seen
    unresolved = getattr(g, 'unresolved_trade_ids', None)
    if unresolved is None:
        unresolved = set()
        g.unresolved_trade_ids = unresolved
    added = []
    order_map = None
    for trade in _query_trade_records():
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
            order_map = _order_map()
        side = _resolve_trade_side(trade, order_map)
        if side is None:
            if trade_id not in unresolved:
                log.error(
                    'TRADE_DIRECTION_UNRESOLVED 成交方向未确定 '
                    'trade_id=%s order_id=%s；该成交将重试，暂不计入。',
                    trade_id,
                    _tick_value(trade, ('order_id',), ''),
                )
                unresolved.add(trade_id)
            continue
        if event_time is None:
            log.error(
                'TRADE_TIME_INVALID 成交时间无效 '
                'trade_id=%s value=%s；该成交已丢弃。',
                trade_id,
                raw_time,
            )
            seen.add(trade_id)
            continue
        if (
            event_time-now
        ).total_seconds() > CFG['markout_mid_tolerance_seconds']:
            log.error(
                'TRADE_TIME_FUTURE 成交时间晚于当前时间 '
                'trade_id=%s value=%s；该成交已丢弃。',
                trade_id,
                raw_time,
            )
            seen.add(trade_id)
            continue
        unresolved.discard(trade_id)
        mid_at_fill = _snapshot_nearest(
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
            'marks': {},
            'mark_actual_seconds': {},
            'missed': set(),
        }
        events.append(event)
        added.append(event)
        seen.add(trade_id)
        log.warn(
            'ETF_FILL 成交回报 side=%s qty=%d price=%.6f mid=%.6f '
            'spread_capture_bp=%.2f order_id=%s',
            side,
            amount,
            float(price),
            fill_mid if fill_mid is not None else 0.0,
            float(spread_capture) if spread_capture is not None else 0.0,
            _tick_value(trade, ('order_id',), ''),
        )
    g.adverse_fill_events = events
    return added


def _fill_due_markouts(event, now, horizons):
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
        snapshot = _snapshot_at_or_after(target, tolerance)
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


def _refresh_trade_markouts(now, mid):
    horizons = tuple(
        int(value) for value in CFG['adverse_markout_horizons']
    )
    _ingest_trade_events(now, mid)
    events = getattr(g, 'adverse_fill_events', [])
    for event in events:
        _fill_due_markouts(event, now, horizons)
    return events


def _markout_bps(side, fill_price, mid_price):
    if fill_price <= 0 or mid_price <= 0:
        return 0.0
    direction = 1.0 if side == 'buy' else -1.0
    return direction*(mid_price-fill_price)/fill_price*10000.0


def _weighted_mean(values):
    total_weight = sum(max(0.0, float(weight)) for _, weight in values)
    if total_weight <= 0:
        return None
    return sum(value*max(0.0, float(weight))
               for value, weight in values)/total_weight


def _adverse_widen_ticks(risk_bps):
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


def _update_adverse_selection(now, q, mid, trend_bps):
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
        g.adverse_last_inventory = q
        return neutral

    horizons = tuple(int(value) for value in CFG['adverse_markout_horizons'])
    events = _refresh_trade_markouts(now, mid)

    g.adverse_last_inventory = q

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

    bid = g.latest['bid']
    ask = g.latest['ask']
    bid_volume = g.latest['bid_volume']
    ask_volume = g.latest['ask_volume']
    total_depth = bid_volume+ask_volume
    imbalance = (
        (bid_volume-ask_volume)/total_depth if total_depth > 0 else 0.0
    )
    current_book = {
        'bid': bid, 'ask': ask,
        'bid_volume': bid_volume, 'ask_volume': ask_volume,
    }
    previous_book = g.adverse_book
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
    g.adverse_book = current_book
    g.adverse_ofi_history.append((now, ofi, max(total_depth, 1.0)))
    cutoff = now-dt.timedelta(seconds=CFG['adverse_flow_window_seconds'])
    g.adverse_ofi_history = [
        row for row in g.adverse_ofi_history if row[0] >= cutoff
    ]
    depth_average = max(
        1.0,
        sum(row[2] for row in g.adverse_ofi_history)
        / max(len(g.adverse_ofi_history), 1),
    )
    ofi_clip = CFG['adverse_ofi_clip']
    ofi_norm = float(np.clip(
        sum(row[1] for row in g.adverse_ofi_history)/depth_average,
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
    previous_state = getattr(g, 'adverse_state', None)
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
            writer = log.warn if (paused_now or widened) else log.info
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
    g.adverse_state = state
    diagnostic_due = (
        g.last_adverse_diag_at is None
        or (now-g.last_adverse_diag_at).total_seconds()
        >= CFG['diagnostic_interval_seconds']
    )
    if diagnostic_due and (events or negative_flow or positive_flow):
        log.info(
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
        g.last_adverse_diag_at = now
    return state


def _handle_decision(context):
    now = _clock(context)
    stamp = now.strftime('%H:%M:%S')
    _cleanup_orders(now)
    if (
        getattr(g, 'order_query_unknown', False)
        or not getattr(g, 'last_order_query_ok', False)
    ):
        _decision_log(
            'order_query',
            'blocked',
            '%s ETF_ORDER_QUERY_BLOCK 订单查询不可用；已暂停报价 '
            'failures=%d unknown=%s | 原因=%s',
            stamp,
            int(getattr(g, 'order_query_failures', 0)),
            bool(getattr(g, 'order_query_unknown', False)),
            getattr(g, 'last_order_query_error', None) or '尚未取得有效委托快照',
            level='error',
            repeat_seconds=CFG['decision_log_interval_seconds'],
        )
        return
    if not _session(now):
        _decision_log(
            'session',
            'closed',
            '%s ETF_SESSION_CLOSED 非交易时段；停止报价并撤销挂单。',
            stamp,
        )
        _reset_decision('exit', 'quote', 'window')
        _cancel_all(etf_only=True)
        return
    _decision_log(
        'session',
        'open',
        '%s ETF_SESSION_OPEN 交易时段内；决策循环运行中。',
        stamp,
    )

    session = 'morning' if now.time() < dt.time(11, 30) else 'afternoon'
    if session != g.quote_session:
        if (
            not g.day_stop
            and not g.global_stop
            and _etf_qty(context) == 0
        ):
            previous_reason = g.exit_reason
            g.forced_exit = False
            g.exit_reason = None
            if previous_reason is not None:
                log.info(
                    '%s ETF_SESSION_RESET 切换交易时段 session=%s；'
                    '已清除退出原因 %s。',
                    stamp,
                    session,
                    previous_reason,
                )
                _reset_decision('exit', 'exit_quote')
        g.quote_session = session

    stopped = _risk_stop(context)
    _maybe_resume_operational_exit(context, stopped, now)
    if stopped or g.forced_exit:
        exit_reason = g.exit_reason or 'risk_stop'
        _decision_log(
            'exit',
            exit_reason,
            '%s ETF_LIQUIDATE_ENTER 进入只减仓模式 reason=%s q=%d '
            'sellable=%d equity=%.2f open_orders=%d',
            stamp,
            exit_reason,
            _etf_qty(context),
            _sellable(context),
            float(context.portfolio.total_value),
            len(getattr(g, 'last_open_orders', [])),
            level='warning',
        )
        _liquidate(context)
        return
    _reset_decision('exit')

    quote_state = _quote_unavailable_reason(now)
    if quote_state is not None:
        _decision_log(
            'quote',
            quote_state,
            '%s ETF_QUOTE_UNAVAILABLE 行情不可用 state=%s age=%.3fs '
            'max=%.3fs；撤销挂单并等待。',
            stamp,
            quote_state,
            _quote_age_seconds(now),
            CFG['quote_max_age_seconds'],
            level='warning',
            repeat_seconds=CFG['decision_log_interval_seconds'],
        )
        _cancel_all(etf_only=True)
        return
    _reset_decision('quote')

    if not _quote_window(now):
        _decision_log(
            'window',
            'closed',
            '%s ETF_QUOTE_WINDOW_CLOSED 不在报价窗口；撤销挂单。',
            stamp,
        )
        _cancel_all(etf_only=True)
        return
    _reset_decision('window')

    _append_history(now)
    if g.fair is None:
        _decision_log(
            'model',
            'warmup',
            '%s MODEL_WARMUP 公允价值尚未就绪 history=%d；暂不报价。',
            stamp,
            len(g.history),
        )
        return
    _reset_decision('model')
    q = _etf_qty(context)
    equity = float(context.portfolio.total_value)
    price = (g.latest['bid'] + g.latest['ask']) / 2.0
    if price <= 0:
        return
    position = _position(context)
    if q == 0:
        if g.position_stop_active:
            log.info(
                '%s ETF_POSITION_STOP_CLEARED 持仓止损解除 reason=flat',
                stamp,
            )
        g.position_stop_since = None
        g.position_stop_active = False
    elif position is not None and float(position.avg_cost) > 0:
        position_loss_bps = (
            price/float(position.avg_cost)-1.0
        )*10000.0
        if position_loss_bps <= -CFG['position_stop_bps']:
            if not g.position_stop_active:
                log.warn(
                    '%s ETF_POSITION_STOP_ARMED 持仓浮亏超限，暂停买入 '
                    'loss_bp=%.1f avg_cost=%.6f mid=%.6f hold=%.0fs',
                    stamp,
                    position_loss_bps,
                    float(position.avg_cost),
                    price,
                    CFG['position_stop_seconds'],
                )
            g.position_stop_active = True
            if g.position_stop_since is None:
                g.position_stop_since = now
            if (
                (now-g.position_stop_since).total_seconds()
                >= CFG['position_stop_seconds']
            ):
                g.forced_exit = True
                g.exit_reason = g.exit_reason or 'position_stop'
                log.warn(
                    '%s ETF_POSITION_STOP 持仓止损触发 '
                    'loss_bp=%.1f elapsed=%.0fs',
                    now.strftime('%H:%M:%S'),
                    position_loss_bps,
                    (now-g.position_stop_since).total_seconds(),
                )
                _liquidate(context)
                return
        else:
            if g.position_stop_active:
                log.info(
                    '%s ETF_POSITION_STOP_CLEARED 持仓止损解除 '
                    'loss_bp=%.1f；恢复买入。',
                    stamp,
                    position_loss_bps,
                )
            g.position_stop_since = None
            g.position_stop_active = False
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
        g.day_stop = True
        g.forced_exit = True
        g.exit_reason = g.exit_reason or 'inventory_hard'
        _decision_log(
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
        _liquidate(context)
        return
    _reset_decision('inventory')

    inventory_ratio = (q - target_q) / float(skew_scale_qty)
    reservation = g.fair * (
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
        min(reservation - half, g.latest['bid']),
        True,
    )
    sell_price = _round_price(
        max(reservation + half, g.latest['ask']),
        False,
    )
    high_limit = _finite(g.latest.get('high_limit'))
    low_limit = _finite(g.latest.get('low_limit'))
    if high_limit is not None and float(high_limit) > 0:
        buy_price = min(buy_price, float(high_limit))
        sell_price = min(sell_price, float(high_limit))
    if low_limit is not None and float(low_limit) > 0:
        buy_price = max(buy_price, float(low_limit))
        sell_price = max(sell_price, float(low_limit))
    trend = _trend_bps(now)
    adverse = _update_adverse_selection(now, q, price, trend)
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

    order_snapshot, order_snapshot_ok = _open_orders_snapshot()
    if not order_snapshot_ok:
        log.error(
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
    elif g.position_stop_active:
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
    elif _sellable(context) <= 0:
        sell_block = 'not_sellable'
    sell_qty = 0
    if not sell_block:
        sell_qty = int(min(q, _max_order_qty(sell_price) * adverse['sell_size_mult']) / lot) * lot

    diagnostic_due = (
        g.last_diagnostic_at is None
        or (now - g.last_diagnostic_at).total_seconds()
        >= CFG['diagnostic_interval_seconds']
    )
    if diagnostic_due:
        log.info(
            '%s ETF_DIAG 策略诊断 q=%d inventory_value=%.2f '
            'max_inventory_notional=%.2f fair=%.6f bid=%.6f ask=%.6f '
            'trend_bp=%.3f skew=%.3f reservation=%.6f half=%.6f '
            'buy=%d@%.6f sell=%d@%.6f buy_block=%s sell_block=%s '
            'equity=%.2f available_cash=%.2f',
            now.strftime('%H:%M:%S'),
            q,
            inventory_value,
            CFG['max_inventory_notional'],
            g.fair,
            g.latest['bid'],
            g.latest['ask'],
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
            float(context.subportfolios[0].available_cash),
        )
        g.last_diagnostic_at = now
        if not g.model_ready_logged:
            log.info('%s MODEL_READY 模型就绪 mode=ETF_ONLY_NO_HEDGE',
                     now.strftime('%H:%M:%S'))
            g.model_ready_logged = True

    before = _etf_qty(context)
    _quote_side(
        context,
        False,
        sell_price,
        sell_qty,
        active_orders=order_snapshot,
    )
    if _etf_qty(context) == before:
        buy_snapshot, buy_snapshot_ok = _open_orders_snapshot()
        if not buy_snapshot_ok:
            log.error(
                '%s ETF_BUY_SNAPSHOT_BLOCK 买单快照不可用；暂不提交买单。',
                now.strftime('%H:%M:%S'),
            )
            return
        _quote_side(
            context,
            True,
            buy_price,
            buy_qty,
            active_orders=buy_snapshot,
        )
    else:
        _cancel_all(etf_only=True)

    if (
        g.last_record_at is None
        or (now - g.last_record_at).total_seconds()
        >= CFG['record_interval_seconds']
    ):
        record(
            etf_qty=q,
            fair=g.fair,
            mid=price,
            trend_bps=trend,
            equity=equity,
            inventory_value=inventory_value,
            max_inventory_notional=CFG['max_inventory_notional'],
            forced_exit=g.forced_exit,
            adverse_buy_bps=adverse['buy_markout_bps'],
            adverse_sell_bps=adverse['sell_markout_bps'],
            adverse_buy_pause=int(adverse['buy_pause']),
            adverse_sell_pause=int(adverse['sell_pause']),
        )
        g.last_record_at = now


def handle_tick(context, tick):
    """处理单个 ETF Tick 并驱动策略决策。

    Args:
        context: JoinQuant 兼容的运行时上下文。
        tick: 最新 Tick 行情对象。
    """
    code = _tick_code(tick)
    if not code:
        return
    now = _clock(context)
    if g.last_date != now.strftime('%Y-%m-%d'):
        _start_day(context)
        _subscribe_codes([CFG['etf']])
    if code != CFG['etf']:
        return
    _store_tick(tick, now)
    tick_at = g.latest.get('event_at')
    if tick_at is not None:
        mid = _latest_mid()
        _record_mid_snapshot(tick_at, mid)
        _refresh_trade_markouts(now, mid)
    recovered_from_feed_stall = getattr(g, 'runtime_feed_stalled', False)
    if recovered_from_feed_stall:
        g.runtime_feed_stalled = False
        g.watchdog_last_cancel_at = None
        if g.forced_exit:
            log.warn(
                '%s FEED_RECOVERED 行情已恢复；继续执行清仓。',
                now.strftime('%H:%M:%S'),
            )
            _liquidate(context)
        else:
            _cancel_all(etf_only=True)
            log.warn(
                '%s FEED_RECOVERED 行情已恢复；预热 Tick 不提交报价。',
                now.strftime('%H:%M:%S'),
            )
        return
    if code not in g.seen_codes:
        g.seen_codes.add(code)
        log.info(
            '%s TICK_FEED 收到 Tick %s bid=%.6f ask=%.6f',
            now.strftime('%H:%M:%S'),
            code,
            g.latest.get('bid', 0.0),
            g.latest.get('ask', 0.0),
        )
    interval = (
        CFG['exit_process_interval_seconds']
        if g.forced_exit
        else CFG['process_interval_seconds']
    )
    if (
        g.last_process_at is not None
        and (now - g.last_process_at).total_seconds() < interval
    ):
        return
    g.last_process_at = now
    _handle_decision(context)


def after_trading_end(context):
    """撤销未完成委托并记录日终结果。

    Args:
        context: JoinQuant 兼容的运行时上下文。
    """
    _cancel_all()
    q = _etf_qty(context)
    equity = float(context.portfolio.total_value)
    pnl = equity - g.day_start
    position = _position(context)
    if q:
        log.error(
            'ETF_DAY_RESIDUAL 收盘仍有ETF库存 q=%d sellable=%d avg_cost=%.6f；'
            '按平台权益计损益。',
            q,
            _sellable(context),
            float(position.avg_cost) if position is not None else 0.0,
        )
    log.info(
        '日终 ETF_ONLY equity=%.2f day_start=%.2f pnl=%.2f pnl_bp=%.1f q=%d '
        'exit_reason=%s day_stop=%s global_stop=%s forced_exit=%s',
        equity,
        g.day_start,
        pnl,
        (pnl/g.day_start*10000.0) if g.day_start > 0 else 0.0,
        q,
        g.exit_reason,
        g.day_stop,
        g.global_stop,
        g.forced_exit,
    )
    record(
        day_pnl=pnl,
        residual_etf=q,
        ending_equity=equity,
        model_ready=1.0 if g.model_ready_logged else 0.0,
    )
