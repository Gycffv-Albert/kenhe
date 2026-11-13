"""QMT 实时行情数据源。"""

from __future__ import annotations

import datetime as dt
import queue
import threading
from collections.abc import Iterable
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
from xtquant import xtdata

from .models import RuntimeLogger, TickSnapshot
from .settings import FeedSettings
from .symbols import jq_to_qmt, qmt_to_jq

INSTRUMENT_START_SENTINEL = dt.date(2020, 1, 1)
INSTRUMENT_END_SENTINEL = dt.date(2099, 12, 31)


def _first(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        if isinstance(value, (list, tuple, np.ndarray)):
            if len(value) == 0:
                return default
            value = value[0]
        number = float(value)
        return number if np.isfinite(number) else default
    except (TypeError, ValueError):
        return default


class QmtFeed:
    """xtquant 实时行情适配器。"""

    def __init__(
        self,
        *,
        ip: str = "127.0.0.1",
        port: int = 58610,
        logger: RuntimeLogger | None = None,
        settings: FeedSettings | None = None,
    ):
        """初始化 QMT 行情连接。

        Args:
            ip: MiniQMT 行情服务地址。
            port: MiniQMT 行情服务端口。
            logger: 共享日志记录器。
            settings: 行情读取配置。
        """
        self.settings = settings or FeedSettings()
        self.logger = logger or RuntimeLogger()
        self.xtdata = xtdata
        self.xtdata.enable_hello = False
        self.logger.info("QMT_DATA_CONNECT 连接行情服务 ip=%s port=%s", ip, port)
        try:
            if ip and ip != "127.0.0.1":
                self.xtdata.connect(ip=ip, port=port)
            else:
                self.xtdata.connect(port=port)
            self.logger.info(
                "QMT_DATA_CONNECTED 行情服务已连接 ip=%s port=%s", ip, port
            )
        except Exception as exc:
            self.logger.warn(
                "QMT_DATA_CONNECT_FALLBACK 指定地址连接失败 ip=%s port=%s "
                "error=%s；改用默认连接。",
                ip,
                port,
                exc,
            )
            self.xtdata.connect()
        self._events: queue.Queue[TickSnapshot] = queue.Queue()
        self._lock = threading.Lock()
        self._subscriptions: dict[str, int | None] = {}
        self._reverse: dict[str, str] = {}
        self._details: dict[str, dict[str, Any]] = {}
        self.latest: dict[str, TickSnapshot] = {}
        self._dropped_ticks = 0

    def _details_for(self, qmt_code: str) -> dict[str, Any]:
        if qmt_code not in self._details:
            value = self.xtdata.get_instrument_detail(qmt_code)
            self._details[qmt_code] = value or {}
        return self._details[qmt_code]

    def _snapshot(self, qmt_code: str, row: dict[str, Any]) -> TickSnapshot | None:
        if not row:
            return None
        jq_code = self._reverse.get(qmt_code, qmt_to_jq(qmt_code))
        if "timetag" in row and row["timetag"]:
            tick_dt = pd.Timestamp(str(row["timetag"]))
        else:
            raw_time = row.get("time")
            if raw_time is None:
                tick_dt = pd.Timestamp.now()
            else:
                tick_dt = (
                    pd.to_datetime(raw_time, unit="ms", utc=True)
                    .tz_convert("Asia/Shanghai")
                    .tz_localize(None)
                )
        # _first 已过滤 NaN/inf；lastPrice 与 stockStatus 同样走 _first，
        # 避免 NaN 为真值绕过校验、int(NaN) 抛错导致回调线程丢弃同批 Tick。
        last = _first(row.get("lastPrice"))
        bid = _first(row.get("bidPrice"))
        ask = _first(row.get("askPrice"))
        paused = int(_first(row.get("stockStatus"))) in (1, 2)
        if bid > 0 and ask > 0 and ask < bid:
            return None
        if bid <= 0 and ask <= 0 and last <= 0 and not paused:
            # 停牌或无盘口：保留 Tick 使 paused/最新价可观测，盘口记 0；
            # 无任何可用信息时才丢弃。
            return None
        if last <= 0:
            last = (bid + ask) / 2.0 if bid > 0 and ask > 0 else max(bid, ask)
        if last <= 0:
            return None
        detail = self._details_for(qmt_code)
        return TickSnapshot(
            code=jq_code,
            dt=pd.Timestamp(tick_dt),
            current=last,
            b1_p=bid,
            a1_p=ask,
            b1_v=_first(row.get("bidVol")),
            a1_v=_first(row.get("askVol")),
            high_limit=float(
                detail.get("UpStopPrice") or last * self.settings.limit_up_multiplier
            ),
            low_limit=float(
                detail.get("DownStopPrice")
                or last * self.settings.limit_down_multiplier
            ),
            paused=paused,
            source_volume=float(row.get("volume") or 0.0),
            source_pvolume=float(row.get("pvolume") or 0.0),
        )

    def _on_data(self, payload: dict[str, Any]) -> None:
        for qmt_code, rows in payload.items():
            if isinstance(rows, dict):
                rows = [rows]
            for row in rows or []:
                try:
                    tick = self._snapshot(qmt_code, dict(row))
                except Exception as exc:
                    # 单条解析失败只丢该条，不让回调线程整批丢失其它合约。
                    self.logger.warn(
                        "QMT_TICK_PARSE_FAILED 解析 Tick 失败 code=%s error=%s",
                        qmt_code,
                        exc,
                    )
                    continue
                if tick is None:
                    self._dropped_ticks += 1
                    if self._dropped_ticks == 1 or self._dropped_ticks % 500 == 0:
                        self.logger.warn(
                            "QMT_TICK_DROPPED 丢弃无效 Tick code=%s count=%d；"
                            "盘口缺失或价格非法。",
                            qmt_code,
                            self._dropped_ticks,
                        )
                    continue
                with self._lock:
                    self.latest[tick.code] = tick
                self._events.put(tick)

    def subscribe(self, codes: Iterable[str]) -> None:
        """订阅指定证券的 Tick 行情。

        Args:
            codes: JoinQuant 格式证券代码集合。
        """
        for jq_code in codes:
            qmt_code = jq_to_qmt(jq_code)
            self._reverse[qmt_code] = jq_code
            if qmt_code in self._subscriptions:
                continue
            subscription = self.xtdata.subscribe_quote(
                qmt_code,
                period="tick",
                callback=self._on_data,
            )
            self._subscriptions[qmt_code] = subscription
            self.logger.info(
                "QMT_SUBSCRIBE 订阅行情 %s -> %s id=%s",
                jq_code,
                qmt_code,
                subscription,
            )
            initial = self.xtdata.get_full_tick([qmt_code]).get(qmt_code)
            if initial:
                tick = self._snapshot(qmt_code, dict(initial))
                if tick is not None:
                    # 盘前/断线重连时 get_full_tick 可能返回上一交易日快照，
                    # 入队会把引擎交易日拉回昨日并补跑昨日回调（真实撤单）。
                    if tick.dt.date() >= dt.date.today():
                        with self._lock:
                            self.latest[tick.code] = tick
                        self._events.put(tick)
                    else:
                        self.logger.warn(
                            "QMT_STALE_SNAPSHOT_SKIPPED 忽略非当日初始快照 "
                            "%s tick=%s；等待实时行情。",
                            jq_code,
                            tick.dt,
                        )

    def unsubscribe(self, codes: Iterable[str]) -> None:
        """取消订阅指定证券行情。

        Args:
            codes: JoinQuant 格式证券代码集合。
        """
        for jq_code in codes:
            qmt_code = jq_to_qmt(jq_code)
            subscription = self._subscriptions.pop(qmt_code, None)
            if subscription is None:
                continue
            try:
                self.xtdata.unsubscribe_quote(subscription)
                self.logger.info(
                    "QMT_UNSUBSCRIBE 取消订阅 %s id=%s",
                    jq_code,
                    subscription,
                )
            except Exception as exc:
                self.logger.warn(
                    "QMT_UNSUBSCRIBE_FAILED 取消订阅失败 %s id=%s error=%s",
                    jq_code,
                    subscription,
                    exc,
                )

    def close(self) -> None:
        """取消全部 QMT 行情订阅。"""
        self.unsubscribe(list(self._reverse.values()))

    def remember(self, tick: TickSnapshot) -> None:
        """线程安全地缓存最新 Tick 快照。"""
        with self._lock:
            self.latest[tick.code] = tick

    def poll(self, timeout: float = 0.0) -> TickSnapshot | None:
        """从行情队列读取一个 Tick。"""
        try:
            return (
                self._events.get(timeout=timeout)
                if timeout > 0
                else self._events.get_nowait()
            )
        except queue.Empty:
            return None

    def settlement(self, codes: list[str], previous_date: dt.date) -> dict[str, float]:
        """读取 QMT 上一交易日结算价。

        Args:
            codes: 证券代码列表。
            previous_date: 上一交易日。

        Returns:
            证券代码与结算价的映射。

        Raises:
            KeyError: QMT 未返回有效结算价时抛出。
        """
        result: dict[str, float] = {}
        qmt_codes = [jq_to_qmt(code) for code in codes]
        full = self.xtdata.get_full_tick(qmt_codes)
        for jq_code, qmt_code in zip(codes, qmt_codes, strict=False):
            value = float((full.get(qmt_code) or {}).get("lastSettlementPrice") or 0.0)
            if value <= 0:
                history = self.xtdata.get_market_data_ex(
                    ["lastSettlementPrice"],
                    [qmt_code],
                    period="tick",
                    start_time=previous_date.strftime("%Y%m%d"),
                    end_time=previous_date.strftime("%Y%m%d"),
                    count=-1,
                ).get(qmt_code)
                if history is not None and not history.empty:
                    value = float(
                        pd.to_numeric(history["lastSettlementPrice"], errors="coerce")
                        .dropna()
                        .iloc[-1]
                    )
            if not np.isfinite(value) or value <= 0:
                raise KeyError(f"QMT 未提供 {jq_code}（{qmt_code}）的上一交易日结算价")
            result[jq_code] = value
        return result

    def previous_trading_date(self, current: dt.date) -> dt.date:
        """通过 QMT 交易日历返回上一交易日。"""
        dates = self.xtdata.get_trading_dates(
            "SH",
            start_time=(current - dt.timedelta(days=30)).strftime("%Y%m%d"),
            end_time=current.strftime("%Y%m%d"),
            count=-1,
        )
        parsed = sorted(
            {
                pd.to_datetime(value, unit="ms").date()
                for value in dates or []
                if pd.to_datetime(value, unit="ms").date() < current
            }
        )
        return parsed[-1] if parsed else current - dt.timedelta(days=1)

    def instrument_info(self, code: str) -> SimpleNamespace:
        """返回 QMT 证券基础信息。"""
        detail = self._details_for(jq_to_qmt(code))
        try:
            start = pd.to_datetime(str(detail.get("OpenDate")), format="%Y%m%d").date()
        except (TypeError, ValueError):
            start = INSTRUMENT_START_SENTINEL
        try:
            raw_end = str(detail.get("ExpireDate") or "")
            end = (
                INSTRUMENT_END_SENTINEL
                if raw_end.startswith("9999")
                else pd.to_datetime(raw_end, format="%Y%m%d").date()
            )
        except (TypeError, ValueError):
            end = INSTRUMENT_END_SENTINEL
        return SimpleNamespace(start_date=start, end_date=end)
