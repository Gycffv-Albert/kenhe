"""本地回放与 QMT 行情数据源。"""

from __future__ import annotations

import csv
import datetime as dt
import json
import queue
import threading
from collections.abc import Iterable
from pathlib import Path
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


def _number(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _tick_time(frame: pd.DataFrame) -> pd.Series:
    if "dt" in frame:
        parsed = pd.to_datetime(frame["dt"], errors="coerce")
    else:
        parsed = pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns]")
    if parsed.notna().all():
        return parsed
    for column in ("tick_datetime", "received_at", "trade_time"):
        if column in frame:
            values = pd.to_datetime(frame[column], errors="coerce")
            parsed = parsed.fillna(values)
    if "time" in frame:
        raw = pd.to_numeric(frame["time"], errors="coerce")
        values = pd.to_datetime(raw, unit="ms", utc=True, errors="coerce")
        if values.notna().any():
            values = values.dt.tz_convert("Asia/Shanghai").dt.tz_localize(None)
        parsed = parsed.fillna(values)
    return parsed


def _book_column(frame: pd.DataFrame, *names: str) -> pd.Series:
    for name in names:
        if name in frame:
            return frame[name].map(_first)
    return pd.Series(0.0, index=frame.index, dtype=float)


class ReplayFeed:
    """从本地目录加载 QMT 风格 Tick 文件。"""

    def __init__(
        self,
        data_dir: Path,
        *,
        start_date: str | None = None,
        end_date: str | None = None,
        contract_metadata: dict[str, str] | None = None,
        logger: RuntimeLogger | None = None,
        settings: FeedSettings | None = None,
    ):
        """初始化本地回放行情源。

        Args:
            data_dir: Tick 文件目录。
            start_date: 可选起始日期。
            end_date: 可选结束日期。
            contract_metadata: 合约代码映射。
            logger: 共享日志记录器。
            settings: 行情读取配置。
        """
        self.settings = settings or FeedSettings()
        self.data_dir = Path(data_dir)
        self.start_date = _compact_date(start_date) if start_date else None
        self.end_date = _compact_date(end_date) if end_date else None
        self.contract_metadata = {
            str(key).strip().upper(): str(value).strip().upper()
            for key, value in (contract_metadata or {}).items()
        }
        self.logger = logger or RuntimeLogger()
        self.latest: dict[str, TickSnapshot] = {}
        self._subscribed: set[str] = set()
        self._settlements: dict[str, list[tuple[pd.Timestamp, float]]] = {}
        self._events = self._load_events()

    def _load_events(self) -> list[TickSnapshot]:
        if not self.data_dir.exists():
            raise FileNotFoundError(f"行情目录不存在：{self.data_dir}")
        paths = sorted(
            path
            for path in self.data_dir.iterdir()
            if path.is_file() and path.suffix.lower() in (".parquet", ".csv", ".jsonl")
        )
        if not paths:
            raise FileNotFoundError(
                f"目录中没有 .parquet/.csv/.jsonl Tick 文件：{self.data_dir}"
            )
        events: list[TickSnapshot] = []
        loaded_files = 0
        for path in paths:
            try:
                loaded = self._load_file(path)
            except Exception as exc:
                self.logger.warn("跳过 Tick 文件 %s：%s", path, exc)
                continue
            if loaded:
                loaded_files += 1
                self.logger.info(
                    "REPLAY_FILE_LOADED 读取回放文件 file=%s ticks=%d code=%s",
                    path.name,
                    len(loaded),
                    loaded[0].code,
                )
                events.extend(loaded)
        self.logger.info(
            "REPLAY_DATA_LOADED 回放数据加载完成 dir=%s files=%d/%d ticks=%d",
            self.data_dir,
            loaded_files,
            len(paths),
            len(events),
        )
        events.sort(key=lambda tick: (tick.dt, tick.code))
        day_filtered = []
        for tick in events:
            day = tick.dt.strftime("%Y%m%d")
            if self.start_date and day < self.start_date:
                continue
            if self.end_date and day > self.end_date:
                continue
            day_filtered.append(tick)
        if not day_filtered:
            raise ValueError("Tick 文件在指定日期范围内没有数据")
        self.logger.info(
            "REPLAY_DATE_FILTER 回放区间过滤 start=%s end=%s ticks=%d days=%d "
            "first=%s last=%s",
            self.start_date or "-",
            self.end_date or "-",
            len(day_filtered),
            len({tick.dt.date() for tick in day_filtered}),
            day_filtered[0].dt,
            day_filtered[-1].dt,
        )
        return day_filtered

    def _load_file(self, path: Path) -> list[TickSnapshot]:
        stem_component = path.stem.split(".")[0].upper()
        if stem_component.isdigit():
            if stem_component not in self.settings.replay_symbols:
                self.logger.info(
                    "REPLAY_SKIP_FILE 跳过回放文件 file=%s reason=标的未订阅",
                    path.name,
                )
                return []
        elif stem_component[:2] not in self.settings.replay_products:
            self.logger.info(
                "REPLAY_SKIP_FILE 跳过回放文件 file=%s reason=非目标品种",
                path.name,
            )
            return []
        if path.suffix.lower() == ".parquet":
            frame = pd.read_parquet(path)
        elif path.suffix.lower() == ".csv":
            frame = pd.read_csv(path)
        else:
            rows = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8-sig").splitlines()
                if line.strip()
            ]
            frame = pd.DataFrame(rows)
        if frame.empty:
            self.logger.info(
                "REPLAY_SKIP_FILE 跳过回放文件 file=%s reason=文件为空",
                path.name,
            )
            return []
        frame = frame.copy()
        if "code" in frame and frame["code"].notna().any():
            raw_code = str(frame["code"].dropna().iloc[0])
        elif "security" in frame and frame["security"].notna().any():
            raw_code = str(frame["security"].dropna().iloc[0])
        else:
            raw_code = path.name
            for suffix in (".parquet", ".csv", ".jsonl"):
                if raw_code.lower().endswith(suffix):
                    raw_code = raw_code[: -len(suffix)]
                    break
        raw_component = raw_code.split(".")[0].upper()
        code = self.contract_metadata.get(
            raw_component,
            qmt_to_jq(raw_code),
        )
        frame["_dt"] = _tick_time(frame)
        frame["_last"] = _book_column(
            frame, "last_price", "lastPrice", "current", "price"
        )
        frame["_bid"] = _book_column(
            frame,
            "bid1_price",
            "bid1",
            "bidPrice",
        )
        frame["_ask"] = _book_column(
            frame,
            "ask1_price",
            "ask1",
            "askPrice",
        )
        frame["_bid_volume"] = _book_column(
            frame,
            "bid1_volume",
            "bid1_v",
            "bidVol",
        )
        frame["_ask_volume"] = _book_column(
            frame,
            "ask1_volume",
            "ask1_v",
            "askVol",
        )
        frame["_volume"] = _book_column(frame, "volume", "tickvol", "pvolume")
        # 仅接受显式 pvolume 列（按份的累计量）。缺失时保持 0，
        # 由 PaperBroker 用 source_volume(手) × etf_lot 做正确换算；
        # 若回退到 volume 列，会把“手”直接当“份”差分，撮合容量缩小 100 倍。
        frame["_pvolume"] = _book_column(frame, "pvolume")
        frame["_settlement"] = _book_column(
            frame, "lastSettlementPrice", "last_settlement"
        )
        frame = frame.dropna(subset=["_dt"]).copy()
        frame = frame.drop_duplicates(["_dt"], keep="last")
        result: list[TickSnapshot] = []
        columns = [
            "_dt",
            "_last",
            "_bid",
            "_ask",
            "_bid_volume",
            "_ask_volume",
            "_volume",
            "_pvolume",
            "_settlement",
        ]
        for values in frame[columns].itertuples(index=False, name=None):
            (
                raw_dt,
                raw_last,
                raw_bid,
                raw_ask,
                raw_bid_volume,
                raw_ask_volume,
                raw_volume,
                raw_pvolume,
                raw_settlement,
            ) = values
            last = float(raw_last)
            bid = float(raw_bid)
            ask = float(raw_ask)
            if not np.isfinite(bid) or bid < 0 or not np.isfinite(ask) or ask < 0:
                continue
            # 双边有效直接接受；单边盘口（涨跌停）保留、缺失边记 0；
            # 双边皆空的 Tick 在回放中无停牌标记可依赖，直接丢弃。
            if bid > 0 and ask > 0 and ask < bid:
                continue
            if bid <= 0 and ask <= 0:
                continue
            if not np.isfinite(last) or last <= 0:
                last = (bid + ask) / 2.0 if bid > 0 and ask > 0 else max(bid, ask)
            if not np.isfinite(last) or last <= 0:
                continue
            tick_dt = pd.Timestamp(raw_dt)
            result.append(
                TickSnapshot(
                    code=code,
                    dt=tick_dt,
                    current=last,
                    b1_p=bid,
                    a1_p=ask,
                    b1_v=max(0.0, float(raw_bid_volume)),
                    a1_v=max(0.0, float(raw_ask_volume)),
                    high_limit=max(last * self.settings.limit_up_multiplier, ask),
                    low_limit=min(last * self.settings.limit_down_multiplier, bid),
                    paused=False,
                    source_volume=max(0.0, float(raw_volume)),
                    source_pvolume=max(0.0, float(raw_pvolume)),
                )
            )
            settlement = float(raw_settlement)
            if np.isfinite(settlement) and settlement > 0:
                self._settlements.setdefault(code, []).append(
                    (tick_dt.normalize(), settlement)
                )
        return result

    def subscribe(self, codes: Iterable[str]) -> None:
        """订阅指定证券代码。

        Args:
            codes: 证券代码集合。
        """
        self._subscribed.update(str(code) for code in codes)

    def unsubscribe(self, codes: Iterable[str]) -> None:
        """取消订阅指定证券代码。

        Args:
            codes: 证券代码集合。
        """
        for code in codes:
            self._subscribed.discard(str(code))

    def close(self) -> None:
        """关闭回放行情源；本地回放无需释放额外资源。"""
        return

    def events(self) -> Iterable[TickSnapshot]:
        """逐个返回符合条件的 Tick 事件。"""
        emitted = 0
        self.logger.info(
            "REPLAY_EVENTS_START 回放开始 subscriptions=%s total=%d",
            sorted(self._subscribed) or "-",
            len(self._events),
        )
        for tick in self._events:
            if self._subscribed and tick.code not in self._subscribed:
                continue
            self.remember(tick)
            emitted += 1
            yield tick
        self.logger.info("REPLAY_EVENTS_DONE 回放结束 ticks=%d", emitted)

    def remember(self, tick: TickSnapshot) -> None:
        """缓存最新 Tick 快照。

        Args:
            tick: 最新 Tick。
        """
        self.latest[tick.code] = tick

    def poll(self, timeout: float = 0.0) -> TickSnapshot | None:
        """轮询实时行情；本地回放不提供增量事件。"""
        return None

    def settlement(self, codes: list[str], previous_date: dt.date) -> dict[str, float]:
        """读取指定交易日的期货结算价。

        Args:
            codes: 证券代码列表。
            previous_date: 上一交易日。

        Returns:
            证券代码与结算价的映射。

        Raises:
            KeyError: 找不到对应结算价时抛出。
        """
        target = pd.Timestamp(previous_date).normalize()
        result: dict[str, float] = {}
        for code in codes:
            values = self._settlements.get(code, [])
            matches = [value for day, value in values if day == target]
            if not matches:
                # 下一交易时段开始前观测到的 QMT lastSettlementPrice 通常仍是
                # 上一交易日结算价。这里仅允许使用首个后续数据日的盘前值，
                # 不继续向后搜索替代值。
                future_days = sorted(
                    {
                        tick.dt.normalize()
                        for tick in self._events
                        if tick.code == code and tick.dt.normalize() > target
                    }
                )
                if future_days:
                    candidate = future_days[0]
                    first_tick_at = min(
                        tick.dt
                        for tick in self._events
                        if tick.code == code and tick.dt.normalize() == candidate
                    )
                    if first_tick_at.time() <= self.settings.settlement_preopen_cutoff:
                        matches = [value for day, value in values if day == candidate]
            if not matches:
                raise KeyError(f"缺少 {code} 在 {target.date()} 的结算价")
            result[code] = float(matches[0])
        return result

    def previous_trading_date(self, current: dt.date) -> dt.date:
        """返回给定日期之前最近的数据日期。"""
        days = sorted(
            {tick.dt.date() for tick in self._events if tick.dt.date() < current}
        )
        if not days:
            return current - dt.timedelta(days=1)
        return days[-1]

    def instrument_info(self, code: str) -> SimpleNamespace:
        """返回回放数据使用的证券基础信息。"""
        return SimpleNamespace(
            start_date=dt.date(2020, 1, 1),
            end_date=dt.date(2030, 12, 31),
        )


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

    def events(self) -> Iterable[TickSnapshot]:
        """实时行情不提供有限事件序列。

        Raises:
            NotImplementedError: 实盘行情只能通过 :meth:`poll` 增量读取时抛出。
        """
        raise NotImplementedError("实时行情请使用 poll 读取增量 Tick")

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


def _compact_date(value: str | dt.date | pd.Timestamp) -> str:
    if isinstance(value, str):
        cleaned = value.replace("-", "").strip()
        if len(cleaned) != 8 or not cleaned.isdigit():
            raise ValueError(f"日期格式无效：{value}")
        return cleaned
    return pd.Timestamp(value).strftime("%Y%m%d")


def load_contract_metadata(path: Path) -> dict[str, str]:
    """读取成分合约与证券代码映射。

    Args:
        path: 合约元数据 CSV 路径。

    Returns:
        成分代码与证券代码的标准化映射。
    """
    path = Path(path)
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return {
            str(row.get("component_code", "")).strip().upper(): str(
                row.get("security_code", "")
            )
            .strip()
            .upper()
            for row in reader
            if row.get("component_code") and row.get("security_code")
        }
