"""基于快照行情估计订单流的净速率与分桶稳定性。

L1（三秒快照）只能看到队列的净变化，看不到逐笔的挂单与撤单，因此本模块
估计的是：

- 成交速率（手/秒）：累计成交量的增量。
- 买一/卖一净流入（手/秒）：盘口挂量的净变化。
- 换手速率（手/秒）：挂量绝对变化，衡量盘口的活跃程度。
- 队列周转时间（秒）：平均挂量 /（成交速率 + 换手速率）。

真正的限价到达率 λ 与撤单率 θ 需要逐笔委托数据才能分离，这里不做假设。
"""

from __future__ import annotations

import csv
import datetime as dt
import math
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

MAX_GAP_SECONDS = 5.0


@dataclass(frozen=True)
class Tick:
    """快照中与队列估算相关的字段。"""

    stamp: float
    last: float
    bid: float
    bid_volume: float
    ask: float
    ask_volume: float
    volume: float


@dataclass(frozen=True)
class BucketFlow:
    """一个时间桶内的净流量统计，单位均为手。"""

    start: dt.time
    seconds: float
    trades: float
    bid_net: float
    ask_net: float
    bid_turnover: float
    ask_turnover: float
    bid_queue: float
    ask_queue: float
    intervals: int
    active_bins: int

    @property
    def trade_rate(self) -> float:
        """成交速率，手/秒。"""
        return self.trades / self.seconds if self.seconds > 0 else 0.0

    @property
    def bid_net_rate(self) -> float:
        """买一挂量的净流入速率，手/秒。"""
        return self.bid_net / self.seconds if self.seconds > 0 else 0.0

    @property
    def ask_net_rate(self) -> float:
        """卖一挂量的净流入速率，手/秒。"""
        return self.ask_net / self.seconds if self.seconds > 0 else 0.0

    @property
    def bid_turnover_rate(self) -> float:
        """买一挂量的换手速率，手/秒。"""
        return self.bid_turnover / self.seconds if self.seconds > 0 else 0.0

    @property
    def turnover_seconds(self) -> float:
        """按成交加换手估算的队列消化时间，秒。"""
        rate = self.trade_rate + self.bid_turnover_rate
        return self.bid_queue / rate if rate > 0 else math.inf


def read_ticks(path: Path) -> list[Tick]:
    """读取回放 CSV，只保留双边有效且时间递增的行情。"""
    ticks: list[Tick] = []
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            try:
                bid = float(row["b1p"])
                ask = float(row["a1p"])
            except (KeyError, TypeError, ValueError):
                continue
            if not (0 < bid <= ask):
                continue
            ticks.append(
                Tick(
                    stamp=int(row["time"]) / 1000.0,
                    last=float(row.get("last") or 0.0),
                    bid=bid,
                    bid_volume=float(row.get("b1v") or 0.0),
                    ask=ask,
                    ask_volume=float(row.get("a1v") or 0.0),
                    volume=float(row.get("volume") or 0.0),
                )
            )
    ticks.sort(key=lambda item: item.stamp)
    return ticks


def _bucket_time(stamp: float, minutes: int) -> tuple[dt.time, dt.time]:
    moment = dt.datetime.fromtimestamp(stamp)
    start_minute = (moment.minute // minutes) * minutes
    start = moment.replace(minute=start_minute, second=0, microsecond=0)
    return start.time(), (start + dt.timedelta(minutes=minutes)).time()


def estimate_buckets(ticks: Iterable[Tick], minutes: int = 30) -> list[BucketFlow]:
    """按时间桶汇总净流量；间隔超过阈值或时间倒序的样本丢弃。"""
    items = list(ticks)
    frames: dict[dt.time, dict[str, float]] = {}
    previous: Tick | None = None
    for tick in items:
        if previous is not None:
            gap = tick.stamp - previous.stamp
            if 0 < gap <= MAX_GAP_SECONDS:
                start, _ = _bucket_time(tick.stamp, minutes)
                frame = frames.setdefault(
                    start,
                    {
                        "seconds": 0.0,
                        "trades": 0.0,
                        "bid_net": 0.0,
                        "ask_net": 0.0,
                        "bid_turn": 0.0,
                        "ask_turn": 0.0,
                        "bid_q": 0.0,
                        "ask_q": 0.0,
                        "intervals": 0.0,
                        "active": 0.0,
                    },
                )
                traded = max(0.0, tick.volume - previous.volume)
                frame["seconds"] += gap
                frame["trades"] += traded
                frame["bid_net"] += tick.bid_volume - previous.bid_volume
                frame["ask_net"] += tick.ask_volume - previous.ask_volume
                frame["bid_turn"] += abs(tick.bid_volume - previous.bid_volume)
                frame["ask_turn"] += abs(tick.ask_volume - previous.ask_volume)
                frame["bid_q"] += tick.bid_volume
                frame["ask_q"] += tick.ask_volume
                frame["intervals"] += 1
                frame["active"] += 1.0 if traded > 0 else 0.0
        previous = tick

    result: list[BucketFlow] = []
    for start in sorted(frames):
        frame = frames[start]
        count = max(frame["intervals"], 1.0)
        result.append(
            BucketFlow(
                start=start,
                seconds=frame["seconds"],
                trades=frame["trades"],
                bid_net=frame["bid_net"],
                ask_net=frame["ask_net"],
                bid_turnover=frame["bid_turn"],
                ask_turnover=frame["ask_turn"],
                bid_queue=frame["bid_q"] / count,
                ask_queue=frame["ask_q"] / count,
                intervals=int(frame["intervals"]),
                active_bins=int(frame["active"]),
            )
        )
    return result


def homogeneity_test(
    counts: list[int], exposures: list[int] | None = None
) -> tuple[float, int, float]:
    """Przyborowski-Wilenski 的 C 检验：各桶事件率是否一致。

    各桶采样时长不同时必须传 exposures，按暴露量折算期望值，否则短桶会
    被误判成速率异常。

    返回（统计量, 自由度, p 值）；p 小于 0.05 说明速率随时段变化，
    需要分时段建模或缩短估计窗口。
    """
    buckets = len(counts)
    exposure = list(exposures) if exposures else [1] * buckets
    total_count = sum(counts)
    total_exposure = sum(exposure)
    if buckets < 2 or total_count == 0 or total_exposure == 0:
        return 0.0, 0, 1.0
    rate = total_count / total_exposure
    statistic = sum(
        (count - rate * span) ** 2 / (rate * span)
        for count, span in zip(counts, exposure, strict=True)
        if rate * span > 0
    )
    degrees = buckets - 1
    if statistic <= 0:
        return 0.0, degrees, 1.0
    # Wilson-Hilferty 近似，避免引入 scipy。
    ratio = statistic / degrees
    z = ((ratio ** (1.0 / 3.0)) - (1.0 - 2.0 / (9.0 * degrees))) / math.sqrt(
        2.0 / (9.0 * degrees)
    )
    p_value = 0.5 * (1.0 - math.erf(z / math.sqrt(2.0)))
    return statistic, degrees, p_value


def dispersion_index(values: list[float]) -> float:
    """方差与均值之比，1 附近表示接近泊松，明显大于 1 表示过度分散。"""
    if len(values) < 2:
        return float("nan")
    mean = sum(values) / len(values)
    if mean <= 0:
        return float("nan")
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return variance / mean
