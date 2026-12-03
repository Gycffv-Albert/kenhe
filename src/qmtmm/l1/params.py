"""从公开行情标定两个"拍出来"的参数：插队系数 α 与趋势项 β。

**α** 来自队列消耗分解：取价格离开某一档之前的区间，统计真正在这一档成交
的量占该档起始挂量的比例——这是"要打穿这一档，可见挂量里有多少必须靠成交
消化"，其余在等待期间被撤掉。这个比例就是 ρ = Q/(Q+αV) 里的 α。

**β** 是回归系数：未来 h 期中间价变动（tick）对当前 5 期动量（tick）的斜率。
按日回归再取均值，避免单边行情主导；h 取真实持仓尺度。

两者的可信度不同：β 的抽样误差小、可重复；α 受"挂量补单"和 3 秒快照的
影响，只能给出区间（实测 0.7~0.8），不要当成精确值。
"""

from __future__ import annotations

import numpy as np

from qmtmm.l1.data import DayBook
from qmtmm.l1.signals import signed_volume


def queue_alpha(
    books: list[DayBook], horizon: int = 20, stride: int = 3
) -> dict[str, float]:
    """用队列消耗分解估计插队系数。

    Args:
        books: 交易日列表。
        horizon: 从当前快照往前看多少个快照（价格离开这一档的窗口）。
        stride: 抽样步长，3 表示每 3 个快照取一个样本。

    Returns:
        ``alpha``、``episodes``、``clipped``（比例被截到 1 的占比）以及
        ``alpha_bid`` / ``alpha_ask`` 分侧估计。
    """
    per_side: dict[str, list[tuple[float, float]]] = {"bid": [], "ask": []}
    for book in books:
        buy, sell = signed_volume(book)
        for side in ("bid", "ask"):
            price = book.bid if side == "bid" else book.ask
            volume = book.bid_vol if side == "bid" else book.ask_vol
            flow = sell if side == "bid" else buy
            for start in range(0, book.n - 1, stride):
                level = float(price[start])
                size = float(volume[start])
                if level <= 0 or size <= 0:
                    continue
                end = min(book.n - 1, start + horizon)
                window = price[start + 1 : end + 1]
                if side == "bid":
                    left = np.flatnonzero(window < level - 1e-12)
                else:
                    left = np.flatnonzero(window > level + 1e-12)
                if len(left) == 0:
                    continue
                stop = start + 1 + int(left[0])
                at_price = np.abs(book.last[start + 1 : stop + 1] - level) < 1e-12
                traded = float(np.sum(flow[start + 1 : stop + 1][at_price]))
                if traded <= 0:
                    continue
                per_side[side].append((min(traded / size, 1.0), size))

    def _agg(pairs: list[tuple[float, float]]) -> tuple[float, float, int]:
        if not pairs:
            return float("nan"), float("nan"), 0
        ratios = np.array([p[0] for p in pairs])
        weights = np.array([p[1] for p in pairs])
        alpha = float(np.sum(ratios * weights) / np.sum(weights))
        clipped = float(np.mean(ratios >= 0.999))
        return alpha, clipped, len(pairs)

    bid_alpha, bid_clip, bid_n = _agg(per_side["bid"])
    ask_alpha, ask_clip, ask_n = _agg(per_side["ask"])
    merged = per_side["bid"] + per_side["ask"]
    alpha, clipped, episodes = _agg(merged)
    return {
        "alpha": alpha,
        "alpha_bid": bid_alpha,
        "alpha_ask": ask_alpha,
        "episodes": float(episodes),
        "episodes_bid": float(bid_n),
        "episodes_ask": float(ask_n),
        "clipped": clipped,
        "clipped_bid": bid_clip,
        "clipped_ask": ask_clip,
    }


def trend_beta(
    books: list[DayBook], horizons: tuple[int, ...] = (5, 20, 60, 200)
) -> list[dict[str, float]]:
    """按日回归未来中间价变动对当期动量，得到各持有期的 β。

    Args:
        books: 交易日列表。
        horizons: 观察期（快照数）。

    Returns:
        每个持有期一行：``horizon``、``beta``、``se``、``days``、``r2``。
    """
    rows: list[dict[str, float]] = []
    for horizon in horizons:
        slopes: list[float] = []
        r2s: list[float] = []
        for book in books:
            momentum = book.mu_ticks.astype(float)
            size = len(momentum) - horizon
            if size < 100:
                continue
            x = momentum[:size]
            y = (book.mid[horizon:] - book.mid[:size]) / book.tick
            mask = np.abs(x) > 0
            if int(np.count_nonzero(mask)) < 100:
                continue
            x = x[mask]
            y = y[mask]
            variance = float(np.var(x))
            if variance < 1e-12:
                continue
            slope = float(np.cov(x, y, bias=True)[0, 1] / variance)
            residual = y - slope * x
            r2 = 1.0 - float(np.var(residual)) / max(float(np.var(y)), 1e-12)
            slopes.append(slope)
            r2s.append(r2)
        if not slopes:
            continue
        array = np.array(slopes)
        rows.append(
            {
                "horizon": float(horizon),
                "beta": float(array.mean()),
                "se": float(array.std(ddof=1) / np.sqrt(len(array)))
                if len(array) > 1
                else float("nan"),
                "days": float(len(array)),
                "r2": float(np.mean(r2s)),
            }
        )
    return rows


