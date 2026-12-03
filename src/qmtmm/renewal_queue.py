"""用经验分布替代泊松假设的续期过程模型。

三步：
1. F_Δ：同价位每次消耗的幅度分布（手）。
2. A：两次消耗之间的间隔分布（秒）。
3. S_move：中间价保持不变的经验生存函数。

消耗 N 手需要 k = ceil(N / E[Δ]) 次事件，时间 T = A 的 k 重卷积；
先成交概率就是 ∫ f_T(t)·S_move(t) dt，全程非参数，不做指数假设。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

GRID_SECONDS = 1.0
MAX_HORIZON = 1800.0


@dataclass
class RenewalModel:
    """消耗幅度、间隔与价格生存函数。"""

    drop_sizes: np.ndarray
    gap_grid: np.ndarray
    move_survival: np.ndarray

    @property
    def mean_drop(self) -> float:
        """平均消耗幅度（手）。"""
        return float(self.drop_sizes.mean()) if len(self.drop_sizes) else 0.0

    def gap_pmf(self) -> np.ndarray:
        """间隔分布的离散概率密度（按 1 秒栅格）。"""
        total = self.gap_grid.sum()
        return self.gap_grid / total if total > 0 else self.gap_grid

    def survival_at(self, seconds: np.ndarray) -> np.ndarray:
        """在给定秒数上取价格生存函数，超出范围按最后值。"""
        index = np.clip((seconds / GRID_SECONDS).astype(int), 0, len(self.move_survival) - 1)
        return self.move_survival[index]

    def p_fill(self, lots: float, max_events: int = 400) -> float:
        """消耗 lots 手之前价格不变的概率。"""
        if lots <= 0:
            return 1.0
        mean_drop = self.mean_drop
        if mean_drop <= 0:
            return 0.0
        events = int(min(max_events, max(1, np.ceil(lots / mean_drop))))
        pmf = self.gap_pmf()
        length = int(MAX_HORIZON / GRID_SECONDS) + 1
        density = np.zeros(length)
        density[0] = 1.0
        spectrum = np.fft.rfft(pmf, length)
        density = np.fft.irfft(spectrum**events, length)
        density = np.clip(density, 0.0, None)
        total = density.sum()
        if total <= 0:
            return 0.0
        density /= total
        times = np.arange(length) * GRID_SECONDS
        return float(np.sum(density * self.survival_at(times)))


def estimate(
    drops: np.ndarray,
    gap_seconds: np.ndarray,
    move_intervals: np.ndarray,
) -> RenewalModel:
    """用样本估计三个分布。

    Args:
        drops: 同价位每次消耗的幅度（手）。
        gap_seconds: 相邻两次消耗的间隔（秒），只取有消耗的区间。
        move_intervals: 从每个快照到下一次中间价变动的秒数（右删失按窗末截断）。

    Returns:
        估计好的续期模型。
    """
    length = int(MAX_HORIZON / GRID_SECONDS) + 1
    gap_grid = np.zeros(length)
    for value in gap_seconds:
        index = min(int(value / GRID_SECONDS), length - 1)
        gap_grid[index] += 1.0
    if gap_grid.sum() == 0:
        gap_grid[1] = 1.0

    survival = np.ones(length)
    if len(move_intervals):
        counts = np.zeros(length)
        for value in move_intervals:
            index = min(int(value / GRID_SECONDS), length - 1)
            counts[index] += 1.0
        total = counts.sum()
        if total > 0:
            hazard = counts / total
            survival = 1.0 - np.cumsum(hazard)
            survival = np.clip(survival, 0.0, 1.0)
    return RenewalModel(drop_sizes=drops, gap_grid=gap_grid, move_survival=survival)


def extract(path, order_lots: float = 1.0, max_wait: float = 1800.0):
    """从单日快照提取消耗幅度、消耗间隔与价格等待时间。"""
    from pathlib import Path

    from qmtmm.empirical_queue import read_series

    data = read_series(Path(path))
    prices = data["b1p"]
    sizes = data["b1v"]
    mid = (data["b1p"] + data["a1p"]) / 2.0
    stamps = data["time"]

    same = prices[1:] == prices[:-1]
    drops = np.where(same, np.maximum(0.0, sizes[:-1] - sizes[1:]), 0.0)
    gaps = np.diff(stamps)
    mask = (drops > 0) & (gaps > 0) & (gaps < 60.0)

    change_at = np.flatnonzero(np.concatenate([[False], mid[1:] != mid[:-1]]))
    move_index = np.searchsorted(change_at, np.arange(len(prices)), side="right")
    waits = np.where(
        move_index < len(change_at),
        stamps[np.minimum(change_at[np.minimum(move_index, len(change_at) - 1)], len(stamps) - 1)] - stamps,
        np.inf,
    )
    waits = np.minimum(waits, max_wait)
    return drops[mask], gaps[mask], waits[np.isfinite(waits)]
