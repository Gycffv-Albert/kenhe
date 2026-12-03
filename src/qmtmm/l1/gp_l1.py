"""GP 原型：价差马尔可夫链 + 离散报价动态规划。

相对 AS 只多两个约束：报价只能挂在离散档位、价差本身是随机过程。状态写成
``(q, s)``：q 是库存（手），s 是价差（tick，截断到 ``s_max``）。

值函数方程（每快照离散化，φ 单位 tick）：

    0 = Σ_j ρ_sj·[φ(q,j) − φ(q,s)]
        + λ_b(a_b,s)·[φ(q+1,s) − φ(q,s) + δ_b]
        + λ_a(a_a,s)·[φ(q−1,s) − φ(q,s) + δ_a]
        − γ·g(q)

第一行是价差状态漂移，第二三行是成交带来的价值变化（含收进来的半价差），
最后是持仓成本。动作只有四个：买一/买一 +1 档 × 卖一/卖一 −1 档。

求解用策略迭代：固定策略把方程变成 ``(2Q+1)·S`` 的线性系统，直接解；再用
解出的 φ 对每个状态重选动作，直到策略不再变化。规模在 300 个状态左右，
稠密求解足够快，不需要稀疏矩阵。

最后做两件事：检验价差转移矩阵是不是时不变（分时段卡方），以及把 GP 的
最优动作和 AS 的报价方向对齐——两个模型应该同向，反向说明某处符号错了。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from qmtmm.l1.data import DayBook
from qmtmm.l1.fill_prob import FillModel

# 价差状态上限：ETF 1..2 就够，转债 1..8
DEFAULT_S_MAX = 8


@dataclass
class GPModel:
    """价差转移矩阵与时不变检验。

    Attributes:
        transition: ``(S, S)`` 转移概率，行和为 1。
        stationary: 平稳分布。
        s_max: 价差状态上限。
        counts: 原始计数矩阵。
        homogeneity_p: 分时段同质性检验的 p 值，小于 0.05 说明矩阵时变。
        segments: 分时段计数的形状 ``(segments, S, S)``。
    """

    transition: np.ndarray
    stationary: np.ndarray
    s_max: int
    counts: np.ndarray
    homogeneity_p: float
    segments: np.ndarray = field(repr=False)


@dataclass
class GPResult:
    """值函数与最优策略。

    Attributes:
        value: ``(2Q+1, S)`` 价值函数，单位 tick。
        bid_level: ``(2Q+1, S)`` 买侧档位，1=改进一档，0=买一，-1=退一档。
        ask_level: ``(2Q+1, S)`` 卖侧档位，1=改进一档，0=卖一，-1=退一档。
        q_max: 库存网格上限（手）。
        iterations: 策略迭代轮数。
        monotone_bid: 买侧“库存越大越不激进”的状态占比。
        monotone_ask: 卖侧“库存越大越激进”的状态占比。
    """

    value: np.ndarray
    bid_level: np.ndarray
    ask_level: np.ndarray
    q_max: int
    iterations: int
    monotone_bid: float
    monotone_ask: float


def _spread_series(book: DayBook, s_max: int) -> np.ndarray:
    """价差序列，截断到 ``1..s_max``。"""
    return np.clip(book.spread_ticks.astype(int), 1, s_max)


def fit_transition(
    books: list[DayBook], s_max: int = DEFAULT_S_MAX, segments: int = 4
) -> GPModel:
    """用计数法估计价差转移矩阵，并做分时段同质性检验。

    Args:
        books: 交易日列表。
        s_max: 价差状态上限。
        segments: 每个交易日切成的时段数。

    Returns:
        估计好的 ``GPModel``。
    """
    counts = np.zeros((s_max, s_max))
    segment_counts = np.zeros((segments, s_max, s_max))
    for book in books:
        spread = _spread_series(book, s_max)
        if len(spread) < 3:
            continue
        current = spread[:-1] - 1
        nxt = spread[1:] - 1
        np.add.at(counts, (current, nxt), 1.0)
        # 按时段切分：开盘 / 上午后段 / 午后 / 尾盘
        edges = np.linspace(0, len(current), segments + 1).astype(int)
        for index in range(segments):
            sl = slice(edges[index], edges[index + 1])
            np.add.at(segment_counts[index], (current[sl], nxt[sl]), 1.0)

    smoothed = counts + 1.0  # Laplace 平滑，防止某行全零
    transition = smoothed / smoothed.sum(axis=1, keepdims=True)

    # 平稳分布：解 π = πP，用幂迭代
    stationary = np.full(s_max, 1.0 / s_max)
    for _ in range(500):
        updated = stationary @ transition
        if np.max(np.abs(updated - stationary)) < 1e-12:
            stationary = updated
            break
        stationary = updated

    return GPModel(
        transition=transition,
        stationary=stationary,
        s_max=s_max,
        counts=counts,
        homogeneity_p=_homogeneity(segment_counts),
        segments=segment_counts,
    )


def _homogeneity(segments: np.ndarray) -> float:
    """分时段转移矩阵的卡方同质性检验，返回 p 值。

    统计量 ``Σ (O−E)²/E``，自由度 ``(segments−1)·S·(S−1)``，p 值用
    Wilson-Hilferty 正态近似，避免引入 scipy。
    """
    row_totals = segments.sum(axis=2)          # (segments, S)
    total = segments.sum(axis=0)               # (S, S)
    total_row = np.maximum(total.sum(axis=1, keepdims=True), 1e-9)
    statistic = 0.0
    for part, row_total in zip(segments, row_totals, strict=True):
        expected = row_total[:, None] * total / total_row
        mask = expected > 0
        statistic += float(np.sum((part[mask] - expected[mask]) ** 2 / expected[mask]))
    degrees = (segments.shape[0] - 1) * segments.shape[1] * (segments.shape[2] - 1)
    if degrees <= 0 or statistic <= 0:
        return 1.0
    ratio = statistic / degrees
    z = ((ratio ** (1.0 / 3.0)) - (1.0 - 2.0 / (9.0 * degrees))) / math.sqrt(
        2.0 / (9.0 * degrees)
    )
    return float(0.5 * (1.0 - math.erf(z / math.sqrt(2.0))))


def _action_deltas(spread: int, bid_level: int, ask_level: int) -> tuple[float, float]:
    """动作对应的买/卖半价差（tick）。

    档位 1 = 改进一档（离中间价更近），0 = 买一/卖一，-1 = 退一档。
    买一半价差是 ``spread/2``，改进减 1、退一档加 1，下限 0.5 tick。
    """
    half = max(spread / 2.0, 0.5)
    delta_bid = max(0.5, half - bid_level)
    delta_ask = max(0.5, half - ask_level)
    return delta_bid, delta_ask


def solve_gp(
    model: GPModel,
    fill_model: FillModel,
    q_max: int = 20,
    penalty_ticks: float = 4.0,
    discount: float = 0.999,
    max_iterations: int = 40,
) -> GPResult:
    """策略迭代求解 GP 值函数与最优报价动作。

    离散 Bellman（每快照一步，β 为折扣因子）：

        V(q,s) = β·Σ_j P_sj·[ (1−λ_b−λ_a)·V(q,j)
                              + λ_b·(δ_b + V(q+1,j))
                              + λ_a·(δ_a + V(q−1,j)) ] − γ·q²

    Args:
        model: 价差转移模型。
        fill_model: 成交概率模型，提供 λ(δ)。
        q_max: 库存网格上限（手），状态数 ``2*q_max+1``。
        penalty_ticks: 库存顶到 ``q_max`` 时的二次惩罚（tick），用于标定 γ。
        discount: 每快照折扣因子，0.999 约等于 50 分钟的有效视野。
        max_iterations: 策略迭代上限。

    Returns:
        ``GPResult``。
    """
    s_max = model.s_max
    n_q = 2 * q_max + 1
    n_state = n_q * s_max
    # 惩罚按"有效视野内的总成本"标定：每步成本 × 1/(1−β) ≈ penalty_ticks，
    # 否则 1/(1−β)=1000 的放大倍数会让任何小惩罚都压死价差收入。
    gamma = penalty_ticks * (1.0 - discount) / max(q_max * q_max, 1)
    penalty = gamma * (np.arange(-q_max, q_max + 1) ** 2)
    boundary_value = -10.0 * penalty_ticks

    bid_level = np.zeros((n_q, s_max), dtype=int)
    ask_level = np.zeros((n_q, s_max), dtype=int)
    levels = (1, 0, -1)
    spreads = np.arange(1, s_max + 1, dtype=float)

    def intensities(bid_action: np.ndarray, ask_action: np.ndarray):
        """按当前策略算每个状态的成交强度与半价差。"""
        lam_b = np.zeros((n_q, s_max))
        lam_a = np.zeros((n_q, s_max))
        delta_b = np.zeros((n_q, s_max))
        delta_a = np.zeros((n_q, s_max))
        for q_index in range(n_q):
            for s_index, spread in enumerate(spreads):
                db, da = _action_deltas(
                    int(spread),
                    int(bid_action[q_index, s_index]),
                    int(ask_action[q_index, s_index]),
                )
                lam_b[q_index, s_index] = fill_model.intensity(db, spread)
                lam_a[q_index, s_index] = fill_model.intensity(da, spread)
                delta_b[q_index, s_index] = db
                delta_a[q_index, s_index] = da
        return lam_b, lam_a, delta_b, delta_a

    value = np.zeros((n_q, s_max))
    iterations = 0
    while iterations < max_iterations:
        iterations += 1
        lam_b, lam_a, delta_b, delta_a = intensities(bid_level, ask_level)
        matrix = np.zeros((n_state, n_state))
        rhs = np.zeros(n_state)
        for q_index in range(n_q):
            for s_index in range(s_max):
                row = q_index * s_max + s_index
                lb = lam_b[q_index, s_index]
                la = lam_a[q_index, s_index]
                if q_index in (0, n_q - 1):
                    matrix[row, row] = 1.0
                    rhs[row] = boundary_value
                    continue
                for j in range(s_max):
                    p = model.transition[s_index, j]
                    matrix[row, q_index * s_max + j] += (
                        (1.0 if j == s_index else 0.0) - discount * p * (1.0 - lb - la)
                    )
                    matrix[row, (q_index + 1) * s_max + j] -= discount * p * lb
                    matrix[row, (q_index - 1) * s_max + j] -= discount * p * la
                rhs[row] = discount * (lb * delta_b[q_index, s_index] + la * delta_a[q_index, s_index]) - penalty[q_index]
        new_value = np.linalg.solve(matrix, rhs).reshape(n_q, s_max)

        changed = 0
        for q_index in range(1, n_q - 1):
            for s_index, spread in enumerate(spreads):
                current = new_value[q_index, s_index]
                best_score = -math.inf
                best_action = (0, 0)
                for level_b in levels:
                    db, _ = _action_deltas(int(spread), level_b, 0)
                    lb = fill_model.intensity(db, spread)
                    for level_a in levels:
                        _, da = _action_deltas(int(spread), 0, level_a)
                        la = fill_model.intensity(da, spread)
                        score = 0.0
                        for j in range(s_max):
                            p = model.transition[s_index, j]
                            score += p * (
                                (1.0 - lb - la) * new_value[q_index, j]
                                + lb * (db + new_value[q_index + 1, j])
                                + la * (da + new_value[q_index - 1, j])
                            )
                        score = discount * score - penalty[q_index]
                        if score > best_score:
                            best_score = score
                            best_action = (level_b, level_a)
                _ = current
                if bid_level[q_index, s_index] != best_action[0]:
                    changed += 1
                    bid_level[q_index, s_index] = best_action[0]
                if ask_level[q_index, s_index] != best_action[1]:
                    changed += 1
                    ask_level[q_index, s_index] = best_action[1]
        value = new_value
        if changed == 0:
            break

    bid_aggressive = bid_level.mean(axis=1)
    ask_aggressive = ask_level.mean(axis=1)
    half = n_q // 2
    monotone_bid = (
        float(np.mean(np.diff(bid_aggressive[half:]) <= 0)) if half < n_q - 1 else 1.0
    )
    monotone_ask = (
        float(np.mean(np.diff(ask_aggressive[: half + 1]) >= 0)) if half > 0 else 1.0
    )

    return GPResult(
        value=value,
        bid_level=bid_level,
        ask_level=ask_level,
        q_max=q_max,
        iterations=iterations,
        monotone_bid=monotone_bid,
        monotone_ask=monotone_ask,
    )


def cross_check(result: GPResult, spread: int = 1) -> dict[str, float]:
    """把 GP 的最优动作翻译成“库存偏移方向”，和 AS 的符号对齐。

    AS 说：库存为正时保留价下移，买单退、卖单进。GP 应该给出同样的方向，
    即 q 越大，买单上浮（改进价）的比例越低、卖单上浮的比例越高。

    Args:
        result: GP 解。
        spread: 取哪个价差状态做比较。

    Returns:
        ``bid_slope`` / ``ask_slope``：库存从 ``-q_max`` 到 ``+q_max`` 时，
        上浮比例的线性斜率；``consistent`` 为两者方向是否符合 AS 的预期。
    """
    index = min(max(spread - 1, 0), result.bid_level.shape[1] - 1)
    q = np.arange(-result.q_max, result.q_max + 1)
    bid = result.bid_level[:, index].astype(float)
    ask = result.ask_level[:, index].astype(float)
    variation = float(np.mean((bid != 0) | (ask != 0)))
    bid_slope = float(np.polyfit(q, bid, 1)[0]) if len(q) > 1 else 0.0
    ask_slope = float(np.polyfit(q, ask, 1)[0]) if len(q) > 1 else 0.0
    if variation <= 0:
        consistent = -1.0  # 动作没有分化，无法校验
    else:
        consistent = 1.0 if (bid_slope <= 0 and ask_slope >= 0) else 0.0
    return {
        "bid_slope": bid_slope,
        "ask_slope": ask_slope,
        "variation": variation,
        "consistent": consistent,
    }


def summarize(model: GPModel, result: GPResult) -> dict[str, object]:
    """汇总成可打印/落盘的字典。"""
    return {
        "s_max": model.s_max,
        "homogeneity_p": model.homogeneity_p,
        "stationary": model.stationary.tolist(),
        "iterations": result.iterations,
        "monotone_bid": result.monotone_bid,
        "monotone_ask": result.monotone_ask,
        "bid_level": result.bid_level.astype(int).tolist(),
        "ask_level": result.ask_level.astype(int).tolist(),
        "cross_check": cross_check(result),
    }
