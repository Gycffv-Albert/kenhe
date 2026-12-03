"""两条纯死亡过程的首达概率。

把买一与卖一的队列消耗看成两个独立的泊松过程：队列每减少一手记一次事件，
速率 ν（手/秒）。清空 k 手所需时间服从 Gamma(k, ν)，于是"哪边先被清空"
就是一个伽马赛跑问题。

对整数队列量用负二项分布的精确尾和（对数空间累加，避免下溢），
队列不是整数时四舍五入到最近的一手。
"""

from __future__ import annotations

import math


def race_probability(
    shape_first: float,
    rate_first: float,
    shape_second: float,
    rate_second: float,
) -> float:
    """第一组先清空的概率。

    Args:
        shape_first: 第一组需要消耗的队列量（手）。
        rate_first: 第一组的消耗速率（手/秒）。
        shape_second: 第二组的队列量（手）。
        rate_second: 第二组的消耗速率（手/秒）。

    Returns:
        第一组先清空的概率；任一速率为 0 时按方向返回 0 或 1。
    """
    if shape_first <= 0:
        return 1.0
    if shape_second <= 0:
        return 0.0
    if rate_first <= 0:
        return 0.0
    if rate_second <= 0:
        return 1.0
    first = max(1, int(round(shape_first)))
    second = max(1, int(round(shape_second)))
    share = rate_first / (rate_first + rate_second)
    return _negative_binomial_tail(first, second, share)


def _negative_binomial_tail(first: int, second: int, share: float) -> float:
    """P(第 first 次成功早于第 second 次失败)，即负二项尾和。

    share 是每次消耗事件属于第一组的概率（按速率配比）。用对数空间累加，
    项数 first + second 最多几千，单次计算在毫秒级。
    """
    log_share = math.log(share)
    log_other = math.log1p(-share)
    log_gamma_first = math.lgamma(first)
    best = -math.inf
    terms: list[float] = []
    for index in range(first, first + second):
        log_term = (
            math.lgamma(index)
            - log_gamma_first
            - math.lgamma(index - first + 1)
            + first * log_share
            + (index - first) * log_other
        )
        terms.append(log_term)
        if log_term > best:
            best = log_term
    if best == -math.inf:
        return 0.0
    total = sum(math.exp(value - best) for value in terms)
    return min(1.0, math.exp(best) * total)
