"""非参数首达模型：用经验频率估计"价格变动前吃掉整条队列"的概率。

不假设泊松，也不假设指数分布。做法是直接在历史上数：

    对每个快照，看未来到下一次中间价变动之前，同价位累计被吃掉多少手。
    吃掉量 ≥ 当前买一挂量 + 我这一单，就算"我先成交"。

按（队列档位 × 近期消耗速率档位）分桶，桶内取经验成功率并做 Beta(1,1) 平滑。
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Sample:
    """一次快照的首达结果。"""

    queue: float
    rate: float
    filled: bool


@dataclass
class EmpiricalFillModel:
    """分桶经验成功率。"""

    queue_edges: tuple[float, ...]
    rate_edges: tuple[float, ...]
    table: dict[tuple[int, int], float]
    prior: float

    def bucket(self, queue: float, rate: float) -> tuple[int, int]:
        """把队列与速率映射到桶编号。"""
        q_index = int(np.searchsorted(self.queue_edges, queue, side="right"))
        r_index = int(np.searchsorted(self.rate_edges, rate, side="right"))
        return q_index, r_index

    def predict(self, queue: float, rate: float) -> float:
        """返回该桶的经验成功率，缺失时退回先验。"""
        return self.table.get(self.bucket(queue, rate), self.prior)


def read_series(path: Path) -> dict[str, np.ndarray]:
    """读取回放 CSV 的盘口与成交量列。"""
    with path.open(encoding="utf-8", newline="") as handle:
        rows = [
            row
            for row in csv.DictReader(handle)
            if float(row["b1p"] or 0) > 0 and float(row["a1p"] or 0) > 0
        ]
    data = {
        "time": np.array([int(row["time"]) / 1000.0 for row in rows]),
        "b1p": np.array([float(row["b1p"]) for row in rows]),
        "b1v": np.array([float(row["b1v"]) for row in rows]),
        "a1p": np.array([float(row["a1p"]) for row in rows]),
        "a1v": np.array([float(row["a1v"]) for row in rows]),
    }
    order = np.argsort(data["time"])
    return {name: values[order] for name, values in data.items()}


def collect_day(path: Path, stride: int = 3, order_lots: float = 1.0) -> list[Sample]:
    """把一天的快照转成首达样本。"""
    data = read_series(path)
    prices = data["b1p"]
    sizes = data["b1v"]
    mid = (data["b1p"] + data["a1p"]) / 2.0
    same = prices[1:] == prices[:-1]
    drops = np.where(same, np.maximum(0.0, sizes[:-1] - sizes[1:]), 0.0)
    cumulative = np.concatenate([[0.0], np.cumsum(drops)])
    change_at = np.flatnonzero(np.concatenate([[False], mid[1:] != mid[:-1]]))
    stamps = data["time"]

    samples: list[Sample] = []
    for index in range(0, len(prices) - 1, stride):
        position = np.searchsorted(change_at, index, side="right")
        end = change_at[position] if position < len(change_at) else len(prices) - 1
        eaten = float(cumulative[end] - cumulative[index])
        start = np.searchsorted(stamps, stamps[index] - 180.0)
        span = max(stamps[index] - stamps[start], 1.0)
        rate = float(cumulative[index] - cumulative[start]) / span
        queue = float(sizes[index])
        if queue <= 0:
            continue
        samples.append(
            Sample(queue=queue, rate=rate, filled=eaten >= queue + order_lots)
        )
    return samples


def fit(samples: list[Sample], queue_bins: int = 3, rate_bins: int = 3) -> EmpiricalFillModel:
    """按分箱统计经验成功率，用 Beta(1,1) 平滑。"""
    queues = np.array([sample.queue for sample in samples])
    rates = np.array([sample.rate for sample in samples])
    queue_edges = tuple(np.quantile(queues, np.linspace(0, 1, queue_bins + 1)[1:-1]))
    rate_edges = tuple(np.quantile(rates, np.linspace(0, 1, rate_bins + 1)[1:-1]))
    successes: dict[tuple[int, int], int] = {}
    totals: dict[tuple[int, int], int] = {}
    prior = float(np.mean([sample.filled for sample in samples])) if samples else 0.0
    probe = EmpiricalFillModel(queue_edges, rate_edges, {}, prior)
    for sample in samples:
        key = probe.bucket(sample.queue, sample.rate)
        totals[key] = totals.get(key, 0) + 1
        successes[key] = successes.get(key, 0) + int(sample.filled)
    table = {
        key: (successes[key] + 1.0) / (totals[key] + 2.0) for key in totals
    }
    return EmpiricalFillModel(queue_edges, rate_edges, table, prior)
