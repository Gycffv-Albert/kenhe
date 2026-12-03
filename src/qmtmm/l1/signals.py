"""信号层：把 L1 快照变成“报价该往哪边偏”的连续预测。

Cont 模型要区分限价单到达、市价单到达与撤单，L1 只有存量，三类事件不可
识别；这里换成四组可直接观测的特征：

- **微价格**：``m* = (a·V^b + b·V^a)/(V^a+V^b)``，把买卖盘厚度编码进价格。
- **多档加权不平衡**：``Σ w_j(V^b_j − V^a_j) / Σ w_j(V^b_j + V^a_j)``，
  近档权重高；只有一档时退化为买一不平衡。
- **OFI**：Cont-Kukanov-Stoikov (2014)，只用买一卖一的价量变化，天生 L1 口径。
- **tick-rule 主动流**：用 ``last`` 与上一期中间价比较劈分方向，得到买卖
  成交速率比 ``R = λ^a/λ^b``；这是 5.7 的净额近似，误差在双向混杂与大单
  切割上，所以只当特征用，不当独立信号用。

预测目标是未来 ``horizon`` 个快照的中间价变动（tick），用 ridge 回归给出
期望值，直接进 AS 的 ``μτ`` 项；另外给一个可解释的马尔可夫状态表，用于
核对符号方向。样本按交易日切分，测试集只留最后几天，避免重叠样本把
样本内指标撑高。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from qmtmm.l1.data import DayBook

# 特征名顺序固定，落盘与复现都依赖它
FEATURES = (
    "imb1",
    "micro_ticks",
    "spread_ticks",
    "log_depth",
    "ofi",
    "mom_ticks",
    "trade_imb",
    "tod_frac",
    "is_open30",
    "is_close30",
)

# 多档不平衡的指数衰减权重：第 j 档权重 exp(-j/2)
LEVEL_WEIGHTS = np.exp(-np.arange(5) / 2.0)


def _rolling_sum(values: np.ndarray, window: int) -> np.ndarray:
    """前向窗口求和，窗口不足时用已有样本。"""
    csum = np.concatenate([[0.0], np.cumsum(values)])
    index = np.arange(len(values))
    start = np.maximum(0, index - window + 1)
    return csum[index + 1] - csum[start]


def _weighted_imbalance(book: DayBook) -> np.ndarray:
    """多档加权不平衡；多档缺失时自动退化为买一不平衡。"""
    if book.bid_sz is None or book.ask_sz is None or book.levels <= 0:
        return book.imbalance
    levels = book.levels
    weights = LEVEL_WEIGHTS[:levels]
    bid = np.nan_to_num(book.bid_sz[:levels], nan=0.0)
    ask = np.nan_to_num(book.ask_sz[:levels], nan=0.0)
    num = np.sum(weights[:, None] * (bid - ask), axis=0)
    den = np.sum(weights[:, None] * (bid + ask), axis=0)
    return np.divide(num, den, out=np.zeros_like(num), where=den > 0)


def order_flow_imbalance(book: DayBook) -> np.ndarray:
    """Cont-Kukanov-Stoikov 的 OFI，用平均盘口量归一化。

    买一价升 = 有人抢着买（正贡献），买一价降 = 买盘退了（负贡献）；
    卖一价降 = 有人砸（负贡献），卖一价升 = 卖盘退了（正贡献）。

    Args:
        book: 单日快照。

    Returns:
        长度与快照数相同的 OFI 序列，首值为 0。
    """
    bid = book.bid
    ask = book.ask
    bv = book.bid_vol
    av = book.ask_vol
    prev_bid = np.concatenate([[bid[0]], bid[:-1]])
    prev_ask = np.concatenate([[ask[0]], ask[:-1]])
    prev_bv = np.concatenate([[bv[0]], bv[:-1]])
    prev_av = np.concatenate([[av[0]], av[:-1]])
    e = (
        (bid >= prev_bid) * bv
        - (bid <= prev_bid) * prev_bv
        - (ask <= prev_ask) * av
        + (ask >= prev_ask) * prev_av
    )
    scale = float(np.mean(bv + av)) or 1.0
    return e / scale


def signed_volume(book: DayBook) -> tuple[np.ndarray, np.ndarray]:
    """用 tick rule 劈分区间成交量。

    比较 ``last`` 与上一期中间价：高于中间价算主动买，低于算主动卖，相等
    时沿用上一笔方向（tick test）。

    Args:
        book: 单日快照。

    Returns:
        ``(buy_volume, sell_volume)``。
    """
    prev_mid = np.concatenate([[book.mid[0]], book.mid[:-1]])
    direction = np.sign(book.last - prev_mid)
    carried = np.zeros_like(direction)
    last = 0.0
    for index, value in enumerate(direction):
        if value != 0:
            last = value
        carried[index] = last
    volume = np.maximum(book.volume, 0.0)
    buy = np.where(carried > 0, volume, 0.0)
    sell = np.where(carried < 0, volume, 0.0)
    return buy, sell


def build_features(book: DayBook, horizon: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """构建特征矩阵与预测目标。

    Args:
        book: 单日快照。
        horizon: 预测窗口（快照数）。

    Returns:
        ``(X, y)``，``X`` 形状 ``(n - horizon, len(FEATURES))``，``y`` 是未来
        ``horizon`` 期中间价变动（tick）。特征严格只用 ``<= t`` 的信息。
    """
    n = book.n
    tick = book.tick
    micro_ticks = (book.micro - book.mid) / tick
    log_depth = np.log1p(book.bid_vol + book.ask_vol)
    ofi = order_flow_imbalance(book)
    buy, sell = signed_volume(book)
    window = max(horizon, 1)
    buy_sum = _rolling_sum(buy, window)
    sell_sum = _rolling_sum(sell, window)
    total = buy_sum + sell_sum
    trade_imb = np.divide(
        buy_sum - sell_sum, total, out=np.zeros_like(total), where=total > 0
    )
    mom = book.mu_ticks
    tod_frac = (book.tod - 34200.0) / 23400.0
    is_open = (book.tod <= 34200.0 + 1800.0).astype(float)
    is_close = (book.tod >= 52200.0).astype(float)

    stacked = np.column_stack(
        [
            _weighted_imbalance(book),
            micro_ticks,
            book.spread_ticks,
            log_depth,
            ofi,
            mom,
            trade_imb,
            tod_frac,
            is_open,
            is_close,
        ]
    )
    target_index = np.arange(n - horizon)
    y = (book.mid[target_index + horizon] - book.mid[target_index]) / tick
    return stacked[target_index], y


@dataclass
class RidgeSignal:
    """线性信号模型：标准化特征 → 未来中间价变动（tick）。

    Attributes:
        mean: 训练集特征均值。
        std: 训练集特征标准差。
        coef: 回归系数（标准化尺度）。
        intercept: 截距。
        names: 特征名。
        horizon: 预测窗口。
        train_r2: 训练集 R²。
        test_r2: 测试集 R²。
        test_ic: 测试集信息系数（预测与实际的相关系数）。
        test_hit: 测试集方向命中率（剔除持平样本）。
        per_day: 逐日测试指标。
    """

    mean: np.ndarray
    std: np.ndarray
    coef: np.ndarray
    intercept: float
    names: tuple[str, ...]
    horizon: int
    train_r2: float = 0.0
    test_r2: float = 0.0
    test_ic: float = 0.0
    test_hit: float = 0.0
    per_day: list[dict[str, float]] = field(default_factory=list)

    def predict(self, features: np.ndarray) -> np.ndarray:
        """对特征矩阵给出预测（tick）。"""
        if features.size == 0:
            return np.zeros(0)
        standardized = (features - self.mean) / self.std
        return standardized @ self.coef + self.intercept

    def predict_series(self, book: DayBook) -> np.ndarray:
        """对整段快照给出逐点预测，末尾不足窗口的用最后值补齐。"""
        features, _ = build_features(book, self.horizon)
        values = self.predict(features)
        if len(values) == 0:
            return np.zeros(book.n)
        pad = book.n - len(values)
        return np.concatenate([values, np.full(pad, values[-1])])

    def coefficients(self) -> list[tuple[str, float]]:
        """按绝对值从大到小返回系数，便于解释。"""
        pairs = list(zip(self.names, self.coef, strict=True))
        return sorted(pairs, key=lambda item: abs(item[1]), reverse=True)


def _standardize(train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """训练集均值与标准差，标准差下限 1e-9。"""
    mean = train.mean(axis=0)
    std = train.std(axis=0)
    std = np.where(std < 1e-9, 1.0, std)
    return mean, std


def _r2(actual: np.ndarray, predicted: np.ndarray) -> float:
    """决定系数。"""
    if len(actual) < 2:
        return 0.0
    residual = float(np.sum((actual - predicted) ** 2))
    total = float(np.sum((actual - actual.mean()) ** 2))
    return 1.0 - residual / total if total > 0 else 0.0


def fit_ridge(
    books: list[DayBook],
    horizon: int = 5,
    ridge: float = 1.0,
    test_days: int = 3,
) -> RidgeSignal:
    """按交易日切分训练/测试，拟合 ridge 信号模型。

    Args:
        books: 交易日列表，按时间升序。
        horizon: 预测窗口（快照）。
        ridge: 岭系数（在标准化尺度上）。
        test_days: 留作测试的末尾交易日数。

    Returns:
        拟合好的 ``RidgeSignal``。
    """
    if not books:
        raise ValueError("没有可用的交易日")
    split = max(1, len(books) - test_days)
    train_books = books[:split]
    test_books = books[split:] if split < len(books) else books[-1:]
    x_train = np.vstack([build_features(book, horizon)[0] for book in train_books])
    y_train = np.concatenate([build_features(book, horizon)[1] for book in train_books])

    mean, std = _standardize(x_train)
    design = (x_train - mean) / std
    gram = design.T @ design + ridge * np.eye(design.shape[1])
    coef = np.linalg.solve(gram, design.T @ y_train)
    intercept = float(y_train.mean())
    train_pred = design @ coef + intercept

    test_r2: list[float] = []
    test_ic: list[float] = []
    test_hit: list[float] = []
    per_day: list[dict[str, float]] = []
    for book in test_books:
        features, target = build_features(book, horizon)
        if len(target) < 10:
            continue
        predicted = ((features - mean) / std) @ coef + intercept
        r2 = _r2(target, predicted)
        ic = float(np.corrcoef(predicted, target)[0, 1]) if np.std(predicted) > 0 else 0.0
        mask = np.abs(target) > 1e-9
        hit = float(np.mean(np.sign(predicted[mask]) == np.sign(target[mask]))) if mask.any() else 0.0
        test_r2.append(r2)
        test_ic.append(ic)
        test_hit.append(hit)
        per_day.append(
            {
                "day": float(book.day.replace("-", "")),
                "r2": r2,
                "ic": ic,
                "hit": hit,
                "n": float(len(target)),
            }
        )

    return RidgeSignal(
        mean=mean,
        std=std,
        coef=coef,
        intercept=intercept,
        names=FEATURES,
        horizon=horizon,
        train_r2=_r2(y_train, train_pred),
        test_r2=float(np.mean(test_r2)) if test_r2 else 0.0,
        test_ic=float(np.mean(test_ic)) if test_ic else 0.0,
        test_hit=float(np.mean(test_hit)) if test_hit else 0.0,
        per_day=per_day,
    )


@dataclass
class MarkovTable:
    """可解释的状态表：``P(涨 | 不平衡桶, 价差桶, 上一期方向)``。

    Attributes:
        imb_edges: 不平衡的分桶边界（训练集分位数）。
        prob: ``{(imb, spread, direction): (p_down, p_flat, p_up)}``。
        base: 全样本三分类基准频率。
        log_loss: 测试集对数损失。
        accuracy: 测试集方向命中率（含持平）。
    """

    imb_edges: tuple[float, ...]
    prob: dict[tuple[int, int, int], tuple[float, float, float]]
    base: tuple[float, float, float]
    log_loss: float = 0.0
    accuracy: float = 0.0

    def predict(self, imb: float, spread: int, direction: int) -> tuple[float, float, float]:
        """查表得到三分类概率。"""
        bucket = int(np.searchsorted(self.imb_edges, imb, side="right"))
        return self.prob.get(
            (bucket, min(max(spread, 1), 4), direction), self.base
        )


def fit_markov_table(
    books: list[DayBook], horizon: int = 5, test_days: int = 3
) -> MarkovTable:
    """用频率法估计状态转移表，并在末尾交易日上检验。

    Args:
        books: 交易日列表。
        horizon: 预测窗口。
        test_days: 测试集交易日数。

    Returns:
        估计好的 ``MarkovTable``。
    """
    if not books:
        raise ValueError("没有可用的交易日")
    split = max(1, len(books) - test_days)
    train_books = books[:split]
    test_books = books[split:] if split < len(books) else books[-1:]

    imb_values = np.concatenate([_weighted_imbalance(book) for book in train_books])
    edges = tuple(np.quantile(imb_values, [0.2, 0.4, 0.6, 0.8]))

    counts: dict[tuple[int, int, int], np.ndarray] = {}
    base_counts = np.zeros(3)
    for book in train_books:
        imb = _weighted_imbalance(book)
        direction = np.concatenate(
            [[0], np.sign(np.diff(book.mid))]
        ).astype(int)
        target = np.sign(
            book.mid[horizon:] - book.mid[:-horizon]
        ).astype(int)
        size = len(target)
        spread = np.minimum(np.maximum(book.spread_ticks[:size].astype(int), 1), 4)
        buckets = np.searchsorted(edges, imb[:size], side="right")
        state = list(zip(buckets.tolist(), spread.tolist(), direction[:size].tolist(), strict=True))
        for item, label in zip(state, target, strict=True):
            counts.setdefault(item, np.zeros(3))[label + 1] += 1.0
            base_counts[label + 1] += 1.0

    prob: dict[tuple[int, int, int], tuple[float, float, float]] = {}
    for key, value in counts.items():
        smoothed = value + 1.0
        total = float(smoothed.sum())
        prob[key] = (
            float(smoothed[0] / total),
            float(smoothed[1] / total),
            float(smoothed[2] / total),
        )
    base_smoothed = base_counts + 1.0
    base = tuple(float(value / base_smoothed.sum()) for value in base_smoothed)

    losses: list[float] = []
    hits: list[float] = []
    for book in test_books:
        imb = _weighted_imbalance(book)
        direction = np.concatenate([[0], np.sign(np.diff(book.mid))]).astype(int)
        target = np.sign(book.mid[horizon:] - book.mid[:-horizon]).astype(int)
        size = len(target)
        spread = np.minimum(np.maximum(book.spread_ticks[:size].astype(int), 1), 4)
        buckets = np.searchsorted(edges, imb[:size], side="right")
        for index in range(size):
            key = (int(buckets[index]), int(spread[index]), int(direction[index]))
            probs = prob.get(key, base)
            label = int(target[index]) + 1
            losses.append(-math.log(max(probs[label], 1e-12)))
            hits.append(float(np.argmax(probs) - 1 == int(target[index])))
    return MarkovTable(
        imb_edges=edges,
        prob=prob,
        base=base,  # type: ignore[arg-type]
        log_loss=float(np.mean(losses)) if losses else 0.0,
        accuracy=float(np.mean(hits)) if hits else 0.0,
    )


def summarize(signal: RidgeSignal, markov: MarkovTable) -> dict[str, object]:
    """把两个模型的诊断指标合成一个可打印/落盘的字典。"""
    return {
        "horizon": signal.horizon,
        "train_r2": signal.train_r2,
        "test_r2": signal.test_r2,
        "test_ic": signal.test_ic,
        "test_hit": signal.test_hit,
        "markov_log_loss": markov.log_loss,
        "markov_accuracy": markov.accuracy,
        "coefficients": [[name, float(value)] for name, value in signal.coefficients()],
        "per_day": signal.per_day,
    }
