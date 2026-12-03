"""成交概率层：用 L1 快照估计触价概率、成交强度 λ(δ) 与折损率 ρ。

三件事，按重要性排序：

1. **触价概率**：在快照 ``k`` 把买单挂在中间价下方 ``δ`` 个 tick，未来
   ``horizon`` 个快照内卖一是否打到这个价。直接数会系统性低估（很多挂单
   在等到结果前就被撤掉，属右删失），所以用 Kaplan-Meier 乘积极限。
2. **成交强度**：把 ``λ(δ) = A·exp(-κδ)`` 拟合成泊松形式，得到 A 与 κ，
   供 AS 的价差项与 GP 的转移强度直接使用。分价差桶拟合，因为 1 tick 价差
   和 8 tick 价差的盘口厚度完全不是一个东西。
3. **折损率 ρ = P(成交 | 触价)**：L1 看不到排队位置，触价不等于成交。
   ``queue_rho`` 用“我的量 / 前面排的量”给出解析近似，``RHO_TIERS`` 给出
   改进价 / 排队价 / 深度价三档经验值，回测里再乘一个全局缩放做敏感性。

δ 的粒度是**半个 tick**：价差 1 tick 时，δ=0.5 正好落在买一（排队），
δ=1.0 才是退一档。只用整数 tick 会把“排队”和“退一档”混为一谈。
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from qmtmm.l1.data import DayBook

# 默认触价观察窗：20 个快照，3 秒粒度约 1 分钟
DEFAULT_HORIZON = 20

# 价差分桶：1 tick / 2-3 tick / >=4 tick
SPREAD_BUCKETS: tuple[tuple[int, int], ...] = ((1, 1), (2, 3), (4, 10_000))

# 三档经验折损率：改进价（我在队首）/ 排队价（我在队尾）/ 深度价（前面还有量）
RHO_TIERS = (0.85, 0.45, 0.20)

# 桶内样本少于此数时回落到样本最多的桶，避免用 10 个样本拟合出荒谬的 κ
MIN_BUCKET_SAMPLES = 500


def _tick_half(values: np.ndarray, tick: float) -> np.ndarray:
    """价格转 half-tick 整数，消除 0.5 tick 的取整歧义。"""
    return np.round(values / tick * 2.0).astype(np.int64)


def _entry_prices(
    book: DayBook, deltas_half: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """按 δ 网格生成买/卖报价（half-tick 整数，已对齐 tick 网格）。

    买单向下取整、卖单向上取整：宁可少赚也不让报价穿到对手价。

    Returns:
        ``(bid2, ask2)``，形状 ``(len(deltas_half), n)``。
    """
    mid2 = _tick_half(book.mid, book.tick)[None, :]
    offset = deltas_half[:, None]
    bid2 = (2.0 * np.floor((mid2 - offset) / 2.0)).astype(np.int64)
    ask2 = (2.0 * np.ceil((mid2 + offset) / 2.0)).astype(np.int64)
    return bid2, ask2


def hit_offsets(
    book: DayBook,
    deltas_half: np.ndarray,
    side: str,
    horizon: int = DEFAULT_HORIZON,
) -> tuple[np.ndarray, np.ndarray]:
    """计算每个快照、每个 δ 的首次触价偏移。

    "触价"与回测口径一致，包含两个通道：对手价穿到我的报价，或者本区间有
    成交打在我的价上（``last`` 越过我的价且成交量增加）。只看前者会把
    "报价贴在买一等成交"误判成几乎不成交。

    Args:
        book: 单日快照。
        deltas_half: δ 网格，单位 half-tick。
        side: ``"buy"`` 或 ``"sell"``。
        horizon: 观察窗，单位快照。

    Returns:
        ``(offset, valid)``。``offset`` 形状 ``(len(deltas_half), n)``，取值
        1..horizon 表示第几个快照触价，``horizon + 1`` 表示窗内未触价；
        ``valid`` 表示该报价在挂出时是非主动的。
    """
    n = book.n
    bid2, ask2 = _entry_prices(book, deltas_half)
    best_bid2 = _tick_half(book.bid, book.tick)[None, :]
    best_ask2 = _tick_half(book.ask, book.tick)[None, :]
    last2 = _tick_half(book.last, book.tick)
    traded = (book.volume > 0) & (book.last > 0)
    if side == "buy":
        prices = bid2
        valid = prices < best_ask2
        book_side = _tick_half(book.ask, book.tick)
        compare_book = lambda step: book_side[step:] <= prices[:, : n - step]  # noqa: E731
        compare_trade = lambda step: traded[step:] & (  # noqa: E731
            last2[step:] <= prices[:, : n - step]
        )
    else:
        prices = ask2
        valid = prices > best_bid2
        book_side = _tick_half(book.bid, book.tick)
        compare_book = lambda step: book_side[step:] >= prices[:, : n - step]  # noqa: E731
        compare_trade = lambda step: traded[step:] & (  # noqa: E731
            last2[step:] >= prices[:, : n - step]
        )

    offset = np.full((len(deltas_half), n), horizon + 1, dtype=np.int16)
    pending = np.ones((len(deltas_half), n), dtype=bool)
    for step in range(1, min(horizon, n - 1) + 1):
        touch = compare_book(step) | compare_trade(step)
        cond = touch & valid[:, : n - step] & pending[:, : n - step]
        offset[:, : n - step][cond] = step
        pending[:, : n - step] &= ~cond
    return offset, valid


def kaplan_meier(offset: np.ndarray, valid: np.ndarray, horizon: int) -> np.ndarray:
    """离散 Kaplan-Meier 生存函数。

    Args:
        offset: ``hit_offsets`` 的输出（一维）。
        valid: 有效样本掩码。
        horizon: 观察窗长度。

    Returns:
        长度 ``horizon + 1`` 的数组，``S[j] = P(到第 j 个快照仍未触价)``。
    """
    survival = np.ones(horizon + 1)
    values = offset[valid]
    if values.size == 0:
        return survival
    at_risk = np.array(
        [np.count_nonzero(values >= step) for step in range(1, horizon + 1)]
    )
    deaths = np.array(
        [np.count_nonzero(values == step) for step in range(1, horizon + 1)]
    )
    acc = 1.0
    for step in range(horizon):
        if at_risk[step] > 0:
            acc *= max(0.0, 1.0 - deaths[step] / at_risk[step])
        survival[step + 1] = acc
    return survival


def _poisson_irls(
    design: np.ndarray, counts: np.ndarray, exposure: np.ndarray, iterations: int = 80
) -> tuple[np.ndarray, float]:
    """带 offset 的泊松回归，IRLS 求解。

    Args:
        design: ``(m, p)`` 自变量矩阵（含截距列）。
        counts: 每组的触价次数。
        exposure: 每组的暴露快照数。
        iterations: 最大迭代次数。

    Returns:
        ``(beta, log_likelihood)``，似然含 ``-log(c!)`` 常数项。
    """
    beta = np.zeros(design.shape[1])
    beta[0] = math.log(
        max(float(np.sum(counts)) / max(float(np.sum(exposure)), 1e-9), 1e-6)
    )
    log_offset = np.log(np.maximum(exposure, 1e-9))
    for _ in range(iterations):
        mu = np.exp(np.clip(design @ beta + log_offset, -30.0, 30.0))
        gradient = design.T @ (counts - mu)
        hessian = design.T @ (design * np.maximum(mu, 1e-9)[:, None])
        try:
            step = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError:
            break
        beta = beta + step
        if float(np.max(np.abs(step))) < 1e-10:
            break
    mu = np.exp(np.clip(design @ beta + log_offset, -30.0, 30.0))
    return beta, _poisson_loglik(counts, mu)


def _poisson_loglik(counts: np.ndarray, mu: np.ndarray) -> float:
    """泊松对数似然，含 ``-log(c!)``。"""
    safe = np.maximum(mu, 1e-12)
    log_fact = np.array([math.lgamma(float(value) + 1.0) for value in counts])
    return float(np.sum(counts * np.log(safe) - safe - log_fact))


def _pseudo_r2(counts: np.ndarray, exposure: np.ndarray, log_lik: float) -> float:
    """对空模型的 McFadden 伪 R²。"""
    total = float(np.sum(counts))
    total_exposure = float(np.sum(exposure))
    if total_exposure <= 0 or total <= 0:
        return 0.0
    mu0 = (total / total_exposure) * exposure
    base = _poisson_loglik(counts, mu0)
    return 1.0 - log_lik / base if base < 0 else 0.0


@dataclass
class SpreadFit:
    """一个价差桶的 λ(δ) 参数。

    Attributes:
        low: 桶下界（tick，含）。
        high: 桶上界（tick，含）。
        a: 泊松强度截距，``λ(0)``，单位 1/快照。
        kappa: 衰减率，单位 1/tick。
        samples: 有效样本数（逐 δ 累加）。
        hits: 触价次数（逐 δ 累加）。
        r2: 伪 R²。
        deltas: 参与拟合的 δ（tick）。
        lambdas: 每个 δ 的实测强度（1/快照）。
    """

    low: int
    high: int
    a: float
    kappa: float
    samples: int
    hits: int
    r2: float
    deltas: list[float] = field(default_factory=list)
    lambdas: list[float] = field(default_factory=list)

    @property
    def label(self) -> str:
        """桶名，用于打印与 JSON 键。"""
        return bucket_label(self.low, self.high)

    def intensity(self, delta_ticks: float) -> float:
        """任意 δ 上的成交强度，单位 1/快照。"""
        return self.a * math.exp(-self.kappa * max(delta_ticks, 0.0))


def bucket_label(low: int, high: int) -> str:
    """价差桶的可读名字。"""
    if high >= 10_000:
        return f"{low}+"
    if low == high:
        return str(low)
    return f"{low}-{high}"


@dataclass
class FillModel:
    """成交概率层的全部产出。

    Attributes:
        symbol: 证券代码。
        horizon: 触价观察窗（快照数）。
        dt_seconds: 平均快照间隔。
        delta_ticks: δ 网格（tick，0.5 步长）。
        survival: ``{"delta=1.0": S 数组}``，全样本生存曲线。
        fits: 分桶拟合结果。
        coverage: ``{桶名: 样本占比}``。
        rho_join: 排队价折损率。
        rho_improve: 改进价折损率。
        rho_deep: 深度价折损率。
        brier: 触价概率的 Brier 分数。
        reliability: 可靠性曲线 ``[(预测均值, 实际频率, 样本数)]``。
        buckets: 价差桶边界。
    """

    symbol: str
    horizon: int
    dt_seconds: float
    delta_ticks: list[float]
    survival: dict[str, list[float]]
    fits: dict[str, SpreadFit]
    coverage: dict[str, float]
    rho_join: float = RHO_TIERS[1]
    rho_improve: float = RHO_TIERS[0]
    rho_deep: float = RHO_TIERS[2]
    brier: float = 0.0
    reliability: list[tuple[float, float, int]] = field(default_factory=list)
    buckets: tuple[tuple[int, int], ...] = SPREAD_BUCKETS

    def bucket_of(self, spread_ticks: float) -> str:
        """按价差取桶名；样本太少的桶回落到样本最多的桶。"""
        value = int(round(spread_ticks))
        chosen = None
        for low, high in self.buckets:
            if low <= value <= high:
                chosen = bucket_label(low, high)
                break
        if chosen is None or chosen not in self.fits:
            chosen = max(self.fits, key=lambda key: self.fits[key].samples)
        if self.fits[chosen].samples < MIN_BUCKET_SAMPLES:
            chosen = max(self.fits, key=lambda key: self.fits[key].samples)
        return chosen

    def fit_for(self, spread_ticks: float) -> SpreadFit:
        """取价差对应的拟合对象。"""
        return self.fits[self.bucket_of(spread_ticks)]

    def hit_prob(
        self, delta_ticks: float, spread_ticks: float, steps: int | None = None
    ) -> float:
        """δ 个 tick 的报价在 ``steps`` 个快照内触价的概率。

        Args:
            delta_ticks: 报价距中间价的距离（tick）。
            spread_ticks: 当前价差（tick）。
            steps: 观察步数，默认用模型自带的 horizon。

        Returns:
            触价概率，0..1。
        """
        use_steps = self.horizon if steps is None else steps
        lam = self.fit_for(spread_ticks).intensity(delta_ticks)
        return float(1.0 - math.exp(-lam * max(use_steps, 0)))

    def fill_prob(
        self,
        delta_ticks: float,
        spread_ticks: float,
        steps: int | None = None,
        rho: float | None = None,
    ) -> float:
        """触价再乘折损率，得到成交概率。"""
        use_rho = self.rho_join if rho is None else rho
        return use_rho * self.hit_prob(delta_ticks, spread_ticks, steps)

    def intensity(self, delta_ticks: float, spread_ticks: float) -> float:
        """每快照成交强度，已乘折损率（排队价口径）。"""
        return self.rho_join * self.fit_for(spread_ticks).intensity(delta_ticks)

    def to_dict(self) -> dict[str, object]:
        """序列化为可 JSON 落盘的字典。"""
        return {
            "symbol": self.symbol,
            "horizon": self.horizon,
            "dt_seconds": self.dt_seconds,
            "delta_ticks": self.delta_ticks,
            "survival": self.survival,
            "coverage": self.coverage,
            "rho_join": self.rho_join,
            "rho_improve": self.rho_improve,
            "rho_deep": self.rho_deep,
            "brier": self.brier,
            "reliability": [list(row) for row in self.reliability],
            "fits": {
                key: {
                    "low": fit.low,
                    "high": fit.high,
                    "a": fit.a,
                    "kappa": fit.kappa,
                    "samples": fit.samples,
                    "hits": fit.hits,
                    "r2": fit.r2,
                    "deltas": fit.deltas,
                    "lambdas": fit.lambdas,
                }
                for key, fit in self.fits.items()
            },
        }


def fit_fill_model(
    books: list[DayBook],
    horizon: int = DEFAULT_HORIZON,
    max_delta: int | None = None,
    min_hits: int = 30,
) -> FillModel:
    """在多个交易日上拟合成交概率模型。

    Args:
        books: 交易日列表。
        horizon: 触价观察窗（快照）。
        max_delta: δ 网格上界（tick）；``None`` 取价差 95 分位 + 3。
        min_hits: 参与泊松拟合的最少触价次数。

    Returns:
        拟合好的 ``FillModel``。
    """
    if not books:
        raise ValueError("没有可用的交易日")
    spreads = np.concatenate([book.spread_ticks for book in books])
    upper = max_delta if max_delta is not None else int(np.quantile(spreads, 0.95)) + 3
    upper = max(3, upper)
    # 从 0.5 起步：δ=0 的报价在任何价差下都会取整到买一/卖一，与 δ=0.5 重复，
    # 留着会让泊松回归在同一个价格上出现两个人造观测点。
    deltas_half = np.arange(1, 2 * upper + 1, dtype=np.int64)
    delta_ticks = deltas_half / 2.0
    dt_seconds = float(np.median(np.concatenate([book.dt for book in books])))

    # 买卖两侧合并：触价机制对称，合并后样本量翻倍。
    offsets: list[np.ndarray] = []
    valids: list[np.ndarray] = []
    spread_blocks: list[np.ndarray] = []
    for book in books:
        for side in ("buy", "sell"):
            offset, valid = hit_offsets(book, deltas_half, side, horizon)
            offsets.append(offset)
            valids.append(valid)
            spread_blocks.append(np.broadcast_to(book.spread_ticks, offset.shape))
    all_offset = np.concatenate(offsets, axis=1)
    all_valid = np.concatenate(valids, axis=1)
    all_spread = np.concatenate(spread_blocks, axis=1)

    survival: dict[str, list[float]] = {}
    for index, delta in enumerate(delta_ticks):
        survival[f"delta={delta:.1f}"] = kaplan_meier(
            all_offset[index], all_valid[index], horizon
        ).tolist()

    fits: dict[str, SpreadFit] = {}
    rel_sum = np.zeros((10, 3))
    brier_total = 0.0
    brier_count = 0
    bucket_samples: dict[str, int] = {}

    for low, high in SPREAD_BUCKETS:
        label = bucket_label(low, high)
        in_bucket = (all_spread >= low) & (all_spread <= high)
        delta_rows: list[float] = []
        counts: list[float] = []
        exposures: list[float] = []
        bucket_hits = 0
        bucket_total = 0
        for index, delta in enumerate(delta_ticks):
            mask = all_valid[index] & in_bucket[index]
            size = int(np.count_nonzero(mask))
            if size == 0:
                continue
            values = all_offset[index][mask]
            events = int(np.count_nonzero(values <= horizon))
            exposure = float(np.sum(np.minimum(values, horizon)))
            bucket_hits += events
            bucket_total += size
            if events < min_hits or exposure <= 0:
                continue
            delta_rows.append(float(delta))
            counts.append(float(events))
            exposures.append(exposure)

            lam = events / exposure
            predicted = 1.0 - math.exp(-lam * horizon)
            realised = (values <= horizon).astype(float)
            brier_total += float(np.sum((predicted - realised) ** 2))
            brier_count += size
            bin_index = int(min(max(predicted * 10.0, 0.0), 9.0))
            rel_sum[bin_index, 0] += predicted * size
            rel_sum[bin_index, 1] += float(np.sum(realised))
            rel_sum[bin_index, 2] += size

        if delta_rows:
            design = np.column_stack([np.ones(len(delta_rows)), -np.array(delta_rows)])
            beta, log_lik = _poisson_irls(
                design, np.array(counts), np.array(exposures)
            )
            a = float(math.exp(beta[0]))
            kappa = float(beta[1])
            r2 = _pseudo_r2(np.array(counts), np.array(exposures), log_lik)
            lambdas = (np.array(counts) / np.array(exposures)).tolist()
        else:
            a, kappa, r2, lambdas = 1e-6, 1.0, 0.0, []

        fits[label] = SpreadFit(
            low=low,
            high=high,
            a=max(a, 1e-9),
            kappa=max(kappa, 1e-4),
            samples=bucket_total,
            hits=bucket_hits,
            r2=r2,
            deltas=delta_rows,
            lambdas=lambdas,
        )
        bucket_samples[label] = bucket_total

    total_samples = sum(bucket_samples.values())
    coverage = {
        label: (value / total_samples if total_samples else 0.0)
        for label, value in bucket_samples.items()
    }
    return FillModel(
        symbol=books[0].symbol,
        horizon=horizon,
        dt_seconds=dt_seconds,
        delta_ticks=delta_ticks.tolist(),
        survival=survival,
        fits=fits,
        coverage=coverage,
        brier=brier_total / brier_count if brier_count else 0.0,
        reliability=_reliability(rel_sum),
    )


def _reliability(rel_sum: np.ndarray) -> list[tuple[float, float, int]]:
    """把预测概率分箱的累加量转成可靠性曲线。"""
    output: list[tuple[float, float, int]] = []
    for index in range(rel_sum.shape[0]):
        count = int(rel_sum[index, 2])
        if count == 0:
            continue
        output.append(
            (float(rel_sum[index, 0] / count), float(rel_sum[index, 1] / count), count)
        )
    return output


def queue_rho(order_lots: float, front_lots: float, alpha: float = 0.6) -> float:
    """用排队位置近似折损率。

    触价时能成交，前提是前面的量被打完。假设排队期间还有 ``alpha`` 倍
    当前盘口量的新单插到前面，则 ``ρ ≈ Q_my / (Q_my + alpha·V_front)``。

    Args:
        order_lots: 我的报单量（张/份）。
        front_lots: 触价那一档的挂单量。
        alpha: 插队系数，0.6 表示排队期间前面又多出 60% 的量。

    Returns:
        折损率，0..1。
    """
    if order_lots <= 0 or front_lots <= 0:
        return 1.0
    return float(order_lots / (order_lots + alpha * front_lots))


def rho_by_tier(price_ticks_from_best: float, model: FillModel | None = None) -> float:
    """按报价相对盘口的位置给折损率。

    Args:
        price_ticks_from_best: 报价比对手价好多少 tick。买单 ``best_bid - p``，
            卖单 ``p - best_ask``；正数表示改进价，0 表示排队价，负数表示深度价。
        model: 提供时用其中的三档参数。

    Returns:
        折损率。
    """
    improve, join, deep = (
        (model.rho_improve, model.rho_join, model.rho_deep)
        if model is not None
        else RHO_TIERS
    )
    if price_ticks_from_best >= 1:
        return improve
    if price_ticks_from_best >= 0:
        return join
    return deep


def save_model(model: FillModel, path: Path | str) -> Path:
    """把模型写成 JSON。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(model.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return target


def lambda_table(model: FillModel) -> list[dict[str, float | str]]:
    """展开成逐桶逐 δ 的明细表，便于写 CSV。"""
    rows: list[dict[str, float | str]] = []
    for fit in model.fits.values():
        for delta, lam in zip(fit.deltas, fit.lambdas, strict=True):
            rows.append(
                {
                    "bucket": fit.label,
                    "delta_ticks": delta,
                    "lambda_per_snapshot": lam,
                    "hit_prob_h": 1.0 - math.exp(-lam * model.horizon),
                    "fill_prob_join": model.rho_join
                    * (1.0 - math.exp(-lam * model.horizon)),
                    "samples": float(fit.samples),
                }
            )
    return rows


@dataclass
class DeltaEdge:
    """某个 δ 上的“价差 − 逆向选择”分解。

    Attributes:
        delta_ticks: 报价距中间价的距离（tick）。
        bucket: 价差桶名。
        hits: 触价次数。
        capture: 理论价差收入（tick），等于 δ。
        drift: 触价后 ``forward`` 期按方向调整的中价变动（tick）。
        edge: ``capture + drift``，即单笔净边际。
        median_edge: 单笔净边际的中位数，抗尾部。
    """

    delta_ticks: float
    bucket: str
    hits: int
    capture: float
    drift: float
    edge: float
    median_edge: float


def analyze_edge(
    books: list[DayBook],
    model: FillModel,
    forward: int = 20,
    max_delta: int | None = None,
) -> list[DeltaEdge]:
    """按 δ 统计“收到多少价差、之后被逆向选择多少”。

    这是讨论稿 1.6 的落地：``E[π] = δ − AC``，AC 用触价后 ``forward`` 期
    的中价漂移衡量。如果某个 δ 上 ``edge`` 还是负的，说明这个位置做得越多
    亏得越多，跟报价多精细无关。

    Args:
        books: 交易日列表。
        model: 成交概率模型（提供 δ 网格与分桶）。
        forward: 触价后观察期（快照）。
        max_delta: δ 上界（tick），``None`` 用模型网格。

    Returns:
        逐桶逐 δ 的明细，按桶、δ 排序。
    """
    deltas = np.array(model.delta_ticks)
    if max_delta is not None:
        deltas = deltas[deltas <= max_delta]
    deltas_half = np.round(deltas * 2).astype(np.int64)
    sums: dict[tuple[str, float], list[float]] = {}
    values: dict[tuple[str, float], list[float]] = {}
    for book in books:
        if book.n <= forward + model.horizon:
            continue
        for side in ("buy", "sell"):
            offset, valid = hit_offsets(book, deltas_half, side, model.horizon)
            prices = (
                _entry_prices(book, deltas_half)[0]
                if side == "buy"
                else _entry_prices(book, deltas_half)[1]
            )
            for index, delta in enumerate(deltas):
                bucket = model.bucket_of(float(np.median(book.spread_ticks)))
                spread_mask = np.isin(
                    book.spread_ticks.astype(int),
                    [
                        value
                        for low, high in model.buckets
                        if model.bucket_of(low) == bucket
                        for value in range(low, min(high, 60) + 1)
                    ],
                )
                mask = valid[index] & spread_mask & (offset[index] <= model.horizon)
                if not mask.any():
                    continue
                fill_index = np.arange(book.n)[mask] + offset[index][mask]
                fill_index = np.minimum(fill_index, book.n - 1)
                exit_index = np.minimum(fill_index + forward, book.n - 1)
                price = prices[index][mask] / 2.0 * book.tick
                sign = 1.0 if side == "buy" else -1.0
                edge = sign * (book.mid[exit_index] - price) / book.tick
                key = (bucket, float(delta))
                sums.setdefault(key, [0.0, 0.0, 0.0])
                sums[key][0] += float(np.sum(edge))
                sums[key][1] += float(len(edge))
                values.setdefault(key, []).extend(edge.tolist())

    rows: list[DeltaEdge] = []
    for (bucket, delta), (total, count, _) in sorted(sums.items()):
        if count <= 0:
            continue
        samples = np.array(values[(bucket, delta)])
        rows.append(
            DeltaEdge(
                delta_ticks=delta,
                bucket=bucket,
                hits=int(count),
                capture=delta,
                drift=float(total / count - delta),
                edge=float(total / count),
                median_edge=float(np.median(samples)),
            )
        )
    return rows


def best_delta(rows: list[DeltaEdge], bucket: str | None = None) -> float:
    """取净边际最高且为正的最小 δ；全为负时返回净边际最高的 δ。"""
    selected = [row for row in rows if bucket is None or row.bucket == bucket]
    if not selected:
        return 0.5
    positive = [row for row in selected if row.edge > 0]
    if positive:
        return float(min(row.delta_ticks for row in positive))
    return float(max(selected, key=lambda row: row.edge).delta_ticks)
