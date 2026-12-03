"""报价策略的参数化与拟合。

把"报多远、什么时候报"写成三个数，然后在训练段上搜、在测试段上验：

    δ_lower = delta_intercept + delta_slope × spread
    只在 spread ≥ min_spread 时报价

**目标函数为什么不只用总 PnL。** 总盈亏可以精确拆成两块::

    总 PnL = Σ capture×量 − 费 + Σ q_t·Δm_t
             └─ 做市净收入 ─┘   └─ 库存漂移 ─┘

第一块只取决于"报在哪、成交在哪"，第二块只取决于"持多少仓、行情怎么走"。
拿总 PnL 当目标，等于让优化器去同时押注第二块——而它控制不了第二块，
只能靠"在训练段站对边"，于是拟合出来的是行情，不是报价。

这里提供两种目标：

``spread``
    ``Σ capture×量 − 费``。只看成交那一刻的账面优势，是报价质量的**下界**
    （不含成交后的漂移），偏保守。
``edge``
    ``Σ (capture + markout)×量 − 费``。把成交后 20 个快照的逆向选择也算进来，
    更接近单笔真实边际；但它完全不惩罚库存，最优解往往把持仓推到上限。
``risk``
    在 ``edge`` 基础上再扣库存占用成本::

        − risk_lambda × Σ|q_t| × Δt / 86400

    ``risk_lambda`` 的单位是"元 / 手 / 天"，含义是"持一手仓位一天，要求它
    至少赚回多少"。它不是一个能被数据识别出来的客观参数——不同的 λ 对应
    不同的风险偏好，数据只能告诉你每条 λ 上的收益与波动，选哪条是业务决定。
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np

from qmtmm.l1 import backtest_l1, fill_prob, signals
from qmtmm.l1.as_l1 import ASConfig, ASQuoter
from qmtmm.l1.data import DayBook, InstrumentSpec, book_quality
from qmtmm.l1.params import queue_alpha, trend_beta
from qmtmm.l1.signals import RidgeSignal

# 搜索网格：截距（tick）× 斜率 × 最小报价价差（tick）
INTERCEPTS = (5.0, 10.0, 15.0, 20.0)
SLOPES = (0.0, 0.5, 1.0)
MIN_SPREADS = (0.0, 6.0, 9.0, 15.0)


@dataclass
class QuotePolicy:
    """报价距离与报价时段的参数化。

    Attributes:
        delta_intercept: 半价差地板（tick）。
        delta_slope: 半价差随市场价差的斜率。
        min_spread: 最小报价价差（tick），低于此值不报价。
    """

    delta_intercept: float
    delta_slope: float
    min_spread: float

    def label(self) -> str:
        """简短标签。"""
        return (
            f"d{self.delta_intercept:g}+{self.delta_slope:g}s/s>={self.min_spread:g}"
        )

    def config(self, base: ASConfig) -> ASConfig:
        """套到基准配置上。

        ``max_delta_frac`` 放到很大，让地板真正生效而不是被市场价差截断。
        """
        return dataclasses.replace(
            base,
            min_delta_ticks=self.delta_intercept,
            delta_slope=self.delta_slope,
            min_spread_to_quote=self.min_spread,
            max_delta_frac=200.0,
        )


@dataclass
class PolicyScore:
    """一个参数组合在一段数据上的表现。

    Attributes:
        policy: 参数。
        score: 目标值，``价差收入 − 手续费``。
        pnl: 总盈亏（含库存漂移），仅作参考。
        spread_income: 价差收入（元）。
        fee: 手续费（元）。
        fills: 成交笔数。
        edge: 平均价差净边际（tick）。
        mean_abs_position: 平均持仓绝对值（手）。
    """

    policy: QuotePolicy
    score: float
    pnl: float
    spread_income: float
    fee: float
    fills: int
    edge: float
    mean_abs_position: float

    def as_row(self) -> dict[str, object]:
        """转成可写 CSV 的一行。"""
        return {
            "delta_intercept": self.policy.delta_intercept,
            "delta_slope": self.policy.delta_slope,
            "min_spread": self.policy.min_spread,
            "score": self.score,
            "pnl": self.pnl,
            "spread_income": self.spread_income,
            "fee": self.fee,
            "fills": self.fills,
            "edge": self.edge,
            "mean_abs_position": self.mean_abs_position,
        }


def evaluate_policy(
    policy: QuotePolicy,
    books: list[DayBook],
    spec: InstrumentSpec,
    fill_model: fill_prob.FillModel,
    signal_model: RidgeSignal | None,
    base_config: ASConfig,
    backtest_config: backtest_l1.BacktestConfig,
    objective: str = "spread",
    risk_lambda: float = 1.0,
) -> PolicyScore:
    """在一段交易日上评估一个参数组合。

    Args:
        policy: 报价参数。
        books: 交易日。
        spec: 标的静态口径。
        fill_model: 成交概率模型。
        signal_model: 信号模型。
        base_config: 基准报价配置（提供手数、G 等）。
        backtest_config: 回测配置。
        objective: ``"spread"`` 用 ``Σcapture − 费``；``"edge"`` 用
            ``Σ(capture+markout) − 费``；``"risk"`` 再扣库存占用成本。
        risk_lambda: 库存占用成本，元/手/天，仅 ``objective="risk"`` 时生效。

    Returns:
        ``PolicyScore``。
    """
    config = policy.config(base_config)
    quoter = ASQuoter(config, fill_model, signal_model, tick=spec.tick)
    result = backtest_l1.Backtester(
        quoter, fill_model, backtest_config, tick=spec.tick, lot_size=spec.lot
    ).run(books, label=policy.label())
    # 纯做市净收入：剔除库存漂移，避免把方向运气拟合进来
    if objective in ("edge", "risk"):
        traded_lots = sum(
            trade.lots for trade in result.trades if trade.tier != "flatten"
        )
        score = float(
            result.edge_mean * traded_lots * spec.lot * spec.tick - result.fee_total
        )
        if objective == "risk":
            score -= inventory_cost(result.position, books, risk_lambda)
    else:
        score = float(result.spread_income_yuan - result.fee_total)
    return PolicyScore(
        policy=policy,
        score=score,
        pnl=result.total_pnl,
        spread_income=result.spread_income_yuan,
        fee=result.fee_total,
        fills=result.fills,
        edge=result.edge_mean,
        mean_abs_position=result.mean_abs_position,
    )


def fit_quote_policy(
    books: list[DayBook],
    spec: InstrumentSpec,
    fill_model: fill_prob.FillModel,
    signal_model: RidgeSignal | None,
    base_config: ASConfig,
    backtest_config: backtest_l1.BacktestConfig,
    intercepts: tuple[float, ...] = INTERCEPTS,
    slopes: tuple[float, ...] = SLOPES,
    min_spreads: tuple[float, ...] = MIN_SPREADS,
    objective: str = "spread",
    risk_lambda: float = 1.0,
) -> list[PolicyScore]:
    """在给定交易日上网格搜索报价参数。

    Args:
        books: 训练用交易日。
        spec: 标的静态口径。
        fill_model: 成交概率模型。
        signal_model: 信号模型。
        base_config: 基准报价配置。
        backtest_config: 回测配置。
        intercepts: 截距候选。
        slopes: 斜率候选。
        min_spreads: 最小价差候选。
        objective: 目标函数，``"spread"`` / ``"edge"`` / ``"risk"``。
        risk_lambda: 库存占用成本，元/手/天。

    Returns:
        所有候选的评估结果，按 ``score`` 降序。
    """
    rows: list[PolicyScore] = []
    for intercept in intercepts:
        for slope in slopes:
            for min_spread in min_spreads:
                policy = QuotePolicy(intercept, slope, min_spread)
                rows.append(
                    evaluate_policy(
                        policy,
                        books,
                        spec,
                        fill_model,
                        signal_model,
                        base_config,
                        backtest_config,
                        objective=objective,
                        risk_lambda=risk_lambda,
                    )
                )
    rows.sort(key=lambda row: row.score, reverse=True)
    return rows


def inventory_cost(position: np.ndarray, books: list[DayBook], lam: float) -> float:
    """持仓占用成本（元）。

    ``Σ|q_t| × Δt`` 的单位是"手·秒"，除以 86400 折成"手·天"，再乘 λ（元/手/天）。

    Args:
        position: 逐快照持仓（手）。
        books: 交易日，提供每个快照的间隔。
        lam: 元 / 手 / 天。

    Returns:
        成本（元），``lam<=0`` 时返回 0。
    """
    if lam <= 0 or len(position) == 0:
        return 0.0
    total = 0.0
    cursor = 0
    for book in books:
        segment = position[cursor : cursor + book.n]
        total += float(np.sum(np.abs(segment) * book.dt))
        cursor += book.n
    return float(lam * total / 86400.0)


def split_books(books: list[DayBook], train_ratio: float = 0.5) -> tuple[list[DayBook], list[DayBook]]:
    """按交易日前后切分，前段拟合、后段验证。

    Args:
        books: 全部交易日。
        train_ratio: 训练段占比。

    Returns:
        ``(train, test)``。
    """
    cut = max(1, min(len(books) - 1, int(round(len(books) * train_ratio))))
    return books[:cut], books[cut:]


def summarize_stability(scores: list[PolicyScore], top: int = 8) -> dict[str, float]:
    """看前几名的参数是否集中在同一片区域。

    Args:
        scores: 按得分降序的评估结果。
        top: 取前多少名。

    Returns:
        含 ``spread_income_best``（最优的价差收入）、``score_gap``（第一与第
        十的差距）、``intercept_median`` 等。
    """
    if not scores:
        return {}
    head = scores[:top]
    intercepts = np.array([row.policy.delta_intercept for row in head])
    slopes = np.array([row.policy.delta_slope for row in head])
    min_spreads = np.array([row.policy.min_spread for row in head])
    return {
        "score_best": float(scores[0].score),
        "score_median_top": float(np.median([row.score for row in head])),
        "intercept_median": float(np.median(intercepts)),
        "slope_median": float(np.median(slopes)),
        "min_spread_median": float(np.median(min_spreads)),
        "intercept_spread": float(intercepts.max() - intercepts.min()),
    }

@dataclass
class LambdaCalibration:
    """λ 的两层标定结果。

    Attributes:
        symbol: 标的代码。
        unit_value: 一手市值（元）。
        daily_vol: 日收益标准差。
        vol_per_lot: 每手日波动（元）。
        lambda_funding: 资金成本项（元/手/天）。
        lambda_risk: 风险溢价项（元/手/天）。
        lam: 合计 λ。
        capacity_lots: 按回撤预算算出的持仓容量（手）。
        realized_lots: 实际日均持仓（手）。
        market_income: 做市净收入（元），Σ(capture+markout)×量 − 费。
        inventory_days: 持仓占用（手·天）。
        feasible_upper: λ 的可行上界 = 做市净收入 ÷ 持仓占用。
        ratio: ``feasible_upper / lam``，大于 3 可做。
    """

    symbol: str
    unit_value: float
    daily_vol: float
    vol_per_lot: float
    lambda_funding: float
    lambda_risk: float
    lam: float
    capacity_lots: float
    realized_lots: float
    market_income: float
    inventory_days: float
    feasible_upper: float
    ratio: float

    def verdict(self) -> str:
        """按比值给出结论。"""
        if self.ratio >= 3.0:
            return "可以做（安全边际充足）"
        if self.ratio >= 1.0:
            return "勉强（需要严格控制库存）"
        return "不做（做市收入盖不住持仓成本）"

    def as_row(self) -> dict[str, object]:
        """转成可写 CSV 的一行。"""
        return {
            "symbol": self.symbol,
            "unit_value": self.unit_value,
            "daily_vol": self.daily_vol,
            "vol_per_lot": self.vol_per_lot,
            "lambda_funding": self.lambda_funding,
            "lambda_risk": self.lambda_risk,
            "lambda": self.lam,
            "capacity_lots": self.capacity_lots,
            "realized_lots": self.realized_lots,
            "market_income": self.market_income,
            "inventory_days": self.inventory_days,
            "feasible_upper": self.feasible_upper,
            "ratio": self.ratio,
            "verdict": self.verdict(),
        }


def market_income(
    result: backtest_l1.BacktestResult, spec: InstrumentSpec, horizon: int = 20
) -> float:
    """做市净收入：``Σ (capture + markout)×量×每手价值 − 费``。

    清仓单是 taker，不计入做市收入。

    Args:
        result: 回测结果。
        spec: 标的静态口径。
        horizon: markout 观察窗，取结果里已有的那个。

    Returns:
        金额（元）。
    """
    total = 0.0
    for trade in result.trades:
        if trade.tier == "flatten":
            continue
        total += (
            (trade.capture_ticks + trade.markout.get(horizon, 0.0))
            * trade.lots
            * spec.lot
            * spec.tick
            - trade.fee
        )
    return float(total)


def calibrate_lambda(
    spec: InstrumentSpec,
    books: list[DayBook],
    result: backtest_l1.BacktestResult,
    capital: float = 1_000_000.0,
    funding_rate: float = 0.05,
    target_sharpe: float = 1.5,
    budget_pct: float = 0.002,
) -> LambdaCalibration:
    """按"资金成本 + 风险溢价"标定 λ，并做可行上界检验。

    ``λ_funding = 单手市值 × 资金成本率 / 250``；
    ``λ_risk = (目标夏普 / √250) × 每手日波动``；
    可行上界是"做市净收入 ÷ 持仓占用"，比值大于 3 才算有安全边际。

    Args:
        spec: 标的静态口径。
        books: 交易日。
        result: 已经跑出来的回测结果。
        capital: 本金（元），用于算持仓容量。
        funding_rate: 年化资金成本率。
        target_sharpe: 要求库存风险达到的夏普。
        budget_pct: 库存波动占本金的上限。

    Returns:
        ``LambdaCalibration``。
    """
    if not books:
        raise ValueError("没有交易日")
    closes = np.array([float(book.mid[-1]) for book in books], dtype=float)
    opens = np.array([float(book.mid[0]) for book in books], dtype=float)
    returns = closes / opens - 1.0
    daily_vol = float(np.std(returns, ddof=1)) if len(returns) > 1 else 0.0
    price = float(books[-1].mid[-1])
    unit_value = price * spec.lot
    vol_per_lot = unit_value * daily_vol
    lambda_funding = unit_value * funding_rate / 250.0
    lambda_risk = target_sharpe / np.sqrt(250.0) * vol_per_lot
    lam = float(lambda_funding + lambda_risk)
    capacity = capital * budget_pct / max(vol_per_lot, 1e-9)
    income = market_income(result, spec)
    days = inventory_cost(result.position, books, 1.0)
    upper = income / days if days > 0 else 0.0
    realized = float(np.mean(np.abs(result.position))) if len(result.position) else 0.0
    return LambdaCalibration(
        symbol=spec.symbol,
        unit_value=float(unit_value),
        daily_vol=float(daily_vol),
        vol_per_lot=float(vol_per_lot),
        lambda_funding=float(lambda_funding),
        lambda_risk=float(lambda_risk),
        lam=lam,
        capacity_lots=float(capacity),
        realized_lots=realized,
        market_income=float(income),
        inventory_days=float(days),
        feasible_upper=float(upper),
        ratio=float(upper / lam) if lam > 0 else 0.0,
    )

def calibrate_symbol(
    symbol: str,
    books: list[DayBook],
    spec: InstrumentSpec,
    capital: float = 1_000_000.0,
    objective: str = "spread",
) -> dict[str, object]:
    """端到端标定一个新品种：质检 → 成交模型 → 信号 → 报价参数 → λ。

    网格只取三档截距（中位价差 × 0.5/1.5/3）与两档斜率、两档门槛，共 12 组，
    目的是给出一组能直接用的初值，而不是在几十天数据上精调——样本越少，
    网格越应该粗。

    Args:
        symbol: 证券代码。
        books: 已读入的交易日。
        spec: 静态口径。
        capital: 本金（元），用于 λ 与容量。
        objective: 网格的目标函数，见 ``fit_quote_policy``。

    Returns:
        可直接序列化成 JSON 的字典。
    """
    if not books:
        raise ValueError("没有可用的交易日")
    inside = [float(book_quality(book)["inside_share"]) for book in books]
    fill_model = fill_prob.fit_fill_model(books)
    signal_model = signals.fit_ridge(books)
    median_spread = float(np.median(np.concatenate([book.spread_ticks for book in books])))
    alpha = float(queue_alpha(books)["alpha"])
    beta = float(trend_beta(books, horizons=(20,))[0]["beta"])
    base = ASConfig.from_spec(
        spec,
        price=float(books[0].mid[0]),
        median_spread_ticks=median_spread,
        max_delta_frac=2.0,
        trend_beta=beta,
    )
    backtest_config = backtest_l1.BacktestConfig(
        initial_lots=min(base.max_lots / 2.0, 200.0),
        maker_fee=spec.fee_rate,
        taker_fee=spec.fee_rate,
        queue_alpha=alpha,
    )
    intercepts = tuple(
        max(0.5, round(median_spread * scale, 1)) for scale in (0.5, 1.5, 3.0)
    )
    scores = fit_quote_policy(
        books,
        spec,
        fill_model,
        signal_model,
        base,
        backtest_config,
        intercepts=intercepts,
        slopes=(0.0, 1.0),
        min_spreads=(0.0, round(median_spread, 1)),
        objective=objective,
    )
    best = scores[0]
    config = best.policy.config(base)
    quoter = ASQuoter(config, fill_model, signal_model, tick=spec.tick)
    result = backtest_l1.Backtester(
        quoter, fill_model, backtest_config, tick=spec.tick, lot_size=spec.lot
    ).run(books, label=best.policy.label())
    cal = calibrate_lambda(spec, books, result, capital=capital)
    buckets = {
        label: {
            "kappa": float(fit.kappa),
            "a": float(fit.a),
            "samples": int(fit.samples),
            "pseudo_r2": float(fit.r2),
        }
        for label, fit in fill_model.fits.items()
    }
    return {
        "symbol": symbol,
        "spec": {
            "tick": spec.tick,
            "lot": spec.lot,
            "fee_rate": spec.fee_rate,
            "t_plus_one": spec.t_plus_one,
            "order_value": spec.order_value,
            "max_position_value": spec.max_position_value,
        },
        "data": {
            "days": len(books),
            "snapshots": int(sum(book.n for book in books)),
            "inside_spread_share": float(np.mean(inside)),
            "median_spread_ticks": median_spread,
        },
        "fill_model": {
            "brier": float(fill_model.brier),
            "horizon": int(fill_model.horizon),
            "buckets": buckets,
        },
        "signal": {
            "test_ic": float(signal_model.test_ic),
            "test_r2": float(signal_model.test_r2),
            "test_hit": float(signal_model.test_hit),
        },
        "calibrated": {
            "queue_alpha": alpha,
            "trend_beta": beta,
            "delta_intercept": best.policy.delta_intercept,
            "delta_slope": best.policy.delta_slope,
            "min_spread": best.policy.min_spread,
        },
        "economics": {
            "market_income": cal.market_income,
            "inventory_days": cal.inventory_days,
            "feasible_upper": cal.feasible_upper,
            "lambda": cal.lam,
            "ratio": cal.ratio,
            "verdict": cal.verdict(),
            "capacity_lots": cal.capacity_lots,
        },
        "backtest": {
            "pnl": result.total_pnl,
            "fills": result.fills,
            "edge": result.edge_mean,
            "mean_abs_position": result.mean_abs_position,
        },
    }
