"""定价层：AS/ASQ 报价引擎，全部以 tick 为单位计算。

模型本体是 Avellaneda-Stoikov：中间价带漂移的布朗运动，效用 CARA，最优
半价差

    δ = ½γσ²τ + (1/γ)·ln(1 + γ/κ)

其中第一项是库存风险补偿，第二项是订单流垄断定价（γ→0 时退化成 1/κ，
即“流动性的倒数”）。库存不进 δ，只进保留价：

    r = m + μτ − qγσ²τ

即多头时整条报价带下移、空头时上移，这是 AS 唯一的库存控制手段。

工程上有三处必须落到 tick 上，否则参数没法解释、也没法跨标的复用：

1. 用 ``G = γσ²τ``（每持一手库存，报价中心偏移几个 tick）替代 γ。γ 的量纲
   是 1/钱，直接猜没有意义；G 是业务量，可以按“满仓时偏半个价差”倒推。
2. σ²τ 用最近 ``horizon`` 期的已实现方差之和，不用年化波动率乘天数。
3. κ 从成交概率层取；估计不稳时回落到 ``1/平均半价差``。

另外三条补丁（对应讨论稿 1.5）：库存硬约束只报减仓方向、趋势项用朴素
动量、取整后强制不穿价。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from qmtmm.l1.data import DayBook, InstrumentSpec
from qmtmm.l1.data import microprice_from_levels
from qmtmm.l1.fill_prob import FillModel
from qmtmm.l1.signals import RidgeSignal


# 连续竞价结束时刻（当日秒数，14:57），尾盘减仓窗口以此为锚
EOD_SECONDS = 14 * 3600 + 57 * 60


@dataclass
class ASConfig:
    """AS 报价参数。

    Attributes:
        order_lots: 单笔报单量（手）。
        max_lots: 持仓上限（手）。
        horizon: σ²τ 的窗口（快照数）。
        g_ticks_per_lot: 显式指定 G（tick/手），0 表示按 ``ira / target_lots`` 自动算。
        target_lots: 目标持仓（手）。G 锚在这个仓位附近——"持仓到 target_lots
            时报价中心偏半个价差"，而不是锚在 ``max_lots`` 上。锚在 max_lots
            会让上限放大后 G 被稀释到接近零，库存控制形同虚设。
        ira: 库存风险厌恶（0~1），对应书里的 IRA 系数。1 表示按 target_lots
            全额偏移，0 表示完全不偏（退化成对称网格）。
        kappa_ticks: κ，单位 1/tick；``None`` 表示按价差桶从成交模型取。
        signal_alpha: 信号进保留价的权重，默认 1.0。信号本身已经是"未来
            horizon 期的中价变动（tick）"，所以 1.0 的意思是"预测涨多少
            tick，报价中心就抬多少"，不再打折。原默认 0.2 是照讨论稿的
            "0.1~0.3 比较稳"拍的，实测严重偏保守：三个 ETF 上把 alpha 从
            0.2 提到 1.0，PnL 提升 154%~170%、IR 从 8.7~9.4 升到 17.0~17.7、
            日胜率从 75% 升到 83%~95%，而最大单日亏损没有变大。
        trend_beta: 朴素动量进保留价的权重（tick 偏移 / tick 动量）。实测
            回归斜率只有 -0.06~+0.01，默认 0 等于关掉趋势项；要开就用
            ``params.trend_beta`` 的标定值，不要手填 0.5。
        max_signal_ticks: 信号偏移的上限（tick）。
        min_delta_ticks: 半价差下限（tick）。实测转债贴盘口那一档的净边际最差
            （δ=0.5 时 -2.9 tick），把地板抬到 10~15 tick 能显著改善单笔质量。
        max_delta_frac: 半价差上限 = 该系数 × 市场半价差。
        delta_slope: 半价差随市场价差的斜率，``lower = min_delta_ticks +
            delta_slope × spread``。0 表示固定地板；1 表示永远退满一个价差。
        max_participation: 单笔不超过对手档可见挂量的比例，0 表示不限制。
            放大规模时这一项必须打开：回测的 ρ 抽样只判断"成不成交"，
            不限制"能成交多少"，单笔报到买一量的十几倍时会严重高估。
        min_spread_to_quote: 只在该价差（tick）以上报价，0 表示不筛选。
            转债宽价差时段的净边际明显好于窄价差时段，窄价差时段占一半以上
            的样本却贡献了大部分亏损。
        inventory_gate: 是否启用库存硬约束（到顶只报减仓方向）。
        allow_improve: 是否允许报进价差内部（改进价）。
        t_plus_one: 是否 T+1；为真时当日买入不可卖。
        maker_fee: 单边费率，按成交金额。
    """

    order_lots: float = 2.0
    max_lots: float = 500.0
    horizon: int = 5
    g_ticks_per_lot: float = 0.0
    target_lots: float = 200.0
    ira: float = 1.0
    eta: float = 0.0
    kappa_ticks: float | None = None
    signal_alpha: float = 1.0
    trend_beta: float = 0.0
    max_signal_ticks: float = 2.0
    min_delta_ticks: float = 0.5
    delta_slope: float = 0.0
    max_delta_frac: float = 1.0
    # 默认 30%：单笔不超过对手档可见挂量的三成。不设的话，放大规模时回测会
    # 让 211 手的单子"吃下"只有 52 手的买一，把年化从 23% 夸大到 125%。
    max_participation: float = 0.3
    min_spread_to_quote: float = 0.0
    inventory_gate: bool = True
    allow_improve: bool = True
    # 尾盘只减仓：收盘前 N 分钟起不再向增加持仓的方向报价，默认 0 关闭
    eod_reduce_minutes: float = 0.0
    # 窗口内加仓方向的挂单量乘数：0=完全停，0.5=减半，1=不限制
    eod_bid_scale: float = 0.0
    # 窗口起点的加仓系数；None 表示与 eod_bid_scale 相同（即固定不变）。
    # 给定后按剩余时间线性插值：进入窗口时为 eod_scale_start，收盘时降到 eod_bid_scale。
    eod_scale_start: float | None = None
    t_plus_one: bool = False
    maker_fee: float = 0.0001

    # ---- 中间价锚 ----
    # "mid" 用 BBO 算术平均；"micro" 用多档挂量加权锚（microprice）。
    # mid 是阶梯函数，只在最优档被清空时才动；盘口压力变化时它不动，
    # AS 会误判成低波动而收窄价差，这是窄价差品种最危险的失效模式。
    anchor_mode: str = "mid"

    # ---- stale mid 防线 ----
    # 中价连续 stale_beats 拍不变、但订单流显著偏向一侧时，把价差放大
    # stale_widen 倍。防的是“价位叠加、mid 卡住、实际压力在积累”。
    stale_guard: bool = False
    stale_beats: int = 2
    stale_ofi_z: float = 2.0
    stale_widen: float = 1.5

    @classmethod
    def from_spec(
        cls,
        spec: InstrumentSpec,
        price: float,
        order_value: float | None = None,
        max_position_value: float | None = None,
        median_spread_ticks: float = 1.0,
        **overrides: float | bool,
    ) -> ASConfig:
        """按标的静态口径和当前价格推算手数。

        默认把 G 标成“满仓时报价中心偏半个价差”：ETF 价差 1 tick 时约
        0.5 tick，转债价差 8 tick 时约 4 tick。用固定的半个 tick 会让宽价差
        品种完全失去库存控制，仓位一路顶到上限。

        Args:
            spec: 标的静态口径。
            price: 参考价格，用于把金额折算成手数。
            order_value: 单笔金额上限，``None`` 用 spec 的默认值。
            max_position_value: 持仓金额上限，``None`` 用 spec 的默认值。
            median_spread_ticks: 该标的的价差中位数（tick），用于标定 G。
            **overrides: 其余字段覆盖。

        Returns:
            报价参数。
        """
        unit_value = max(price * spec.lot, 1e-6)
        order_lots = max(1.0, math.floor((order_value or spec.order_value) / unit_value))
        max_lots = max(order_lots, math.floor((max_position_value or spec.max_position_value) / unit_value))
        config = cls(
            order_lots=order_lots,
            max_lots=max_lots,
            t_plus_one=spec.t_plus_one,
            maker_fee=spec.fee_rate,
            # G 由 ira / target_lots 自动算（见 ASQuoter.g_value），这里不再写死
        )
        for key, value in overrides.items():
            setattr(config, key, value)
        return config


@dataclass
class Quote:
    """一次双边报价及其分解。

    Attributes:
        bid_price: 买价，``None`` 表示不报。
        ask_price: 卖价，``None`` 表示不报。
        bid_lots: 买量（手）。
        ask_lots: 卖量（手）。
        reservation: 保留价（元）。
        half_spread: 最优半价差（tick）。
        risk_component: δ 的风险补偿项（tick）。
        flow_component: δ 的订单流项（tick）。
        sigma_ticks: 窗口波动（tick）。
        gamma: 由 G 反解出的风险厌恶系数。
        signal_ticks: 信号偏移（tick）。
        inventory_ticks: 库存偏移（tick）。
        clipped: 半价差是否被市场价差上限截断。
    """

    bid_price: float | None
    ask_price: float | None
    bid_lots: float
    ask_lots: float
    reservation: float
    half_spread: float
    risk_component: float
    flow_component: float
    sigma_ticks: float
    gamma: float
    signal_ticks: float
    inventory_ticks: float
    clipped: bool = False

    @property
    def active(self) -> bool:
        """是否至少有一边报价。"""
        return self.bid_price is not None or self.ask_price is not None


class ASQuoter:
    """AS/ASQ 报价器。"""

    def __init__(
        self,
        config: ASConfig,
        fill_model: FillModel,
        signal_model: RidgeSignal | None = None,
        tick: float = 0.001,
    ) -> None:
        """初始化报价器。

        Args:
            config: 报价参数。
            fill_model: 成交概率模型，用于取 κ。
            signal_model: 信号模型，用于保留价的 μτ 项；``None`` 表示不用信号。
            tick: 最小变动价位。
        """
        self.config = config
        self.fill_model = fill_model
        self.signal_model = signal_model
        self.tick = tick
        self._signal_cache: dict[tuple[int, int], np.ndarray] = {}

    def g_value(self) -> float:
        """当前的 G（tick/手）。

        显式给了 ``g_ticks_per_lot`` 就直接用；否则按"持仓到 target_lots 时
        报价中心偏半个价差 × ira"计算。锚在 target_lots 而不是 max_lots，
        这样把持仓上限放大十倍时，库存控制强度不会跟着稀释十倍。
        """
        if self.config.g_ticks_per_lot > 0:
            return self.config.g_ticks_per_lot
        return 0.5 * self.config.ira / max(self.config.target_lots, 1.0)

    def kappa(self, spread_ticks: float) -> float:
        """取当前价差桶的 κ，缺失时回落到 ``1/半价差``。"""
        if self.config.kappa_ticks is not None:
            return max(self.config.kappa_ticks, 1e-4)
        fit = self.fill_model.fit_for(spread_ticks)
        return max(fit.kappa, 1e-4)

    def sigma_ticks(self, book: DayBook, index: int) -> float:
        """窗口波动，单位 tick。"""
        sigma2 = float(book.sigma2_tau[index])
        price = float(book.mid[index])
        return max(math.sqrt(max(sigma2, 0.0)) * price / self.tick, 1e-6)

    def signal_series(self, book: DayBook) -> np.ndarray:
        """整段快照的信号预测，按 book 缓存，避免逐点重复计算。"""
        if self.signal_model is None:
            return np.zeros(book.n)
        key = (id(book), book.n)
        if key not in self._signal_cache:
            self._signal_cache.clear()
            self._signal_cache[key] = self.signal_model.predict_series(book)
        return self._signal_cache[key]

    def _micro_anchor(self, book: DayBook, index: int) -> float | None:
        """用当前快照的多档挂量算锚；档位不足或数值异常时返回 ``None``。

        单档数据下等价于 ``mid + (bv-av)/(bv+av) · h``：买盘厚则锚上移，
        方向与盘口压力一致。
        """
        if book.bid_px is None or book.bid_px.shape[0] < 1:
            return None
        try:
            value = microprice_from_levels(
                book.bid_px[:, index:index + 1],
                book.ask_px[:, index:index + 1],
                book.bid_sz[:, index:index + 1],
                book.ask_sz[:, index:index + 1],
            )[0]
        except (ValueError, IndexError):
            return None
        return float(value) if math.isfinite(value) and value > 0 else None

    def _ofi(self, book: DayBook, index: int) -> float:
        """单拍订单流不平衡：买盘增量减卖盘增量（含撤单）。"""
        if index <= 0:
            return 0.0
        pb, pa = float(book.bid[index]), float(book.ask[index])
        pbm, pam = float(book.bid[index - 1]), float(book.ask[index - 1])
        vb, va = float(book.bid_vol[index]), float(book.ask_vol[index])
        vbm, vam = float(book.bid_vol[index - 1]), float(book.ask_vol[index - 1])
        edge = 0.0
        if pb >= pbm:
            edge += vb
        if pb <= pbm:
            edge -= vbm
        if pa <= pam:
            edge -= va
        if pa >= pam:
            edge += vam
        return edge

    def _stale_pressure(self, book: DayBook, index: int) -> bool:
        """中价粘住但订单流异常：压力在积累，不该按低波动报价。

        注意用的是 BBO 中价 ``book.mid``，不是锚——锚本身是连续的，
        不会"卡住"，能卡住的只有阶梯式中价。
        """
        beats = int(self.config.stale_beats)
        if beats < 1 or index < beats + 2:
            return False
        ticks = np.rint(book.mid[index - beats:index + 1] / self.tick)
        if len(set(ticks.tolist())) > 1:
            return False
        recent = sum(self._ofi(book, j) for j in range(index - beats + 1, index + 1))
        lo = max(1, index - 60)
        samples = np.array([self._ofi(book, j) for j in range(lo, index + 1)])
        sigma = float(samples.std())
        if sigma <= 0:
            return False
        return abs(recent) > self.config.stale_ofi_z * sigma * math.sqrt(beats)

    def half_spread(
        self, sigma: float, spread_ticks: float
    ) -> tuple[float, float, float, float, bool]:
        """算最优半价差并分解成风险项与订单流项。

        Args:
            sigma: 窗口波动（tick）。
            spread_ticks: 当前价差（tick）。

        Returns:
            ``(half_spread, risk_component, flow_component, gamma, clipped)``，
            价差项单位 tick，γ 单位 1/(tick·手)。
        """
        g = self.g_value()
        kappa = self.kappa(spread_ticks)
        sigma2 = max(sigma * sigma, 1e-12)
        if g <= 0:
            risk = 0.0
            flow = 1.0 / kappa
            gamma = 0.0
        else:
            risk = 0.5 * g
            # (1/γ)·ln(1+γ/κ)，用 x=γ/κ 的稳定写法，γ→0 时退化成 1/κ
            x = g / (sigma2 * kappa)
            flow = (1.0 / kappa) * (math.log1p(x) / x if x > 1e-12 else 1.0)
            gamma = g / sigma2
        half = risk + flow
        lower = self.config.min_delta_ticks + self.config.delta_slope * max(
            spread_ticks, 0.0
        )
        upper = max(lower, self.config.max_delta_frac * max(spread_ticks, 1.0) / 2.0)
        clipped = half > upper or half < lower
        return float(min(max(half, lower), upper)), risk, flow, gamma, clipped

    def quote(
        self,
        book: DayBook,
        index: int,
        position_lots: float,
        sellable_lots: float | None = None,
        signal_ticks: float | None = None,
    ) -> Quote:
        """在给定快照上生成双边报价。

        Args:
            book: 单日快照。
            index: 快照下标。
            position_lots: 当前持仓（手，正为多）。
            sellable_lots: 可卖数量（T+1 约束）；``None`` 表示等于持仓。
            signal_ticks: 信号给出的预期中价变动（tick）；``None`` 时用模型
                预测当前点。

        Returns:
            报价与各项分解。
        """
        config = self.config
        tick = self.tick
        mid = float(book.mid[index])
        if config.anchor_mode == "micro":
            anchor = self._micro_anchor(book, index)
            if anchor is not None:
                mid = anchor
        spread = float(book.spread_ticks[index])
        if config.min_spread_to_quote > 0 and spread < config.min_spread_to_quote:
            # 窄价差时段不报价：capture 收不回手续费，且逆向选择最重
            return Quote(
                bid_price=None,
                ask_price=None,
                bid_lots=0.0,
                ask_lots=0.0,
                reservation=mid,
                half_spread=0.0,
                risk_component=0.0,
                flow_component=0.0,
                sigma_ticks=self.sigma_ticks(book, index),
                gamma=0.0,
                signal_ticks=0.0,
                inventory_ticks=0.0,
                clipped=False,
            )
        sigma = self.sigma_ticks(book, index)
        half, risk, flow, gamma, clipped = self.half_spread(sigma, spread)
        if config.stale_guard and self._stale_pressure(book, index):
            # 中价卡住但订单流压向一边：按“低波动”报价会被单向扫穿，
            # 先把价差放宽，等锚真正动了再恢复。
            half *= config.stale_widen
            clipped = True

        if signal_ticks is None and self.signal_model is not None:
            signal_ticks = float(self.signal_series(book)[index])
        raw_signal = 0.0 if signal_ticks is None else float(signal_ticks)
        raw_signal = float(np.clip(raw_signal, -config.max_signal_ticks, config.max_signal_ticks))
        momentum = float(book.mu_ticks[index]) if config.trend_beta else 0.0
        mu = config.signal_alpha * raw_signal + config.trend_beta * momentum
        mu = float(np.clip(mu, -config.max_signal_ticks, config.max_signal_ticks))

        inventory_ticks = -self.g_value() * position_lots
        mid_ticks = mid / tick
        reservation_ticks = mid_ticks + mu + inventory_ticks
        reservation = reservation_ticks * tick

        bid_ticks = math.floor(reservation_ticks - half)
        ask_ticks = math.ceil(reservation_ticks + half)
        best_bid_ticks = round(float(book.bid[index]) / tick)
        best_ask_ticks = round(float(book.ask[index]) / tick)

        # 不穿价：买单不高于卖一减一档，卖单不低于买一加一档
        bid_ticks = min(bid_ticks, best_ask_ticks - 1)
        ask_ticks = max(ask_ticks, best_bid_ticks + 1)
        if not config.allow_improve:
            bid_ticks = min(bid_ticks, best_bid_ticks)
            ask_ticks = max(ask_ticks, best_ask_ticks)
        if bid_ticks >= ask_ticks:
            bid_ticks = ask_ticks - 1

        sellable = position_lots if sellable_lots is None else sellable_lots
        bid_lots = config.order_lots
        ask_lots = config.order_lots
        if config.max_participation > 0:
            # 单笔不能超过对手档可见量的一定比例，否则就是"一个人吃掉整档"。
            # book.bid_vol / ask_vol 的单位已经是"手"（xtdata 的 bidVol/askVol），
            # 不能再除 lot —— 除一次就把盘口缩了 100 倍，单笔反而变成受下单额约束。
            bid_lots = min(bid_lots, float(book.bid_vol[index]) * config.max_participation)
            ask_lots = min(ask_lots, float(book.ask_vol[index]) * config.max_participation)
        if config.inventory_gate:
            if position_lots >= config.max_lots:
                bid_lots = 0.0
            if position_lots <= -config.max_lots:
                ask_lots = 0.0
        if config.eod_reduce_minutes > 0:
            # 尾盘不再建仓：收盘前 N 分钟起，只报减仓方向的一侧。
            # 与 regime 不同，这里不看行情、只看时间，不会误判，也不会提前离场。
            cutoff = EOD_SECONDS - config.eod_reduce_minutes * 60.0
            tod_now = float(book.tod[index])
            if tod_now >= cutoff:
                span = max(config.eod_reduce_minutes * 60.0, 1.0)
                progress = min(max((EOD_SECONDS - tod_now) / span, 0.0), 1.0)
                start = (config.eod_bid_scale
                         if config.eod_scale_start is None else config.eod_scale_start)
                scale = config.eod_bid_scale + (start - config.eod_bid_scale) * progress
                if position_lots > 0:
                    bid_lots = bid_lots * scale
                    if bid_lots < 1.0:
                        bid_lots = 0.0
                elif position_lots < 0:
                    ask_lots = ask_lots * scale
                    if ask_lots < 1.0:
                        ask_lots = 0.0

        if config.eta > 0 and config.max_lots > 0:
            # 书里的 η：不利于回目标库存的那一侧，挂单量按库存比例指数衰减。
            # 比"到顶才停"平滑——仓位越重，加仓方向的单子越小。
            ratio = position_lots / config.max_lots
            if ratio > 0:
                bid_lots *= math.exp(-config.eta * ratio)
            elif ratio < 0:
                ask_lots *= math.exp(config.eta * ratio)
            bid_lots = bid_lots if bid_lots >= 1.0 else 0.0
            ask_lots = ask_lots if ask_lots >= 1.0 else 0.0
        if config.eta > 0 and config.max_lots > 0:
            # 书里的 η：不利于回目标库存的那一侧，挂单量按库存比例指数衰减。
            # 比"到顶才停"平滑——仓位越重，加仓方向的单子越小。
            ratio = position_lots / config.max_lots
            if ratio > 0:
                bid_lots *= math.exp(-config.eta * ratio)
            elif ratio < 0:
                ask_lots *= math.exp(config.eta * ratio)
            bid_lots = bid_lots if bid_lots >= 1.0 else 0.0
            ask_lots = ask_lots if ask_lots >= 1.0 else 0.0
        # 可卖量不足一笔时按可卖量缩量报，而不是直接不报：原来用名义单笔
        # （config.order_lots）做比较，会把"持仓 50 手、单笔 51 手"误判成
        # 无货可卖，实盘上等于无法减仓。缩量到不足 1 手才停报。
        ask_lots = min(ask_lots, float(sellable)) if sellable > 0 else 0.0
        if ask_lots < 1.0:
            ask_lots = 0.0

        return Quote(
            bid_price=bid_ticks * tick if bid_lots > 0 else None,
            ask_price=ask_ticks * tick if ask_lots > 0 else None,
            bid_lots=bid_lots,
            ask_lots=ask_lots,
            reservation=reservation,
            half_spread=half,
            risk_component=risk,
            flow_component=flow,
            sigma_ticks=sigma,
            gamma=gamma,
            signal_ticks=mu,
            inventory_ticks=inventory_ticks,
            clipped=clipped,
        )


def calibrate_g(max_offset_ticks: float, max_lots: float) -> float:
    """按“满仓时报价中心偏多少 tick”反推 G。

    Args:
        max_offset_ticks: 满仓时的偏移目标（tick），常用 0.5~1。
        max_lots: 持仓上限（手）。

    Returns:
        G，单位 tick/手。
    """
    if max_lots <= 0:
        return 0.0
    return float(max_offset_ticks / max_lots)


def gamma_from_g(g_ticks_per_lot: float, sigma_ticks: float) -> float:
    """由 G 反解 γ（1/(tick·手)）。"""
    sigma2 = max(sigma_ticks * sigma_ticks, 1e-12)
    return float(g_ticks_per_lot / sigma2)


def kappa_from_spread(spread_ticks: float) -> float:
    """κ 的兜底估计：市场长期停在这个价差，说明 1/κ ≈ 半价差。"""
    return float(2.0 / max(spread_ticks, 1.0))
