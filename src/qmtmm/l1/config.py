"""策略参数的唯一入口：所有可调项集中在这里，不再散落在脚本里。

设计原则：

- **一个标的、一套参数、一份配置**。``StrategyConfig`` 可以被 YAML、JSON、
  命令行或代码构造，最终都归一到同一个 dataclass。
- **拟合项留空表示"用数据算"**。``trend_beta``、``queue_alpha``、
  ``maker_fee`` 默认是 ``None``，由 :class:`qmtmm.l1.strategy.MarketMaker`
  在标定时填入；显式赋值则覆盖，方便做敏感性分析。
- **不引入额外依赖**。只支持 dict 与 JSON，YAML 交给调用方自己转。
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

from qmtmm.l1.as_l1 import ASConfig
from qmtmm.l1.backtest_l1 import BacktestConfig
from qmtmm.l1.data import InstrumentSpec


@dataclass(frozen=True)
class StrategyConfig:
    """做市策略的完整参数。

    Attributes:
        struct_days: 结构性参数（κ/A、α）的标定窗口，单位交易日。24 小时行情
            约等于 6 个交易日（每天 4 小时），取 6 即"只用过去 24 小时"。
        short_days: 短期参数（信号系数、β）的标定窗口。信号随行情漂，比结构性
            参数更短；窗口相同也无妨，只是牺牲一点时效性。
        horizon: 预测窗口（快照数），同时是 σ²τ 的已实现方差窗口。
        ridge: 岭系数（标准化尺度）。
        ira: 库存风险厌恶，0~1。1 表示持仓到 ``target_lots`` 时报价中心偏半个
            价差；0 表示完全不偏（退化成对称网格）。
        target_lots: G 的锚点仓位。G = 0.5 × ira / target_lots，锚在目标仓位而
            不是持仓上限——锚在上限会让上限放大后库存控制被稀释到接近零。
        eta: 加仓方向挂单量的指数衰减系数，0 表示不衰减。
        max_delta_frac: 半价差上限 = 该系数 × 市场半价差。
        min_delta_ticks: 半价差地板（tick）。
        delta_slope: 半价差随市场价差的斜率，``地板 = min_delta_ticks +
            delta_slope × spread``。
        max_participation: 单笔不超过对手档可见挂量的比例。放大规模时必须保留，
            否则回测会让大单"吃下"整个买一，严重高估。
        min_spread_to_quote: 只在该价差（tick）以上报价，0 表示不筛选。
        signal_alpha: 信号进保留价的权重。信号输出已是"未来 horizon 期的中价
            变动（tick）"，1.0 表示不打折。
        trend_beta: 动量项权重。``None`` 表示用标定值（实测 -0.06~+0.01，
            基本等于关掉）。
        max_signal_ticks: 信号项偏移上限（tick），防止极端预测把报价推到盘外。
        allow_improve: 是否允许报进价差内部。
        inventory_gate: 是否启用库存硬约束（到顶只报减仓方向）。
        initial_lots: 日初持仓（手）。默认 0，即每日空仓开始。
        hold_snapshots: 多层挂单的最长存活快照数；单层报价由目标价变化触发撤单。
        reprice_ticks: 目标价变化至少多少个 tick 才撤单重报，默认 2。0 表示
            价格一动就重报。
        flat_at_close: 是否尾盘清仓。隔夜跳空是做市回测里最大的单笔亏损来源。
        flatten_minutes: 提前多少分钟开始分批清仓，0 表示最后一拍一次清完。
        rho_scale: 成交折损率的全局缩放，用于敏感性分析。
        queue_alpha: 排队插队系数。``None`` 表示用标定值（实测 0.6~0.9）。
        maker_fee: 被动成交费率。``None`` 表示用标的静态口径。
        taker_fee: 主动成交费率。``None`` 表示用标的静态口径。
        order_value: 单笔金额上限（元）。``None`` 表示用标的静态口径。
        max_position_value: 持仓金额上限（元）。``None`` 表示用标的静态口径。
        seed: 随机种子，保证 ρ 抽样可复现。
    """

    # ---- 标定窗口 ----
    struct_days: int = 6
    short_days: int = 6
    horizon: int = 5
    ridge: float = 1.0

    # ---- 报价 ----
    ira: float = 1.0
    target_lots: float = 200.0
    eta: float = 0.0
    max_delta_frac: float = 2.0
    min_delta_ticks: float = 0.5
    delta_slope: float = 0.0
    max_participation: float = 0.3
    min_spread_to_quote: float = 0.0
    signal_alpha: float = 1.0
    trend_beta: float | None = None
    max_signal_ticks: float = 2.0
    allow_improve: bool = True
    inventory_gate: bool = True

    # ---- 回测 / 执行 ----
    initial_lots: float = 0.0
    hold_snapshots: int = 20
    reprice_ticks: int = 2
    flat_at_close: bool = True
    flatten_minutes: float = 0.0
    flatten_passive: bool = False
    max_open_per_side: int = 1
    quote_interval: int = 0
    eod_reduce_minutes: float = 0.0
    eod_bid_scale: float = 0.0
    eod_scale_start: float | None = None

    # ---- 中间价锚与 stale 防线（见 ASConfig 同名项）----
    anchor_mode: str = "mid"
    stale_guard: bool = False
    stale_beats: int = 2
    stale_ofi_z: float = 2.0
    stale_widen: float = 1.5
    rho_scale: float = 1.0
    queue_alpha: float | None = None
    maker_fee: float | None = None
    taker_fee: float | None = None
    order_value: float | None = None
    max_position_value: float | None = None
    seed: int = 13

    def as_config(
        self,
        spec: InstrumentSpec,
        price: float,
        median_spread_ticks: float,
        trend_beta: float | None = None,
    ) -> ASConfig:
        """转成报价引擎的配置。

        Args:
            spec: 标的静态口径。
            price: 构造时刻的参考价，用于把金额折算成手数。
            median_spread_ticks: 价差中位数（tick），用于标定 G 的默认值。
            trend_beta: 覆盖动量权重；``None`` 时用 ``self.trend_beta`` 或 0。

        Returns:
            ``ASConfig``。
        """
        beta = self.trend_beta if trend_beta is None else trend_beta
        config = ASConfig.from_spec(
            spec,
            price=price,
            median_spread_ticks=median_spread_ticks,
            order_value=self.order_value,
            max_position_value=self.max_position_value,
            max_delta_frac=self.max_delta_frac,
            trend_beta=float(beta or 0.0),
        )
        return dataclasses.replace(
            config,
            horizon=self.horizon,
            ira=self.ira,
            target_lots=self.target_lots,
            eta=self.eta,
            min_delta_ticks=self.min_delta_ticks,
            delta_slope=self.delta_slope,
            max_participation=self.max_participation,
            min_spread_to_quote=self.min_spread_to_quote,
            signal_alpha=self.signal_alpha,
            max_signal_ticks=self.max_signal_ticks,
            allow_improve=self.allow_improve,
            inventory_gate=self.inventory_gate,
            eod_reduce_minutes=self.eod_reduce_minutes,
            eod_bid_scale=self.eod_bid_scale,
            eod_scale_start=self.eod_scale_start,
            anchor_mode=self.anchor_mode,
            stale_guard=self.stale_guard,
            stale_beats=self.stale_beats,
            stale_ofi_z=self.stale_ofi_z,
            stale_widen=self.stale_widen,
        )

    def backtest_config(
        self, spec: InstrumentSpec, queue_alpha: float | None = None
    ) -> BacktestConfig:
        """转成回测配置。

        Args:
            spec: 标的静态口径。
            queue_alpha: 覆盖插队系数；``None`` 时用 ``self.queue_alpha`` 或 0.75。

        Returns:
            ``BacktestConfig``。
        """
        alpha = self.queue_alpha if queue_alpha is None else queue_alpha
        return BacktestConfig(
            initial_lots=self.initial_lots,
            hold_snapshots=self.hold_snapshots,
            reprice_ticks=self.reprice_ticks,
            rho_scale=self.rho_scale,
            maker_fee=spec.fee_rate if self.maker_fee is None else self.maker_fee,
            taker_fee=spec.fee_rate if self.taker_fee is None else self.taker_fee,
            queue_alpha=0.75 if alpha is None else float(alpha),
            t_plus_one=spec.t_plus_one,
            flat_at_close=self.flat_at_close,
            flatten_minutes=self.flatten_minutes,
            flatten_passive=self.flatten_passive,
            max_open_per_side=self.max_open_per_side,
            quote_interval=self.quote_interval,
            seed=self.seed,
        )

    def to_dict(self) -> dict[str, Any]:
        """转成可 JSON 序列化的字典。"""
        return {field.name: getattr(self, field.name) for field in fields(self)}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> StrategyConfig:
        """从字典构造，忽略不认识的键（便于配置文件向前兼容）。

        Args:
            payload: 参数字典。

        Returns:
            ``StrategyConfig``。
        """
        known = {field.name for field in fields(cls)}
        return cls(**{key: value for key, value in payload.items() if key in known})

    def to_json(self, path: Path | str) -> None:
        """写入 JSON 文件。"""
        Path(path).write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )

    @classmethod
    def from_json(cls, path: Path | str) -> StrategyConfig:
        """从 JSON 文件读取。"""
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def describe(self) -> dict[str, Any]:
        """返回"哪些是拍出来的、哪些是拟合出来的"，用于报告。"""
        fitted = [
            name
            for name in ("trend_beta", "queue_alpha", "maker_fee", "taker_fee")
            if getattr(self, name) is None
        ]
        return {
            "fitted_from_data": fitted,
            "manual": [name for name in self.to_dict() if name not in fitted],
        }
