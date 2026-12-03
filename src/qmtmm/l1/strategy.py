"""工程化门面：标定 → 报价 → 回测 → 持久化，四步都在一个对象里。

用法::

    from qmtmm.l1 import MarketMaker, StrategyConfig, snapshot_from_book

    # 1. 标定（离线，约 1~2 秒 / 标的）
    mm = MarketMaker.calibrate(spec, books, StrategyConfig(struct_days=6))
    mm.save("models/159981.json")

    # 2. 实盘：每 3 秒喂一个快照，拿报价
    mm = MarketMaker.load("models/159981.json")
    mm.update(snapshot)
    quote = mm.quote(position=120.0, sellable_lots=120.0)
    quote.bid_price, quote.ask_price, quote.bid_lots, quote.ask_lots

    # 3. 回测
    result = mm.backtest(books)

为什么要有这一层：底层五个模块（data / fill_prob / signals / as_l1 / backtest）
各自独立，拼起来需要十来行胶水代码，而且实盘要维护滚动缓冲区、要能存盘读数。
``MarketMaker`` 把这些收在一起，调用方只需要一个对象。
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from qmtmm.l1.as_l1 import ASQuoter, Quote
from qmtmm.l1.backtest_l1 import Backtester, BacktestResult
from qmtmm.l1.config import StrategyConfig
from qmtmm.l1.data import DayBook, InstrumentSpec
from qmtmm.l1.fill_prob import SPREAD_BUCKETS, FillModel, SpreadFit, fit_fill_model
from qmtmm.l1.params import queue_alpha, trend_beta
from qmtmm.l1.signals import RidgeSignal, fit_ridge

__all__ = ["MarketMaker", "Snapshot", "snapshot_from_book"]


@dataclass
class Snapshot:
    """实盘单次行情快照。

    只保留报价需要的字段，多档可选。``tod`` 是当日秒数（北京时间），用于时段
    特征；不给时由 ``ts`` 推算（假设 UTC+8）。

    Attributes:
        ts: epoch 秒。
        bid: 买一价。
        ask: 卖一价。
        bid_vol: 买一挂量（股/张，不是手）。
        ask_vol: 卖一挂量。
        last: 最新成交价。
        cum_vol: 累计成交量（用于算区间成交量）。
        tod: 当日秒数，``None`` 时按 ``ts + 8h`` 推算。
        bid_px: 可选多档买价，从买一往深处排。
        ask_px: 可选多档卖价。
        bid_sz: 可选多档买量。
        ask_sz: 可选多档卖量。
    """

    ts: float
    bid: float
    ask: float
    bid_vol: float
    ask_vol: float
    last: float = 0.0
    cum_vol: float = 0.0
    tod: float | None = None
    bid_px: np.ndarray | None = None
    ask_px: np.ndarray | None = None
    bid_sz: np.ndarray | None = None
    ask_sz: np.ndarray | None = None

    def day_seconds(self) -> float:
        """当日秒数（北京时间）。"""
        if self.tod is not None:
            return float(self.tod)
        return float((self.ts + 8 * 3600) % 86400)


def snapshot_from_book(book: DayBook, index: int = -1) -> Snapshot:
    """从 ``DayBook`` 取一拍，转成 ``Snapshot``（回放/测试用）。

    Args:
        book: 单日快照。
        index: 快照下标，默认最后一拍。

    Returns:
        ``Snapshot``。
    """
    pos = index if index >= 0 else book.n + index
    levels = max(book.levels, 1)
    bid_px = (
        book.bid_px[:, pos].copy()
        if book.bid_px is not None and book.bid_px.shape[0] >= levels
        else None
    )
    ask_px = (
        book.ask_px[:, pos].copy()
        if book.ask_px is not None and book.ask_px.shape[0] >= levels
        else None
    )
    return Snapshot(
        ts=float(book.ts[pos]),
        bid=float(book.bid[pos]),
        ask=float(book.ask[pos]),
        bid_vol=float(book.bid_vol[pos]),
        ask_vol=float(book.ask_vol[pos]),
        last=float(book.last[pos]),
        cum_vol=float(book.cum_vol[pos]),
        tod=float(book.tod[pos]),
        bid_px=bid_px,
        ask_px=ask_px,
        bid_sz=book.bid_sz[:, pos].copy()
        if book.bid_sz is not None and book.bid_sz.shape[0] >= levels
        else None,
        ask_sz=book.ask_sz[:, pos].copy()
        if book.ask_sz is not None and book.ask_sz.shape[0] >= levels
        else None,
    )


@dataclass
class _Buffer:
    """滚动快照缓冲，按需拼成 ``DayBook``。"""

    size: int = 256
    _items: list[Snapshot] = field(default_factory=list)
    _book: DayBook | None = None
    _dirty: bool = True

    def append(self, snapshot: Snapshot) -> None:
        """追加一个快照，超长时丢最早的。"""
        self._items.append(snapshot)
        if len(self._items) > self.size:
            self._items = self._items[-self.size :]
        self._dirty = True

    def clear(self) -> None:
        """清空。"""
        self._items.clear()
        self._book = None
        self._dirty = True

    @property
    def ready(self) -> bool:
        """是否至少有两拍（算不出 dt / 动量时需要）。"""
        return len(self._items) >= 2

    def book(self, spec: InstrumentSpec) -> DayBook:
        """把缓冲区拼成一个 ``DayBook``（缓存到下次 append）。

        Args:
            spec: 标的静态口径。

        Returns:
            ``DayBook``，``n`` 等于缓冲区长度。

        Raises:
            ValueError: 缓冲区不足两拍。
        """
        if not self.ready:
            raise ValueError(f"缓冲不足两拍（当前 {len(self._items)}），无法报价")
        if self._book is not None and not self._dirty:
            return self._book

        items = self._items
        ts = np.array([item.ts for item in items], dtype=float)
        tod = np.array([item.day_seconds() for item in items], dtype=float)
        bid = np.array([item.bid for item in items], dtype=float)
        ask = np.array([item.ask for item in items], dtype=float)
        bid_vol = np.array([item.bid_vol for item in items], dtype=float)
        ask_vol = np.array([item.ask_vol for item in items], dtype=float)
        last = np.array([item.last for item in items], dtype=float)
        cum_vol = np.array([item.cum_vol for item in items], dtype=float)

        interval = np.diff(ts)
        interval = np.concatenate([interval, [interval[-1] if len(interval) else 3.0]])
        volume = np.diff(cum_vol, prepend=cum_vol[0])
        volume = np.where(volume < 0, 0.0, volume)

        levels = max(len(items[-1].bid_px) if items[-1].bid_px is not None else 1, 1)
        if levels > 1:
            bid_px = np.vstack(
                [item.bid_px if item.bid_px is not None else np.full(1, item.bid) for item in items]
            ).T
            ask_px = np.vstack(
                [item.ask_px if item.ask_px is not None else np.full(1, item.ask) for item in items]
            ).T
            bid_sz = np.vstack(
                [
                    item.bid_sz if item.bid_sz is not None else np.full(1, item.bid_vol)
                    for item in items
                ]
            ).T
            ask_sz = np.vstack(
                [
                    item.ask_sz if item.ask_sz is not None else np.full(1, item.ask_vol)
                    for item in items
                ]
            ).T
        else:
            bid_px = ask_px = bid_sz = ask_sz = None

        self._book = DayBook(
            symbol=spec.symbol,
            day="live",
            ts=ts,
            tod=tod,
            bid=bid,
            ask=ask,
            bid_vol=bid_vol,
            ask_vol=ask_vol,
            last=last,
            cum_vol=cum_vol,
            volume=volume,
            dt=interval,
            tick=spec.tick,
            lot=spec.lot,
            bid_px=bid_px,
            ask_px=ask_px,
            bid_sz=bid_sz,
            ask_sz=ask_sz,
        )
        self._dirty = False
        return self._book


class MarketMaker:
    """做市策略门面：一份标定结果 + 一个滚动缓冲。

    Attributes:
        spec: 标的静态口径。
        config: 策略参数。
        fill_model: 成交概率模型。
        signal_model: 信号模型。
        median_spread_ticks: 标定窗口的价差中位数。
        beta: 标定出的动量权重。
        alpha: 标定出的插队系数。
    """

    def __init__(
        self,
        spec: InstrumentSpec,
        config: StrategyConfig,
        fill_model: FillModel,
        signal_model: RidgeSignal,
        median_spread_ticks: float,
        beta: float,
        alpha: float,
        buffer_size: int = 256,
    ) -> None:
        """构造实例；通常不直接用，走 :meth:`calibrate` 或 :meth:`load`。

        Args:
            spec: 标的静态口径。
            config: 策略参数。
            fill_model: 成交概率模型。
            signal_model: 信号模型。
            median_spread_ticks: 标定窗口的价差中位数。
            beta: 动量权重。
            alpha: 插队系数。
            buffer_size: 实盘滚动缓冲的最大快照数。
        """
        self.spec = spec
        self.config = config
        self.fill_model = fill_model
        self.signal_model = signal_model
        self.median_spread_ticks = float(median_spread_ticks)
        self.beta = float(beta)
        self.alpha = float(alpha)
        # 报价器按需构造（手数依赖最新价格），这里不预先建，避免用错价格
        self._quoter: ASQuoter | None = None
        self._quoter_price = float("nan")
        self._buffer = _Buffer(size=buffer_size)

    # ------------------------------------------------------------------ 标定

    @classmethod
    def calibrate(
        cls,
        spec: InstrumentSpec,
        books: list[DayBook],
        config: StrategyConfig | None = None,
    ) -> MarketMaker:
        """用历史交易日标定全部参数。

        结构性参数（κ/A、α）用 ``config.struct_days``，短期参数（信号、β）用
        ``config.short_days``。

        Args:
            spec: 标的静态口径。
            books: 交易日列表，按时间升序。
            config: 策略参数，``None`` 用默认值。

        Returns:
            可直接 :meth:`quote` 或 :meth:`backtest` 的实例。

        Raises:
            ValueError: 没有交易日，或窗口大于可用天数。
        """
        if not books:
            raise ValueError("没有可用的交易日")
        cfg = config or StrategyConfig()
        struct_train = books[-cfg.struct_days :] if cfg.struct_days > 0 else books
        short_train = books[-cfg.short_days :] if cfg.short_days > 0 else books
        if not struct_train or not short_train:
            raise ValueError("标定窗口为空，检查 struct_days / short_days")

        fill_model = fit_fill_model(struct_train, horizon=cfg.horizon)
        signal_model = fit_ridge(
            short_train, horizon=cfg.horizon, ridge=cfg.ridge, test_days=0
        )
        median_spread = float(
            np.median(np.concatenate([book.spread_ticks for book in struct_train]))
        )
        betas = trend_beta(short_train, horizons=(20,))
        beta = float(betas[0]["beta"]) if betas else 0.0
        alpha = float(queue_alpha(struct_train)["alpha"])
        return cls(
            spec=spec,
            config=cfg,
            fill_model=fill_model,
            signal_model=signal_model,
            median_spread_ticks=median_spread,
            beta=beta,
            alpha=alpha,
        )

    # ------------------------------------------------------------------ 实盘

    def update(self, snapshot: Snapshot) -> None:
        """喂入一个新快照（通常每 3 秒一次）。"""
        self._buffer.append(snapshot)

    def clear(self) -> None:
        """清空缓冲（换日或重启时调用）。"""
        self._buffer.clear()

    @property
    def ready(self) -> bool:
        """缓冲是否足够报价。"""
        return self._buffer.ready

    def quote(
        self,
        position: float,
        sellable_lots: float | None = None,
        index: int | None = None,
        book: DayBook | None = None,
    ) -> Quote:
        """基于当前缓冲生成报价。

        Args:
            position: 当前持仓（手）。
            sellable_lots: 可卖量（手），T+1 时用；``None`` 表示等于持仓。
            index: 指定快照下标（回放/测试用），``None`` 表示最后一拍。
            book: 直接给一本 ``DayBook``（回测/离线用），``None`` 表示用缓冲。

        Returns:
            ``Quote``，``bid_price`` / ``ask_price`` 为 ``None`` 表示该边不报。

        Raises:
            ValueError: 既没给 ``book``，缓冲又不足两拍。
        """
        source = book if book is not None else self._buffer.book(self.spec)
        target = (source.n - 1) if index is None else index
        quoter = self._ensure_quoter(float(source.mid[target]))
        return quoter.quote(source, target, position, sellable_lots=sellable_lots)

    def _ensure_quoter(self, price: float) -> ASQuoter:
        """按最新价格重建报价器（手数依赖价格，价格变了要重算）。"""
        if self._quoter is None or abs(self._quoter_price - price) > 1e-9:
            config = self.config.as_config(
                self.spec,
                price=price,
                median_spread_ticks=self.median_spread_ticks,
                trend_beta=self.beta,
            )
            self._quoter = ASQuoter(
                config, self.fill_model, self.signal_model, tick=self.spec.tick
            )
            self._quoter_price = price
        return self._quoter

    # ------------------------------------------------------------------ 回测

    def backtest(self, books: list[DayBook], label: str = "") -> BacktestResult:
        """在给定交易日上回测。

        Args:
            books: 交易日列表。
            label: 结果标签。

        Returns:
            ``BacktestResult``。
        """
        quoter = ASQuoter(
            self.config.as_config(
                self.spec,
                price=float(books[0].mid[0]),
                median_spread_ticks=self.median_spread_ticks,
                trend_beta=self.beta,
            ),
            self.fill_model,
            self.signal_model,
            tick=self.spec.tick,
        )
        backtest_config = self.config.backtest_config(self.spec, queue_alpha=self.alpha)
        return Backtester(
            quoter, self.fill_model, backtest_config, tick=self.spec.tick, lot_size=self.spec.lot
        ).run(books, label=label or self.spec.symbol)

    def walk_forward(self, books: list[DayBook]) -> tuple[list[dict[str, Any]], dict[str, float]]:
        """按天滚动重标定，模拟实盘"开盘前标定、日内冻结"。

        Args:
            books: 交易日列表。

        Returns:
            ``(逐日明细, 汇总)``。

        Raises:
            ValueError: 可用交易日不足以切出训练窗口。
        """
        start = max(self.config.struct_days, self.config.short_days)
        if len(books) <= start:
            raise ValueError(
                f"只有 {len(books)} 个交易日，窗口 {start} 之后没有可测样本"
            )
        rows: list[dict[str, Any]] = []
        for index in range(start, len(books)):
            model = MarketMaker.calibrate(
                self.spec,
                books[max(0, index - self.config.struct_days) : index],
                dataclasses.replace(
                    self.config,
                    struct_days=self.config.struct_days,
                    short_days=min(self.config.short_days, index),
                ),
            )
            # 短期窗口需要落在可测日之前的连续区间
            short_slice = books[max(0, index - self.config.short_days) : index]
            model.signal_model = fit_ridge(
                short_slice, horizon=self.config.horizon, ridge=self.config.ridge, test_days=0
            )
            betas = trend_beta(short_slice, horizons=(20,))
            model.beta = float(betas[0]["beta"]) if betas else 0.0
            result = model.backtest([books[index]])
            rows.append(
                {
                    "day": books[index].day,
                    "pnl": result.total_pnl,
                    "spread_income": result.spread_income_yuan,
                    "fee": result.fee_total,
                    "inventory": result.inventory_pnl,
                    "fills": result.fills,
                    "capture": result.capture_mean,
                    "markout20": result.markout_mean.get(20, 0.0),
                    "kappa": float(model.fill_model.fit_for(model.median_spread_ticks).kappa),
                    "beta": model.beta,
                    "alpha": model.alpha,
                }
            )
        summary = {
            "pnl": float(sum(float(row["pnl"]) for row in rows)),
            "spread_income": float(sum(float(row["spread_income"]) for row in rows)),
            "fee": float(sum(float(row["fee"]) for row in rows)),
            "inventory": float(sum(float(row["inventory"]) for row in rows)),
            "fills": float(sum(float(row["fills"]) for row in rows)),
            "capture": float(np.mean([float(row["capture"]) for row in rows])),
            "markout20": float(np.mean([float(row["markout20"]) for row in rows])),
            "days": float(len(rows)),
        }
        return rows, summary

    # -------------------------------------------------------------- 持久化

    def save(self, path: Path | str) -> None:
        """把标定结果写成 JSON（不含历史行情，只有参数与模型系数）。

        Args:
            path: 输出路径，父目录会自动创建。
        """
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "spec": dataclasses.asdict(self.spec),
            "config": self.config.to_dict(),
            "median_spread_ticks": self.median_spread_ticks,
            "beta": self.beta,
            "alpha": self.alpha,
            "fill_model": _dump_fill_model(self.fill_model),
            "signal_model": _dump_signal_model(self.signal_model),
        }
        target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path | str) -> MarketMaker:
        """从 JSON 恢复。

        Args:
            path: 文件路径。

        Returns:
            ``MarketMaker``。

        Raises:
            ValueError: 版本不支持。
        """
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if int(payload.get("version", 0)) != 1:
            raise ValueError(f"不支持的模型版本：{payload.get('version')}")
        spec = InstrumentSpec(**payload["spec"])
        return cls(
            spec=spec,
            config=StrategyConfig.from_dict(payload["config"]),
            fill_model=_load_fill_model(payload["fill_model"]),
            signal_model=_load_signal_model(payload["signal_model"]),
            median_spread_ticks=float(payload["median_spread_ticks"]),
            beta=float(payload["beta"]),
            alpha=float(payload["alpha"]),
        )


def _dump_fill_model(model: FillModel) -> dict[str, Any]:
    """成交模型转字典。"""
    return {
        "symbol": model.symbol,
        "horizon": model.horizon,
        "dt_seconds": model.dt_seconds,
        "delta_ticks": list(model.delta_ticks),
        "survival": {key: list(value) for key, value in model.survival.items()},
        "coverage": dict(model.coverage),
        "rho_join": model.rho_join,
        "rho_improve": model.rho_improve,
        "rho_deep": model.rho_deep,
        "brier": model.brier,
        "reliability": [list(row) for row in model.reliability],
        "buckets": [list(pair) for pair in model.buckets],
        "fits": {
            key: {
                "low": fit.low,
                "high": fit.high,
                "a": fit.a,
                "kappa": fit.kappa,
                "samples": fit.samples,
                "hits": fit.hits,
                "r2": fit.r2,
                "deltas": list(fit.deltas),
                "lambdas": list(fit.lambdas),
            }
            for key, fit in model.fits.items()
        },
    }


def _load_fill_model(payload: dict[str, Any]) -> FillModel:
    """字典还原成交模型。"""
    fits = {
        key: SpreadFit(
            low=int(value["low"]),
            high=int(value["high"]),
            a=float(value["a"]),
            kappa=float(value["kappa"]),
            samples=int(value["samples"]),
            hits=int(value["hits"]),
            r2=float(value["r2"]),
            deltas=[float(x) for x in value.get("deltas", [])],
            lambdas=[float(x) for x in value.get("lambdas", [])],
        )
        for key, value in payload["fits"].items()
    }
    return FillModel(
        symbol=str(payload["symbol"]),
        horizon=int(payload["horizon"]),
        dt_seconds=float(payload["dt_seconds"]),
        delta_ticks=[float(x) for x in payload["delta_ticks"]],
        survival={key: [float(x) for x in value] for key, value in payload["survival"].items()},
        fits=fits,
        coverage={key: float(value) for key, value in payload["coverage"].items()},
        rho_join=float(payload.get("rho_join", 0.45)),
        rho_improve=float(payload.get("rho_improve", 0.85)),
        rho_deep=float(payload.get("rho_deep", 0.20)),
        brier=float(payload.get("brier", 0.0)),
        reliability=[
            (float(row[0]), float(row[1]), int(row[2]))
            for row in payload.get("reliability", [])
        ],
        buckets=tuple(
            (int(pair[0]), int(pair[1])) for pair in payload.get("buckets", [])
        )
        or SPREAD_BUCKETS,
    )


def _dump_signal_model(model: RidgeSignal) -> dict[str, Any]:
    """信号模型转字典。"""
    return {
        "mean": model.mean.tolist(),
        "std": model.std.tolist(),
        "coef": model.coef.tolist(),
        "intercept": model.intercept,
        "names": list(model.names),
        "horizon": model.horizon,
        "train_r2": model.train_r2,
        "test_r2": model.test_r2,
        "test_ic": model.test_ic,
        "test_hit": model.test_hit,
    }


def _load_signal_model(payload: dict[str, Any]) -> RidgeSignal:
    """字典还原信号模型。"""
    return RidgeSignal(
        mean=np.asarray(payload["mean"], dtype=float),
        std=np.asarray(payload["std"], dtype=float),
        coef=np.asarray(payload["coef"], dtype=float),
        intercept=float(payload["intercept"]),
        names=tuple(payload["names"]),
        horizon=int(payload["horizon"]),
        train_r2=float(payload.get("train_r2", 0.0)),
        test_r2=float(payload.get("test_r2", 0.0)),
        test_ic=float(payload.get("test_ic", 0.0)),
        test_hit=float(payload.get("test_hit", 0.0)),
    )
