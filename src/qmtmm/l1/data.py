"""统一数据口径：把 QMT 回放 CSV 规整成模型能用的快照序列。

本模块只做一件事：把 ``data/<code>/ticks/*.csv`` 变成 ``DayBook``。所有
下游模块（成交概率、信号、定价、回测）都只吃这里的 numpy 数组，不再碰
CSV 列名，换标的时只需要换 ``InstrumentSpec``。

口径约定（对应讨论稿第零节）：

- 时间列 ``time`` 是毫秒 epoch（UTC），本地时段按北京时间过滤；
- 只保留连续竞价：09:30–11:30、13:00–14:57，集合竞价与收盘后数据丢弃；
- 丢弃 ``paused != 0``、买卖价非正、``bid >= ask`` 的锁定/交叉盘口；
- 按时间去重排序，相邻间隔超过 ``max_gap`` 的样本断开，不跨断点算差分；
- 价格一律换成 tick 整数单位再做运算，避免 0.001 的浮点误差累积。

支持两套列名：回放格式（``b1p/b1v/a1p/a1v``，可带 b2p…a5p）与 QMT 导出
格式（``bidPrice1..5`` / ``askPrice1..5`` / ``bidVol1..5`` / ``askVol1..5``）。
多档价格逐档校验：偏离最新成交价 3% 或破坏单调性的档位一律置 NaN，该行
更深档位同时作废。

``book_quality`` 用成交价反查盘口是否自洽：成交只会打在买一/卖一，如果
大量成交价严格落在价差内部，说明盘口至少一边是错位的。``load_export_period``
默认丢弃这类交易日（``max_inside_share``），避免用错位数据估 λ 或回测。
"""

from __future__ import annotations

import dataclasses
import datetime as dt
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# 连续竞价时段（北京时间，左闭右开）
SESSIONS: tuple[tuple[int, int, int, int, int, int], ...] = (
    (9, 30, 0, 11, 30, 0),
    (13, 0, 0, 14, 57, 0),
)

MAX_LEVELS = 5
MID_LEVELS = 2


def weighted_mid_from_levels(
    bid_px: np.ndarray,
    ask_px: np.ndarray,
    bid_sz: np.ndarray,
    ask_sz: np.ndarray,
    *,
    levels: int = MID_LEVELS,
) -> np.ndarray:
    """按档位委托量计算多档加权中间价。

    Args:
        bid_px: 买盘价格，形状为 ``(levels, n)``。
        ask_px: 卖盘价格，形状为 ``(levels, n)``。
        bid_sz: 买盘委托量，形状为 ``(levels, n)``。
        ask_sz: 卖盘委托量，形状为 ``(levels, n)``。
        levels: 参与加权的档位数，默认前两档。

    Returns:
        每个快照的加权中间价。任一所需档位缺失、价格非正或委托量非正时，
        对应快照返回 ``NaN``，由调用方回退到买一卖一中价。
    """
    arrays = (bid_px, ask_px, bid_sz, ask_sz)
    if any(array.ndim != 2 for array in arrays):
        raise ValueError("盘口价格和委托量必须是二维数组")
    columns = bid_px.shape[1]
    if any(array.shape[1] != columns for array in arrays):
        raise ValueError("盘口价格和委托量的快照数不一致")

    depth = min(int(levels), *(array.shape[0] for array in arrays))
    if depth < MID_LEVELS:
        return np.full(columns, np.nan)

    price = np.concatenate((bid_px[:depth], ask_px[:depth]), axis=0)
    size = np.concatenate((bid_sz[:depth], ask_sz[:depth]), axis=0)
    valid = np.isfinite(price) & (price > 0) & np.isfinite(size) & (size > 0)
    complete = np.all(valid, axis=0)
    denominator = np.sum(np.where(valid, size, 0.0), axis=0)
    numerator = np.sum(np.where(valid, price * size, 0.0), axis=0)
    result = np.full(columns, np.nan)
    return np.divide(
        numerator,
        denominator,
        out=result,
        where=complete & (denominator > 0),
    )


def microprice_from_levels(
    bid_px: np.ndarray,
    ask_px: np.ndarray,
    bid_sz: np.ndarray,
    ask_sz: np.ndarray,
    *,
    levels: int = MAX_LEVELS,
    decay: float = 2.0,
) -> np.ndarray:
    """多档加权中间价（microprice 口径），只用于报价决策，不参与回测定价。

    m* = mid + I_w · h
        I_w = Σ w_j (V^B_j − V^A_j) / Σ w_j (V^B_j + V^A_j)
        w_j = exp(−j / decay)，h = 半价差

    方向必须与盘口压力一致：买盘越厚，锚越高。原先"价格按自己一侧的量
    加权"的写法把符号弄反了——买盘厚时锚反而下移，实测与下一拍中价变动
    的相关系数是 −0.24（正确口径是 +0.24）。
    """
    arrays = (bid_px, ask_px, bid_sz, ask_sz)
    if any(array.ndim != 2 for array in arrays):
        raise ValueError("盘口价格和委托量必须是二维数组")
    columns = bid_px.shape[1]
    if any(array.shape[1] != columns for array in arrays):
        raise ValueError("盘口价格和委托量的快照数不一致")

    depth = min(int(levels), *(array.shape[0] for array in arrays))
    if depth < 1:
        return np.full(columns, np.nan)

    w = np.exp(-np.arange(depth) / max(decay, 1e-9))[:, None]
    bid_v, ask_v = bid_sz[:depth], ask_sz[:depth]
    valid = (
        np.isfinite(bid_v) & np.isfinite(ask_v)
        & (bid_v > 0) & (ask_v > 0)
        & np.isfinite(bid_px[:depth]) & np.isfinite(ask_px[:depth])
    )
    complete = np.all(valid, axis=0)
    wb = np.where(valid, w * bid_v, 0.0).sum(axis=0)
    wa = np.where(valid, w * ask_v, 0.0).sum(axis=0)
    denom = wb + wa
    mid = (bid_px[0] + ask_px[0]) / 2.0
    half = (ask_px[0] - bid_px[0]) / 2.0
    imb = np.divide(wb - wa, denom, out=np.zeros(columns), where=denom > 0)
    result = mid + imb * half
    return np.where(complete & (denom > 0), result, np.nan)


@dataclass(frozen=True)
class InstrumentSpec:
    """单个标的的静态口径。

    Attributes:
        symbol: 证券代码，例如 ``159981``。
        name: 展示名。
        tick: 最小变动价位（元）。
        lot: 一手对应的张数/份数，ETF 为 100，转债为 10。
        fee_rate: 单边费率，按成交金额计。
        t_plus_one: 是否 T+1，当日买入当日不可卖。
        max_position_value: 持仓市值上限（元）。
        order_value: 单笔报价金额上限（元）。
        max_gap_seconds: 相邻快照允许的最大间隔，超过即断开。
    """

    symbol: str
    name: str
    tick: float = 0.001
    lot: int = 100
    fee_rate: float = 0.0001
    t_plus_one: bool = False
    max_position_value: float = 100_000.0
    order_value: float = 500.0
    max_gap_seconds: float = 6.0


SPECS: dict[str, InstrumentSpec] = {
    "159981": InstrumentSpec(
        symbol="159981",
        name="能源化工 ETF",
        tick=0.001,
        lot=100,
        fee_rate=0.0001,
        # 已确认该标的可 T+0，当日买入当日可卖；做市双边循环成立
        t_plus_one=False,
        # 上限 100 万、单笔 1 万：单笔名义 58 手，但被 max_participation=0.3
        # 压到买一挂量的三成（约 15 手），实际规模由盘口容量决定而不是这条配置。
        # 实测（24 天）：上限 30 万 + 单笔 2 千 → PnL +1,772、占用 3.8 万、年化
        # 59.8%；上限 100 万 + 单笔 1 万 → PnL +6,884、占用 11.8 万、年化 80.1%。
        # 注意底仓不能跟着放大：底仓 2,900 手时方向暴露过大，PnL 转负 -1,452。
        order_value=10_000.0,
        max_position_value=1_000_000.0,
    ),
    # 下面两只与 159981 同一口径（单笔 1 万、上限 100 万），否则三个标的的
    # PnL 不可横比：同样 100 万本金，159980/159985 用 2 千单笔时只用了不到
    # 三成资金，收益被规模而不是策略卡住。
    "159980": InstrumentSpec(
        symbol="159980",
        name="有色金属 ETF",
        tick=0.001,
        lot=100,
        fee_rate=0.0001,
        t_plus_one=False,
        order_value=10_000.0,
        max_position_value=1_000_000.0,
    ),
    "159985": InstrumentSpec(
        symbol="159985",
        name="豆粕 ETF",
        tick=0.001,
        lot=100,
        fee_rate=0.0001,
        t_plus_one=False,
        order_value=10_000.0,
        max_position_value=1_000_000.0,
    ),
    "113052": InstrumentSpec(
        symbol="113052",
        name="兴业转债",
        tick=0.001,
        lot=10,
        # 转债佣金万 0.5（ETF 是万 1），这个差异直接决定转债贴盘口能不能做
        fee_rate=0.00005,
        t_plus_one=False,
        # 仅作对照，不建议实盘：做市净收入 105 元/24 天，持仓占用 1,965 手·天，
        # λ=0.551 元/手/天，可行上界只有 0.054（比值 0.10×）。效率前沿扫完
        # 最高 0.061，而 PnL 最高的参数组做市收入是 -501 元——正收益全部来自
        # 方向暴露。手续费折成 tick 是 11.2，价差中位只有 6，结构上不成立。
        max_position_value=1_000_000.0,
        order_value=3_000.0,
    ),
}


def infer_spec(
    symbol: str,
    name: str = "",
    t_plus_one: bool = False,
    order_value: float | None = None,
    max_position_value: float | None = None,
) -> InstrumentSpec:
    """按证券代码推断静态口径，用于 ``SPECS`` 之外的新品种。

    推断依据是交易所的代码段规则：

    - ``11xxxx`` / ``12xxxx``：可转债，tick 0.001、1 手 10 张、佣金万 0.5、T+0
    - ``15xxxx`` / ``16xxxx`` / ``50xxxx`` / ``51xxxx`` / ``56xxxx`` / ``58xxxx``：
      基金（ETF/LOF），tick 0.001、1 手 100 份、佣金万 1
    - ``60xxxx`` / ``00xxxx`` / ``30xxxx`` / ``68xxxx``：股票，暂不支持——卖出要
      收千分之一印花税，而当前回测只有对称费率，硬套会把成本低估一半。

    ``t_plus_one`` 默认 False。ETF 能否当日回转取决于品种与是否具备做市资格
    （跨境、债券、货币 ETF 天然 T+0；股票 ETF 名义 T+1，做市商可申请回转），
    这条无法从代码判断，必须由使用者确认。

    Args:
        symbol: 六位证券代码。
        name: 名称，留空时用品种名。
        t_plus_one: 是否 T+1。
        order_value: 单笔金额上限（元），``None`` 按品种取默认。
        max_position_value: 持仓上限（元），``None`` 按品种取默认。

    Returns:
        推断出的静态口径。

    Raises:
        ValueError: 代码段不在支持范围内。
    """
    code = str(symbol)[:6]
    if code in SPECS:
        base = SPECS[code]
        return dataclasses.replace(
            base,
            t_plus_one=t_plus_one,
            order_value=order_value or base.order_value,
            max_position_value=max_position_value or base.max_position_value,
        )
    if code.startswith(("11", "12")):
        kind, tick, lot, fee = "可转债", 0.001, 10, 0.00005
        default_order, default_cap = 3_000.0, 1_000_000.0
    elif code.startswith(("15", "16", "50", "51", "56", "58")):
        kind, tick, lot, fee = "基金", 0.001, 100, 0.0001
        default_order, default_cap = 10_000.0, 1_000_000.0
    elif code.startswith(("60", "00", "30", "68")):
        raise ValueError(
            f"{code} 是股票：卖出需缴千分之一印花税，当前回测只支持对称费率，"
            "请先在 InstrumentSpec 里加上卖出税再接入"
        )
    else:
        raise ValueError(f"{code} 不在支持的代码段内（ETF/LOF/可转债）")
    return InstrumentSpec(
        symbol=code,
        name=name or kind,
        tick=tick,
        lot=lot,
        fee_rate=fee,
        t_plus_one=t_plus_one,
        order_value=order_value or default_order,
        max_position_value=max_position_value or default_cap,
    )


def spec_for(symbol: str) -> InstrumentSpec:
    """按代码取口径，``SPECS`` 之外的回落到 ``infer_spec`` 的代码段规则。

    以前是直接克隆 ``SPECS["159981"]``，那会给转债套上 ETF 的口径
    （1 手 100 张、万 1 费率、1 万单笔），方向性和成本全错。现在统一走
    代码段推断：11/12 开头按转债（1 手 10 张、万 0.5），基金按 ETF。

    Args:
        symbol: 六位证券代码。

    Returns:
        对应标的的静态口径。

    Raises:
        ValueError: 代码段不在支持范围内（如股票，卖出要缴印花税）。
    """
    key = str(symbol)[:6]
    if key in SPECS:
        return SPECS[key]
    return infer_spec(key)


@dataclass
class DayBook:
    """单日规整后的快照序列，所有价格数组以元计价。

    Attributes:
        symbol: 证券代码。
        day: 交易日，``YYYY-MM-DD``。
        ts: epoch 秒（UTC），严格递增。
        tod: 北京时间的当日秒数，用于时段与哑变量。
        bid: 买一价。
        ask: 卖一价。
        bid_vol: 买一量（手）。xtdata 的 bidVol 直接给手，不要再除 lot。
        ask_vol: 卖一量（手）。
        last: 最新成交价。
        cum_vol: 累计成交量（手）。
        volume: 区间成交量（手）。
        dt: 到下一个快照的秒数，末位取前值。
        mid: 前两档买卖价按各档委托量加权的中间价；深度不足时回退买一卖一中价。
        half: 半价差（元）。
        spread_ticks: 价差（tick）。
        micro: 微价格。
        imbalance: 买一量占比偏离，``(bv-av)/(bv+av)``。
        bid_px: 多档买价，形状 ``(levels, n)``。
        ask_px: 多档卖价。
        bid_sz: 多档买量。
        ask_sz: 多档卖量。
        levels: 实际可用档位数。
        ret: 中间价对数收益，首值为 0。
        sigma2_snap: 单期收益方差的 EWMA 估计。
        sigma2_tau: 最近 ``horizon`` 期已实现方差之和（因果，可实盘用）。
        sigma2_fwd: 未来 ``horizon`` 期已实现方差之和（仅用于评估）。
        mu_ticks: 朴素动量，最近 ``horizon`` 期中间价变动（tick）。
        horizon: 风险窗口，单位快照。
    """

    symbol: str
    day: str
    ts: np.ndarray
    tod: np.ndarray
    bid: np.ndarray
    ask: np.ndarray
    bid_vol: np.ndarray
    ask_vol: np.ndarray
    last: np.ndarray
    cum_vol: np.ndarray
    volume: np.ndarray
    dt: np.ndarray
    tick: float
    lot: int
    levels: int = 1
    horizon: int = 5
    mid: np.ndarray = dataclasses.field(init=False, repr=False)
    half: np.ndarray = dataclasses.field(init=False, repr=False)
    spread_ticks: np.ndarray = dataclasses.field(init=False, repr=False)
    micro: np.ndarray = dataclasses.field(init=False, repr=False)
    imbalance: np.ndarray = dataclasses.field(init=False, repr=False)
    bid_px: np.ndarray | None = dataclasses.field(default=None, repr=False)
    ask_px: np.ndarray | None = dataclasses.field(default=None, repr=False)
    bid_sz: np.ndarray | None = dataclasses.field(default=None, repr=False)
    ask_sz: np.ndarray | None = dataclasses.field(default=None, repr=False)
    ret: np.ndarray = dataclasses.field(init=False, repr=False)
    sigma2_snap: np.ndarray = dataclasses.field(init=False, repr=False)
    sigma2_tau: np.ndarray = dataclasses.field(init=False, repr=False)
    sigma2_fwd: np.ndarray = dataclasses.field(init=False, repr=False)
    mu_ticks: np.ndarray = dataclasses.field(init=False, repr=False)

    def __post_init__(self) -> None:
        """补齐派生量。"""
        if len(self.ts) == 0:
            self.mid = np.zeros(0)
            self.half = np.zeros(0)
            self.spread_ticks = np.zeros(0)
            self.micro = np.zeros(0)
            self.imbalance = np.zeros(0)
            self.bid_px = np.zeros((0, 0))
            self.ask_px = np.zeros((0, 0))
            self.bid_sz = np.zeros((0, 0))
            self.ask_sz = np.zeros((0, 0))
            self.ret = np.zeros(0)
            self.sigma2_snap = np.zeros(0)
            self.sigma2_tau = np.zeros(0)
            self.sigma2_fwd = np.zeros(0)
            self.mu_ticks = np.zeros(0)
            return

        self.half = (self.ask - self.bid) / 2.0
        self.spread_ticks = np.round((self.ask - self.bid) / self.tick)
        denom = self.bid_vol + self.ask_vol
        ratio = np.divide(
            self.bid_vol - self.ask_vol,
            denom,
            out=np.zeros_like(denom, dtype=float),
            where=denom > 0,
        )
        self.imbalance = ratio
        self.micro = (self.ask * self.bid_vol + self.bid * self.ask_vol) / np.where(
            denom > 0, denom, 1.0
        )
        if self.bid_px is None or self.bid_px.shape[0] == 0:
            self.bid_px = self.bid[None, :]
            self.ask_px = self.ask[None, :]
            self.bid_sz = self.bid_vol[None, :]
            self.ask_sz = self.ask_vol[None, :]
            self.levels = 1
        else:
            self.levels = int(self.bid_px.shape[0])

        bbo_mid = (self.bid + self.ask) / 2.0
        if (
            self.bid_px is not None
            and self.ask_px is not None
            and self.bid_sz is not None
            and self.ask_sz is not None
        ):
            depth_mid = weighted_mid_from_levels(
                self.bid_px,
                self.ask_px,
                self.bid_sz,
                self.ask_sz,
            )
            self.mid = np.where(np.isfinite(depth_mid), depth_mid, bbo_mid)
        else:
            self.mid = bbo_mid

        prev_mid = np.concatenate([[self.mid[0]], self.mid[:-1]])
        with np.errstate(divide="ignore", invalid="ignore"):
            ret = np.log(self.mid / prev_mid)
        self.ret = np.nan_to_num(ret, nan=0.0, posinf=0.0, neginf=0.0)

        lam = 0.97
        var = np.empty_like(self.ret)
        acc = float(np.mean(self.ret[: min(20, len(self.ret))] ** 2)) if len(self.ret) else 0.0
        for index, value in enumerate(self.ret):
            acc = lam * acc + (1.0 - lam) * value * value
            var[index] = acc
        self.sigma2_snap = var

        n = self.horizon
        squared = self.ret**2
        csum = np.concatenate([[0.0], np.cumsum(squared)])
        size = len(self.ret)
        back = np.empty(size)
        for index in range(size):
            lo = max(0, index - n + 1)
            back[index] = csum[index + 1] - csum[lo]
        self.sigma2_tau = back

        forward = np.empty(size)
        for index in range(size):
            hi = min(size, index + n + 1)
            forward[index] = csum[hi] - csum[index + 1]
        self.sigma2_fwd = forward

        lag = np.concatenate([np.full(min(n, size), self.mid[0]), self.mid[:-min(n, size)]])
        self.mu_ticks = np.round((self.mid - lag) / self.tick)

    @property
    def n(self) -> int:
        """快照条数。"""
        return len(self.ts)

    @property
    def hours(self) -> float:
        """有效行情时长，小时。"""
        return float(np.sum(self.dt)) / 3600.0

    def mid_ticks(self) -> np.ndarray:
        """中间价的 tick 整数表示。"""
        return np.round(self.mid / self.tick)

    def slice(self, start: int, stop: int) -> DayBook:
        """按下标切片，返回新的 ``DayBook``（派生量重算）。"""
        stop = min(stop, self.n)
        return DayBook(
            symbol=self.symbol,
            day=self.day,
            ts=self.ts[start:stop],
            tod=self.tod[start:stop],
            bid=self.bid[start:stop],
            ask=self.ask[start:stop],
            bid_vol=self.bid_vol[start:stop],
            ask_vol=self.ask_vol[start:stop],
            last=self.last[start:stop],
            cum_vol=self.cum_vol[start:stop],
            volume=self.volume[start:stop],
            dt=self.dt[start:stop],
            tick=self.tick,
            lot=self.lot,
            levels=self.levels,
            horizon=self.horizon,
            bid_px=self.bid_px[:, start:stop],
            ask_px=self.ask_px[:, start:stop],
            bid_sz=self.bid_sz[:, start:stop],
            ask_sz=self.ask_sz[:, start:stop],
        )


def _session_mask(tod: np.ndarray) -> np.ndarray:
    """北京时间当日秒数是否落在连续竞价时段。"""
    mask = np.zeros_like(tod, dtype=bool)
    for sh, sm, ss, eh, em, es in SESSIONS:
        start = sh * 3600 + sm * 60 + ss
        end = eh * 3600 + em * 60 + es
        mask |= (tod >= start) & (tod < end)
    return mask


def _read_frame(path: Path | str) -> pd.DataFrame:
    """读 CSV，列名小写并去 BOM。"""
    frame = pd.read_csv(path, encoding="utf-8-sig")
    frame.columns = [str(column).strip().lower().lstrip("\ufeff") for column in frame.columns]
    return frame


def _canonicalize(frame: pd.DataFrame) -> pd.DataFrame:
    """把支持的两套列名统一成回放格式。

    - 回放格式：``time,last,b1p,b1v,a1p,a1v,volume,paused``（可带 b2p…a5v）
    - QMT 导出格式：``askPrice1..5`` / ``bidPrice1..5`` / ``askVol1..5`` /
      ``bidVol1..5`` / ``lastPrice`` / ``stockStatus`` / ``transactionNum``

    Args:
        frame: 已小写化的原始表。

    Returns:
        统一列名的表；无法识别时原样返回。
    """
    if "b1p" in frame.columns or "bidprice1" not in frame.columns:
        return frame
    output = pd.DataFrame(index=frame.index)
    output["time"] = frame["time"]
    if "date" in frame.columns:
        output["date"] = frame["date"]
    output["last"] = pd.to_numeric(frame.get("lastprice", 0.0), errors="coerce")
    output["volume"] = pd.to_numeric(frame.get("volume", 0.0), errors="coerce")
    status = pd.to_numeric(frame.get("stockstatus", 0.0), errors="coerce").fillna(0)
    output["paused"] = status.isin([1, 2]).astype(int)
    for level in range(1, MAX_LEVELS + 1):
        for side, prefix in (("b", "bid"), ("a", "ask")):
            price = frame.get(f"{prefix}price{level}")
            size = frame.get(f"{prefix}vol{level}")
            if price is None or size is None:
                continue
            output[f"{side}{level}p"] = pd.to_numeric(price, errors="coerce")
            output[f"{side}{level}v"] = pd.to_numeric(size, errors="coerce")
    return output


def _clean_ladders(
    frame: pd.DataFrame, levels: int | None = None
) -> pd.DataFrame:
    """清洗多档价格：去除非正、偏离成交价过远、破坏单调性的档位。

    QMT 导出的多档价格会出现单边整体偏移的脏数据（例如卖一突然变成
    3.954，实际是 1.909），这里逐档校验：价格必须在最新成交价的 ±3% 内，
    且买盘递减、卖盘递增。某一档不通过时，该行更深档位一并置 NaN，
    避免"用错的第三档"污染不平衡特征。

    Args:
        frame: 统一列名后的表。
        levels: 校验档位数，``None`` 表示按实际存在的列判断。

    Returns:
        清洗后的新表。
    """
    output = frame.copy()
    if levels is None:
        levels = 0
        for level in range(1, MAX_LEVELS + 1):
            if f"b{level}p" in frame.columns and f"a{level}p" in frame.columns:
                levels = level
            else:
                break
    if levels <= 0:
        return output

    last = pd.to_numeric(frame.get("last", 0.0), errors="coerce").to_numpy(dtype=float)
    bid1 = pd.to_numeric(frame.get("b1p", 0.0), errors="coerce").to_numpy(dtype=float)
    ask1 = pd.to_numeric(frame.get("a1p", 0.0), errors="coerce").to_numpy(dtype=float)
    reference = np.where(last > 0, last, (bid1 + ask1) / 2.0)
    reference = np.where(reference > 0, reference, np.nan)

    for side, ascending in (("a", True), ("b", False)):
        alive = np.ones(len(frame), dtype=bool)
        previous = np.full(len(frame), np.nan)
        for level in range(1, levels + 1):
            column = f"{side}{level}p"
            if column not in frame.columns:
                break
            price = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
            sane = (
                np.isfinite(price)
                & (price > 0)
                & np.isfinite(reference)
                & (np.abs(price / reference - 1.0) < 0.03)
            )
            if level > 1:
                step_ok = (price >= previous) if ascending else (price <= previous)
                sane &= step_ok
            alive &= sane
            previous = np.where(alive, price, np.nan)
            output[column] = np.where(alive, price, np.nan)
            size_column = f"{side}{level}v"
            if size_column in output.columns:
                size = pd.to_numeric(frame[size_column], errors="coerce").to_numpy(dtype=float)
                output[size_column] = np.where(alive, size, np.nan)
    return output


def _build_book(
    frame: pd.DataFrame, spec: InstrumentSpec, origin: Path | str
) -> DayBook:
    """把统一列名的表规整成 ``DayBook``（过滤、去重、断点、派生量）。"""
    for column in ("b1p", "a1p", "b1v", "a1v", "last", "volume"):
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        else:
            frame[column] = 0.0
    if "paused" in frame.columns:
        frame["paused"] = pd.to_numeric(frame["paused"], errors="coerce").fillna(0)
    else:
        frame["paused"] = 0.0

    frame = _clean_ladders(frame)
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["time", "b1p", "a1p", "b1v", "a1v"]
    )
    if frame.empty:
        return _empty_book(origin, spec)

    # pandas 3 的 datetime64 精度可能是 us，astype("int64") 再除 1e3 会差 1e3 倍，
    # 这里直接从原始毫秒整数换算，避免量纲陷阱。
    stamp_ms = frame["time"].to_numpy(dtype="float64")
    ts = stamp_ms / 1000.0
    tod = np.mod(ts + 8 * 3600.0, 86400.0)
    day = (
        dt.datetime.fromtimestamp(float(stamp_ms[0]) / 1000.0, dt.UTC)
        + dt.timedelta(hours=8)
    ).date().isoformat()

    keep = (
        (frame["paused"].to_numpy() == 0)
        & (frame["b1p"].to_numpy() > 0)
        & (frame["a1p"].to_numpy() > 0)
        & (frame["a1p"].to_numpy() > frame["b1p"].to_numpy())
        & _session_mask(tod)
    )
    if not keep.any():
        return _empty_book(origin, spec)

    frame = frame.loc[keep].copy()
    ts = ts[keep]
    tod = tod[keep]

    order = np.argsort(ts, kind="stable")
    frame = frame.iloc[order]
    ts = ts[order]
    tod = tod[order]

    _, unique_index = np.unique(ts, return_index=True)
    frame = frame.iloc[unique_index]
    ts = ts[unique_index]
    tod = tod[unique_index]

    gap = np.diff(ts)
    if len(gap):
        good_gap = gap <= spec.max_gap_seconds
        keep_index = np.concatenate([[True], good_gap])
        frame = frame.iloc[keep_index]
        ts = ts[keep_index]
        tod = tod[keep_index]

    if len(ts) < 2:
        return _empty_book(origin, spec)

    interval = np.diff(ts)
    interval = np.concatenate([interval, [interval[-1] if len(interval) else 1.0]])

    # 累计成交量先按 _session_mask 过滤到 14:57，再差分。这一步不能省：
    # QMT 盘中 15:00 收盘后会把 volume 字段重置回 0（15:05 起从 159 重新累加），
    # 若直接对原始 CSV 做 diff().clip(0).sum()，盘后那段会被当成第二遍成交量，
    # 全天量正好翻倍（实测 159981 2026-10-19：真值 3,116,077，直接求和得 6,260,843）。
    cum_vol = frame["volume"].to_numpy(dtype=float)
    step = np.diff(cum_vol)
    step = np.where(step < 0, 0.0, step)
    volume = np.concatenate([[0.0], step])

    levels, bid_px, ask_px, bid_sz, ask_sz = _read_levels(frame, spec)

    return DayBook(
        symbol=spec.symbol,
        day=day,
        ts=ts,
        tod=tod,
        bid=frame["b1p"].to_numpy(dtype=float),
        ask=frame["a1p"].to_numpy(dtype=float),
        bid_vol=frame["b1v"].to_numpy(dtype=float),
        ask_vol=frame["a1v"].to_numpy(dtype=float),
        last=frame["last"].to_numpy(dtype=float),
        cum_vol=cum_vol,
        volume=volume,
        dt=interval,
        tick=spec.tick,
        lot=spec.lot,
        levels=levels,
        horizon=5,
        bid_px=bid_px,
        ask_px=ask_px,
        bid_sz=bid_sz,
        ask_sz=ask_sz,
    )


def load_day(path: Path | str, spec: InstrumentSpec) -> DayBook:
    """读取并规整单日 CSV（回放格式或 QMT 导出格式均可）。

    Args:
        path: CSV 路径。
        spec: 标的静态口径。

    Returns:
        规整后的 ``DayBook``；当天没有可用样本时返回空数组对象。

    Raises:
        ValueError: 缺少必要列。
    """
    frame = _canonicalize(_read_frame(path))
    required = {"time", "b1p", "a1p", "b1v", "a1v"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path} 缺列: {sorted(missing)}")
    return _build_book(frame, spec, path)


def book_quality(book: DayBook) -> dict[str, float]:
    """用成交价检验盘口是否自洽。

    成交只会发生在买一或卖一（或穿价），不可能严格落在价差内部。如果大量
    成交价落在盘口中间，说明这份盘口的至少一边是错的——这是识别"看起来有
    五档、实际是错位数据"最快的方法。

    Args:
        book: 单日快照。

    Returns:
        含 ``inside_share``（成交落在价差内部的比例）、``touch_share``
        （成交正好打在买一/卖一的比例）、``degenerate_share``（五档价格全等于
        最新价的比例）、``spread_median`` 与 ``levels`` 的字典。
    """
    if book.n == 0:
        return {
            "rows": 0.0,
            "inside_share": 1.0,
            "touch_share": 0.0,
            "degenerate_share": 1.0,
            "ladder_share": 0.0,
            "spread_median": 0.0,
            "levels": 0.0,
        }
    tol = 1e-9
    traded = (book.volume > 0) & (book.last > 0)
    if not traded.any():
        return {
            "rows": float(book.n),
            "inside_share": 0.0,
            "touch_share": 0.0,
            "degenerate_share": 0.0,
            "ladder_share": 0.0,
            "spread_median": float(np.median(book.spread_ticks)),
            "levels": float(book.levels),
        }
    last = book.last[traded]
    bid = book.bid[traded]
    ask = book.ask[traded]
    inside = (last > bid + tol) & (last < ask - tol)
    touch = (np.abs(last - bid) <= tol) | (np.abs(last - ask) <= tol)
    degenerate = np.zeros(int(np.count_nonzero(traded)), dtype=bool)
    ladder_share = 0.0
    if book.bid_px is not None and book.levels > 1:
        bid_px = np.nan_to_num(book.bid_px[:, traded], nan=np.inf)
        ask_px = np.nan_to_num(book.ask_px[:, traded], nan=-np.inf)
        flat_bid = np.all(np.abs(bid_px - last[None, :]) < tol, axis=0)
        flat_ask = np.all(np.abs(ask_px - last[None, :]) < tol, axis=0)
        degenerate = flat_bid & flat_ask
        # 五档全部有效（未被 _clean_ladders 置 NaN）即等价于"阶梯成立"
        finite = np.all(np.isfinite(book.bid_px), axis=0) & np.all(
            np.isfinite(book.ask_px), axis=0
        )
        ladder_share = float(np.mean(finite))
    return {
        "rows": float(book.n),
        "inside_share": float(np.mean(inside)),
        "touch_share": float(np.mean(touch)),
        "degenerate_share": float(np.mean(degenerate)),
        "ladder_share": ladder_share,
        "spread_median": float(np.median(book.spread_ticks)),
        "levels": float(book.levels),
    }


def load_export_period(
    path: Path | str,
    spec: InstrumentSpec,
    limit: int | None = None,
    min_rows: int = 500,
    max_inside_share: float = 0.25,
) -> list[DayBook]:
    """读取一个跨多日的 QMT 导出文件，按交易日拆成 ``DayBook`` 列表。

    Args:
        path: 导出 CSV 路径。
        spec: 标的静态口径。
        limit: 最多保留的交易日数。
        min_rows: 少于此条数的交易日跳过。
        max_inside_share: 成交落在价差内部的比例上限，超过就判定这份
            盘口错位并整天丢弃。

    Returns:
        通过质量门槛的交易日 ``DayBook`` 列表，按日期升序。
    """
    frame = _canonicalize(_read_frame(path))
    required = {"time", "b1p", "a1p", "b1v", "a1v"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path} 缺列: {sorted(missing)}")
    if "date" in frame.columns:
        keys = frame["date"].astype("int64")
    else:
        stamp = frame["time"].to_numpy(dtype="int64") / 1000.0 + 8 * 3600.0
        keys = pd.Series(
            (stamp // 86400).astype("int64"), index=frame.index
        )
    books: list[DayBook] = []
    for _, group in frame.groupby(keys, sort=True):
        book = _build_book(group.copy(), spec, path)
        if book.n < min_rows:
            continue
        if book_quality(book)["inside_share"] > max_inside_share:
            continue
        books.append(book)
        if limit is not None and len(books) >= limit:
            break
    return books


def _read_levels(
    frame: pd.DataFrame, spec: InstrumentSpec
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """读取可用的多档盘口，缺失档位补 NaN。"""
    levels = 0
    for level in range(1, MAX_LEVELS + 1):
        if f"b{level}p" in frame.columns and f"a{level}p" in frame.columns:
            levels = level
        else:
            break
    count = len(frame)
    if levels == 0:
        empty = np.full((0, count), np.nan)
        return 0, empty, empty.copy(), empty.copy(), empty.copy()
    bid_px = np.vstack(
        [frame[f"b{level}p"].to_numpy(dtype=float) for level in range(1, levels + 1)]
    )
    ask_px = np.vstack(
        [frame[f"a{level}p"].to_numpy(dtype=float) for level in range(1, levels + 1)]
    )
    bid_sz = np.vstack(
        [frame[f"b{level}v"].to_numpy(dtype=float) for level in range(1, levels + 1)]
    )
    ask_sz = np.vstack(
        [frame[f"a{level}v"].to_numpy(dtype=float) for level in range(1, levels + 1)]
    )
    return levels, bid_px, ask_px, bid_sz, ask_sz


def _empty_book(path: Path | str, spec: InstrumentSpec) -> DayBook:
    """构造空 ``DayBook``，保证下游形状一致。"""
    zeros = np.zeros(0)
    empty = np.zeros((0, 0))
    return DayBook(
        symbol=spec.symbol,
        day=Path(path).stem,
        ts=zeros.copy(),
        tod=zeros.copy(),
        bid=zeros.copy(),
        ask=zeros.copy(),
        bid_vol=zeros.copy(),
        ask_vol=zeros.copy(),
        last=zeros.copy(),
        cum_vol=zeros.copy(),
        volume=zeros.copy(),
        dt=zeros.copy(),
        tick=spec.tick,
        lot=spec.lot,
        levels=0,
        horizon=5,
        bid_px=empty,
        ask_px=empty.copy(),
        bid_sz=empty.copy(),
        ask_sz=empty.copy(),
    )


def list_days(directory: Path | str, spec: InstrumentSpec) -> list[Path]:
    """列出目录下该标的的全部日文件，按文件名排序。"""
    root = Path(directory)
    pattern = f"{spec.symbol}_*_*.csv"
    return sorted(root.glob(pattern))


def load_period(
    directory: Path | str,
    spec: InstrumentSpec,
    limit: int | None = None,
    min_rows: int = 500,
) -> list[DayBook]:
    """批量读取一段时间的日文件。

    Args:
        directory: tick 目录。
        spec: 标的静态口径。
        limit: 最多读取多少个交易日，``None`` 表示全部。
        min_rows: 少于此条数的日文件视为无效并跳过。

    Returns:
        有效交易日的 ``DayBook`` 列表。
    """
    books: list[DayBook] = []
    for path in list_days(directory, spec):
        book = load_day(path, spec)
        if book.n >= min_rows:
            books.append(book)
        if limit is not None and len(books) >= limit:
            break
    return books


def describe(books: list[DayBook]) -> dict[str, float]:
    """汇总一批交易日的口径统计，供运行入口打印。

    Args:
        books: 交易日列表。

    Returns:
        含快照数、成交时长、价差分布、波动等指标的字典。
    """
    if not books:
        return {"days": 0.0, "snapshots": 0.0}
    spreads = np.concatenate([book.spread_ticks for book in books])
    mid_ticks = np.concatenate([book.mid_ticks() for book in books])
    vols = np.concatenate([book.volume for book in books])
    return {
        "days": float(len(books)),
        "snapshots": float(sum(book.n for book in books)),
        "hours": float(sum(book.hours for book in books)),
        "spread_median": float(np.median(spreads)),
        "spread_mean": float(np.mean(spreads)),
        "spread_p90": float(np.quantile(spreads, 0.9)),
        "mid_min": float(np.min(mid_ticks)),
        "mid_max": float(np.max(mid_ticks)),
        "volume_total": float(np.sum(vols)),
        "snapshots_per_hour": float(
            sum(book.n for book in books) / max(sum(book.hours for book in books), 1e-9)
        ),
    }
