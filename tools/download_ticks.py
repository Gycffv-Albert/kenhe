"""从 MiniQMT 下载历史 Tick 并转成回放 CSV。

需要 QMT 客户端（投研版/极简版）正在运行且行情服务可连接。

用法：

    python tools/download_ticks.py --code 113052.SH --start 20261020 --end 20261117
    python tools/download_ticks.py --code 113052.SH --days 20

输出目录默认 ``data/113052/ticks/``，文件名为 ``<代码>_<YYYYMMDD>.csv``，
输出包含一至五档买卖价格与挂量，列名沿用回放格式。
``volume`` 保留 QMT 原始累计成交量（股票/ETF/转债均为手），
引擎会按 ``broker.etf_lot`` 折算成张/股。

**必须逐日取数。** ``get_market_data_ex(..., start_time=A, end_time=B)`` 在 A≠B
时，数组字段会整体错位——价格串到相邻日期/档位，而挂量不受影响。实测同一份
本地 .dat：跨 24 天一次取，87.6% 的快照"十档全等于 lastPrice"、阶梯成立率只有
10.8%；逐日取再拼，退化 0%、阶梯 96%。错位后的文件看起来列齐全、行数也对，
只有价格是错的，用之前的 inside/touch 质检能一眼识破（成交价 98% 落在价差内部）。
``fetch_daily`` 因此强制单日，并对 start/end 不一致直接抛错。
"""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

from xtquant import xtdata

COLUMNS = (
    "time", "last", "b1p", "b1v", "a1p", "a1v", "volume", "paused",
    *(
        column
        for level in range(2, 6)
        for column in (f"b{level}p", f"b{level}v", f"a{level}p", f"a{level}v")
    ),
)
FIELDS = ["time", "lastPrice", "bidPrice", "askPrice", "bidVol", "askVol", "volume", "stockStatus"]


def _level(array, index: int = 0) -> float:
    """取盘口数组的指定档位，缺失返回 0。"""
    if array is None or len(array) <= index:
        return 0.0
    value = array[index]
    try:
        return float(value) if value is not None else 0.0
    except (TypeError, ValueError):
        return 0.0


def _trading_days(code: str, start: str, end: str) -> list[str]:
    """返回区间内的交易日列表（YYYYMMDD）。"""
    market = "SH" if code.upper().endswith(".SH") else "SZ"
    days = xtdata.get_trading_dates(market, start_time=start, end_time=end)
    return [dt.datetime.fromtimestamp(day / 1000).strftime("%Y%m%d") for day in days]


def fetch_daily(code: str, day: str) -> dict:
    """取单个交易日的 tick 原始数组。

    严禁把 ``start_time`` 与 ``end_time`` 设成不同日期：``get_market_data_ex``
    跨多日返回时数组字段会整体错位（价格串行、挂量正常），表现为大量快照的
    十档价格全部等于 ``lastPrice``。这个 bug 不会报错、行数也对，只能靠质检
    发现，所以这里直接断言拦住。

    Args:
        code: 带市场后缀的代码，如 ``159981.SZ``。
        day: 交易日，``YYYYMMDD``。

    Returns:
        列名到数值列表的字典；当日无数据时为空字典。

    Raises:
        ValueError: ``day`` 不是单个交易日。
    """
    if len(day) != 8 or not day.isdigit():
        raise ValueError(f"day 必须是单个交易日 YYYYMMDD，收到 {day!r}；跨日取数会错位")
    xtdata.download_history_data(code, period="tick", start_time=day, end_time=day)
    payload = xtdata.get_market_data_ex(
        FIELDS,
        [code],
        period="tick",
        start_time=day,
        end_time=day,
        count=-1,
        dividend_type="none",
        fill_data=False,
    )
    raw = payload.get(code)
    if raw is None or len(raw) == 0:
        return {}
    if hasattr(raw, "columns"):
        return {column: raw[column].tolist() for column in raw.columns}
    return dict(raw)


def _write_day(code: str, day: str, frame: dict, target: Path) -> int:
    """把单日行情写成回放 CSV，返回行数。"""
    times = frame.get("time") or []
    if len(times) == 0:
        return 0
    lasts = frame.get("lastPrice") or [0.0] * len(times)
    bids = frame.get("bidPrice") or [None] * len(times)
    asks = frame.get("askPrice") or [None] * len(times)
    bid_vols = frame.get("bidVol") or [None] * len(times)
    ask_vols = frame.get("askVol") or [None] * len(times)
    volumes = frame.get("volume") or [0] * len(times)
    statuses = frame.get("stockStatus") or [0] * len(times)
    target.parent.mkdir(parents=True, exist_ok=True)
    rows = 0
    with target.open("w", encoding="utf-8", newline="") as handle:
        handle.write(",".join(COLUMNS) + "\n")
        for index, stamp in enumerate(times):
            b1p = _level(bids[index])
            a1p = _level(asks[index])
            b1v = _level(bid_vols[index])
            a1v = _level(ask_vols[index])
            last = float(lasts[index] or 0.0)
            volume = int(volumes[index] or 0)
            if b1p <= 0 and a1p <= 0 and last <= 0:
                continue
            paused = 1 if int(statuses[index] or 0) in (1, 2) else 0
            depth = "".join(
                f",{_level(bids[index], level):.6f},{_level(bid_vols[index], level):.0f}"
                f",{_level(asks[index], level):.6f},{_level(ask_vols[index], level):.0f}"
                for level in range(1, 5)
            )
            handle.write(
                f"{int(stamp)},{last:.6f},{b1p:.6f},{b1v:.0f},"
                f"{a1p:.6f},{a1v:.0f},{volume},{paused}{depth}\n"
            )
            rows += 1
    return rows


def main() -> None:
    """命令行入口。"""
    parser = argparse.ArgumentParser(description="下载 MiniQMT 历史 Tick")
    parser.add_argument("--code", default="113052.SH", help="标的代码")
    parser.add_argument("--start", help="开始日期 YYYYMMDD")
    parser.add_argument("--end", help="结束日期 YYYYMMDD")
    parser.add_argument("--days", type=int, default=20, help="未指定起止时取最近 N 个交易日")
    parser.add_argument("--out-dir", type=Path, default=Path("data/113052/ticks"), help="输出目录")
    parser.add_argument("--port", type=int, default=58610, help="MiniQMT 行情端口")
    args = parser.parse_args()

    xtdata.enable_hello = False
    xtdata.connect(port=args.port)
    end = args.end or dt.date.today().strftime("%Y%m%d")
    if args.start:
        start = args.start
    else:
        lookback = dt.date.today() - dt.timedelta(days=args.days * 2 + 10)
        start = lookback.strftime("%Y%m%d")
    days = _trading_days(args.code, start, end)[-args.days :]
    if not days:
        raise SystemExit(f"{start}~{end} 没有交易日，检查日期或 QMT 交易日历")
    print(f"标的 {args.code}，交易日 {days[0]}~{days[-1]} 共 {len(days)} 天", flush=True)

    total = 0
    for day in days:
        # 逐日取再拼：跨日调用会让价格数组错位，详见 fetch_daily 的说明
        frame = fetch_daily(args.code, day)
        target = args.out_dir / f"{args.code.replace('.', '_')}_{day}.csv"
        rows = _write_day(args.code, day, frame, target)
        total += rows
        print(f"  {day}: {rows} 行 -> {target}", flush=True)
    print(f"完成，共 {total} 行，{len(days)} 个文件 -> {args.out_dir}")


if __name__ == "__main__":
    main()
