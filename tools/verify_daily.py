"""用 xtquant 日线交叉验证 tick 推算的日均成交量与成交额。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from qmtmm.l1 import spec_for
from qmtmm.l1.data import load_period

CODES = {"159981": "159981.SZ", "159980": "159980.SZ", "159985": "159985.SZ"}


def fetch_daily(code: str, start: str, end: str) -> pd.DataFrame:
    """取日线（volume 手 / amount 元）。"""
    from xtquant import xtdata

    xtdata.download_history_data(code, "1d", start, end)
    payload = xtdata.get_market_data_ex(
        ["volume", "amount", "close"], [code], period="1d", start_time=start, end_time=end
    )
    frame = payload.get(code)
    if frame is None or len(frame) == 0:
        raise SystemExit(f"{code} 日线为空")
    frame = frame.copy()
    frame.index = pd.to_datetime(frame.index, format="%Y%m%d")
    return frame


def main() -> None:
    from xtquant import xtdata

    try:
        xtdata.connect(port=58610)
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"行情连不上：{exc}")

    print("%-8s %5s %14s %14s %14s %14s %10s" % (
        "标的", "天数", "日线均量(手)", "tick均量(手)", "日线均额(万)", "tick均额(万)", "偏差"))
    for symbol, code in CODES.items():
        spec = spec_for(symbol)
        books = load_period(f"data/{symbol}/ticks", spec)
        start = books[0].day.replace("-", "")
        end = books[-1].day.replace("-", "")

        daily = fetch_daily(code, start, end)
        # 只保留 tick 覆盖到的交易日，避免区间错位
        days = {pd.Timestamp(b.day) for b in books}
        daily = daily[daily.index.isin(days)]
        if daily.empty:
            print(f"{symbol}  日线与 tick 日期不重叠")
            continue

        vol_d = float(np.median(daily["volume"].to_numpy(dtype=float)))
        amt_d = float(np.median(daily["amount"].to_numpy(dtype=float))) / 1e4

        vol_t = float(np.median([b.cum_vol[-1] for b in books])) / spec.lot
        amt_t = float(np.median([(b.volume * b.last).sum() for b in books])) / 1e4

        print("%-8s %5d %14.0f %14.0f %14.0f %14.0f %9.1f%%" % (
            symbol, len(daily), vol_d, vol_t, amt_d, amt_t,
            (vol_t / vol_d - 1) * 100 if vol_d else 0))
        print("       日线首末 %s ~ %s   close %.3f" % (
            daily.index[0].date(), daily.index[-1].date(),
            float(daily["close"].iloc[-1])))


if __name__ == "__main__":
    main()
