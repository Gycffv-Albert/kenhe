"""盘中行情探针：轮询 get_full_tick，确认上游是否在推 tick。

用法（在 qmtmm_live_20261202 目录下）：
    .\.venv\Scripts\python.exe tools\live_probe.py --seconds 10
    .\.venv\Scripts\python.exe tools\live_probe.py --codes 159981.SZ 159980.SZ --seconds 30 --interval 1
"""

from __future__ import annotations

import argparse
import time
from datetime import datetime

from xtquant import xtdata


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="轮询 get_full_tick 验证行情推送")
    p.add_argument("--codes", nargs="+", default=["159981.SZ", "159980.SZ", "159985.SZ"])
    p.add_argument("--seconds", type=float, default=10.0)
    p.add_argument("--interval", type=float, default=1.0)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    xtdata.enable_hello = False

    print(f"代码 {args.codes}")
    print(f"轮询 {args.seconds:.0f}s / 间隔 {args.interval:.1f}s")
    print(f"{'时刻':>9s}  " + "  ".join(f"{c.split('.')[0]:>16s}" for c in args.codes))

    stats = {c: {"n": 0, "ts": set(), "last": None} for c in args.codes}
    deadline = time.time() + args.seconds

    while time.time() < deadline:
        snap = xtdata.get_full_tick(args.codes) or {}
        cells = []
        for code in args.codes:
            raw = snap.get(code)
            if not raw:
                cells.append(f"{'空':>16s}")
                continue
            last = float(raw.get("lastPrice") or 0.0)
            bid = (raw.get("bidPrice") or [0])[0]
            ask = (raw.get("askPrice") or [0])[0]
            ts = int(raw.get("time") or 0)
            st = stats[code]
            st["n"] += 1
            st["ts"].add(ts)
            st["last"] = last
            stamp = datetime.fromtimestamp(ts / 1000).strftime("%H:%M:%S") if ts else "--:--:--"
            cells.append(f"{last:7.3f} {bid:.3f}/{ask:.3f} {stamp}")
        print(f"{datetime.now():%H:%M:%S}  " + "  ".join(cells), flush=True)
        time.sleep(args.interval)

    print("\n汇总:")
    bad = 0
    for code in args.codes:
        st = stats[code]
        span = sorted(st["ts"])
        rng = f"{span[0]} -> {span[-1]}" if span else "无"
        print(f"  {code}: {st['n']} 拍有数据, {len(st['ts'])} 个不同快照时间, 时间戳 {rng}, last={st['last']}")
        if not span:
            bad += 1

    if bad:
        print(f"\n{bad} 个标的全程无数据：先确认代码后缀，再确认 QMT 客户端已登录且行情段不是闭市状态。")
    else:
        print("\n全部标的有推送，行情链路正常。")
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
