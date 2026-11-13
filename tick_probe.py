"""Tick 行情探针：订阅 159981.SZ 并打印原始行情 dict。

用法：uv run python tick_probe.py

注意 xtdata.subscribe_quote 的签名：
    subscribe_quote(stock_code, period='1d', start_time='', end_time='', count=0, callback=None)
- stock_code 是单个代码字符串，不是列表；
- period 必须显式传 "tick"，默认是 "1d"（日线）；
- 回调必须通过 callback= 传入，形如 {code: [tick_dict, ...]}。
"""

import time
from typing import Any

from loguru import logger
from xtquant import xtdata

CODES = ["159981.SZ"]


def on_quote(payload: Any) -> None:
    """行情回调：直接输出原始 dict 数据，payload 为 {code: [tick_dict, ...]}。"""
    logger.info(f"{payload}")


def subscribe(codes: list[str]) -> dict[str, int]:
    """逐个订阅代码，返回 {code: 订阅号}。"""
    subscriptions: dict[str, int] = {}
    for code in codes:
        subscription_id = xtdata.subscribe_quote(
            code,
            period="tick",
            callback=on_quote,
        )
        if subscription_id is None:
            logger.error("订阅失败 {}", code)
            continue
        subscriptions[code] = subscription_id
        logger.info("订阅成功 {} id={}", code, subscription_id)
    return subscriptions


def main() -> None:
    """订阅行情并阻塞，Ctrl+C 退出时取消全部订阅。"""
    xtdata.enable_hello = False
    subscriptions = subscribe(CODES)
    if not subscriptions:
        raise SystemExit("没有任何订阅成功")
    try:
        # 阻塞主线程，让行情回调持续运行（替代原来的 while True 忙循环）
        xtdata.run()
    except KeyboardInterrupt:
        logger.info("收到中断，准备退出")
    finally:
        for code, subscription_id in subscriptions.items():
            xtdata.unsubscribe_quote(subscription_id)
            logger.info("取消订阅 {} id={}", code, subscription_id)
        time.sleep(0.1)


if __name__ == "__main__":
    main()
