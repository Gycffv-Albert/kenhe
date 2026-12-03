"""MiniQMT 的实盘、观察和运行状态命令。"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import deque
from pathlib import Path

from qmtmm.l1.data import weighted_mid_from_levels
from qmtmm.live.gateway import QmtError, QmtGateway
from qmtmm.live.runner import LiveConfig, LiveRunner


def _setup_console() -> None:
    """将终端和重定向输出统一为 UTF-8。"""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", errors="backslashreplace")


def _runtime_directory(args) -> Path:
    """默认按标的隔离状态文件，自定义路径按原值使用。"""
    directory = Path(args.runtime_dir)
    if args.code and (len(args.code) != 6 or not args.code.isascii() or not args.code.isdigit()):
        raise QmtError(f"证券代码应为六位数字，当前输入 {args.code}")
    if args.code and directory == Path("runtime/live"):
        return directory / args.code
    return directory


def _read_yaml_settings(code: str) -> dict:
    """从 ``config/<code>/settings.local.yaml`` 取 QMT 连接参数。"""
    path = Path(f"config/{code}/settings.local.yaml")
    if not path.exists():
        return {}
    try:
        import yaml
    except ImportError:
        return {}
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8-sig")) or {}
    except Exception:  # noqa: BLE001
        return {}
    qmt = payload.get("qmt") or {}
    return {
        "qmt_path": qmt.get("path") or "",
        "account": str(qmt.get("stock_account") or ""),
        "ip": qmt.get("ip") or "127.0.0.1",
        "port": int(qmt.get("port") or 58610),
    }


def _build_config(args) -> LiveConfig:
    """合并命令行与配置文件。"""
    conf = _read_yaml_settings(args.code)
    qmt_path = args.qmt_path or conf.get("qmt_path") or ""
    account = args.account or conf.get("account") or ""
    config_path = f"config/{args.code}/settings.local.yaml"
    if not qmt_path:
        raise SystemExit(f"缺少 MiniQMT 路径。请在 {config_path} 填写 qmt.path，或传入 --qmt-path。")
    if not account:
        raise SystemExit(f"缺少资金账号。请在 {config_path} 填写 qmt.stock_account，或传入 --account。")
    return LiveConfig(
        code=args.code,
        qmt_path=qmt_path,
        account=account,
        ip=args.ip or conf.get("ip") or "127.0.0.1",
        port=int(args.port or conf.get("port") or 58610),
        params_path=args.params,
        runtime_dir=str(_runtime_directory(args)),
        interval_seconds=float(getattr(args, "interval", 3.0)),
        max_position_value=float(getattr(args, "max_position_value", 1_000_000.0)),
        max_day_loss=float(getattr(args, "max_day_loss", 20_000.0)),
        flatten_at_close=not getattr(args, "no_flatten", False),
    )


def cmd_check(args) -> int:
    """只读自检：行情、交易、账户、持仓。"""
    cfg = _build_config(args)
    gw = QmtGateway(cfg.qmt_path, cfg.account, cfg.ip, cfg.port)
    print(f"{cfg.code} | 正在自检 MiniQMT 连接 {cfg.ip}:{cfg.port}")
    gw.connect()
    try:
        print("  行情连接成功")
        tick = gw.tick(cfg.code)
        print(
            f"  买一 {tick['bid']:.3f} × {tick['bid_vol']:.0f} 手"
            f"  卖一 {tick['ask']:.3f} × {tick['ask_vol']:.0f} 手"
            f"  最新成交价 {tick['last']:.3f}"
        )
        asset = gw.asset()
        print(f"  账户权益   {asset['total']:.2f}  可用 {asset['cash']:.2f}")
        pos = gw.position(cfg.code)
        print(f"  持仓       {pos.volume:.0f} 份  可卖 {pos.available:.0f} 份")
        orders = gw.open_orders(cfg.code)
        print(f"  在途委托   {len(orders)} 笔")
    finally:
        gw.close()
    print("MiniQMT 自检通过。")
    return 0


def cmd_run(args) -> int:
    """启动实盘策略循环。"""
    cfg = _build_config(args)
    print("=" * 56)
    print(f"  {cfg.code} | 实盘启动，将向 MiniQMT 提交真实委托。")
    print(f"  账户 {cfg.account}  日亏损上限 {cfg.max_day_loss:,.0f} 元")
    print("  Ctrl+C 停止策略，确认撤单后保留持仓；panic 会撤单清仓。")
    print("=" * 56)
    return LiveRunner(cfg).run()


def cmd_probe(args) -> int:
    """取若干拍真实行情，生成报价并打印，绝不下单。

    用来在开盘前或盘中确认「策略在真实盘口上会报什么价」，不碰委托。
    """
    from datetime import datetime as _dt

    import numpy as np

    from qmtmm.l1 import Snapshot

    cfg = _build_config(args)
    runner = LiveRunner(cfg)
    runner.prepare()
    gw = QmtGateway(cfg.qmt_path, cfg.account, cfg.ip, cfg.port)
    gw.connect()
    cfg_obj = runner.mm.config
    print(
        f"参数  IRA {cfg_obj.ira}  库存参考 {cfg_obj.target_lots:.0f} 手  "
        f"盘口参与率 {cfg_obj.max_participation:.0%}  多层轮换 {cfg_obj.hold_snapshots} 拍  "
        f"重挂阈值 {cfg_obj.reprice_ticks} tick  "
        f"名义单笔 {cfg_obj.order_value or 0:.0f} 元  "
        f"尾盘窗口 {cfg_obj.eod_reduce_minutes:.0f} 分钟  加仓系数 {cfg_obj.eod_bid_scale:.2f}"
    )
    print(f"{'时刻':>9s} {'买一':>8s} {'卖一':>8s} {'中价':>8s} | {'目标买':>8s} {'目标卖':>8s} {'手数':>10s}")
    try:
        for _ in range(args.rounds):
            tick = gw.tick(cfg.code)
            now = _dt.now()
            tod = now.hour * 3600 + now.minute * 60 + now.second
            bid_px = np.array(tick["bid_px"][:5], dtype=float) if tick["bid_px"] else None
            ask_px = np.array(tick["ask_px"][:5], dtype=float) if tick["ask_px"] else None
            bid_sz = np.array(tick["bid_sz"][:5], dtype=float) if tick["bid_sz"] else None
            ask_sz = np.array(tick["ask_sz"][:5], dtype=float) if tick["ask_sz"] else None
            mid = (tick["bid"] + tick["ask"]) / 2.0
            if (
                bid_px is not None
                and ask_px is not None
                and bid_sz is not None
                and ask_sz is not None
            ):
                depth_mid = weighted_mid_from_levels(
                    bid_px[:, None],
                    ask_px[:, None],
                    bid_sz[:, None],
                    ask_sz[:, None],
                )[0]
                if np.isfinite(depth_mid):
                    mid = float(depth_mid)
            snap = Snapshot(
                ts=tick["ts"] if tick["ts"] > 1e9 else time.time(),
                bid=tick["bid"],
                ask=tick["ask"],
                bid_vol=tick["bid_vol"],
                ask_vol=tick["ask_vol"],
                last=tick["last"] or tick["bid"],
                cum_vol=tick["volume"],
                tod=float(tod),
                bid_px=bid_px,
                ask_px=ask_px,
                bid_sz=bid_sz,
                ask_sz=ask_sz,
            )
            runner.mm.update(snap)
            if runner.mm.ready:
                quote = runner.mm.quote(position=0.0, sellable_lots=0.0)
                bid_txt = f"{quote.bid_price:.3f}" if quote.bid_price else "-"
                ask_txt = f"{quote.ask_price:.3f}" if quote.ask_price else "-"
                print(
                    f"{now:%H:%M:%S} {tick['bid']:8.3f} {tick['ask']:8.3f} {mid:8.4f} | "
                    f"{bid_txt:>8s} {ask_txt:>8s} {quote.bid_lots:5.0f}/{quote.ask_lots:<5.0f}"
                )
            else:
                print(f"{now:%H:%M:%S} {tick['bid']:8.3f} {tick['ask']:8.3f} {mid:8.4f} | 缓冲不足，等待下一拍")
            time.sleep(args.interval)
    finally:
        gw.close()
    return 0


_STATUS_LABELS = {
    "code": "证券代码",
    "mode": "运行模式",
    "started_at": "启动时间",
    "updated_at": "更新时间",
    "stopped": "运行状态",
    "stop_reason": "退出原因",
    "rounds": "循环次数",
    "quotes": "报价次数",
    "orders_sent": "已发委托数",
    "cancels": "已发撤单数",
    "position_lots": "持仓（手）",
    "sellable_lots": "可卖（手）",
    "target_bid": "目标买价",
    "target_ask": "目标卖价",
    "last_error": "最近错误",
}


def cmd_status(args) -> int:
    """读取本地运行状态。"""
    path = _runtime_directory(args) / "status.json"
    if not path.is_file():
        print(f"暂无运行状态。状态文件 {path}")
        return 1
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError:
        print("状态文件正在更新或内容不完整，请稍后再查。", file=sys.stderr)
        return 1
    if not isinstance(payload, dict):
        print("状态文件格式不正确。", file=sys.stderr)
        return 1
    for key, value in payload.items():
        if key == "mode" and value == "live":
            value = "实盘"
        elif key == "stopped":
            value = "已停止" if value else "运行中"
        print(f"  {_STATUS_LABELS.get(key, key)}  {'—' if value in (None, '') else value}")
    return 0


def cmd_stop(args) -> int:
    """通过本地标记请求策略停止。"""
    runtime = _runtime_directory(args)
    runtime.mkdir(parents=True, exist_ok=True)
    (runtime / "stop.flag").write_text("stop\n", encoding="utf-8")
    print(f"{args.code} | 已发送停止请求。用 status 查看退出结果。")
    return 0


def cmd_log(args) -> int:
    """以 UTF-8 读取最近的策略日志。"""
    if args.tail < 0:
        print("日志行数必须是非负整数。", file=sys.stderr)
        return 2
    path = _runtime_directory(args) / "run.log"
    if not path.is_file():
        print(f"暂无策略日志。日志文件 {path}")
        return 0
    with path.open(encoding="utf-8-sig", errors="replace") as handle:
        for line in deque(handle, maxlen=args.tail):
            print(line.rstrip("\r\n"))
    return 0


def cmd_panic(args) -> int:
    """通知持锁策略紧急停止，或取得锁后独立清理。"""
    return LiveRunner(_build_config(args)).request_panic()


def main(argv: list[str] | None = None) -> int:
    """运行指定的 MiniQMT 控制台命令。"""
    _setup_console()
    parser = argparse.ArgumentParser(prog="qmtmm.live", description="MiniQMT 做市控制台")
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("code", help="六位代码，如 159981")
        p.add_argument("--qmt-path", default=None, help="MiniQMT userdata_mini 目录")
        p.add_argument("--account", default=None, help="资金账号")
        p.add_argument("--ip", default=None)
        p.add_argument("--port", type=int, default=None)
        p.add_argument("--runtime-dir", default="runtime/live")
        p.add_argument("--params", default="reports/derived_params.json", help="推导出的参数文件")

    p_check = sub.add_parser("check", help="连通性自检（只读）")
    common(p_check)
    p_check.set_defaults(func=cmd_check)

    p_run = sub.add_parser("run", help="启动策略循环")
    common(p_run)
    p_run.add_argument("--live", action="store_true", required=True, help="明确使用实盘交易")
    p_run.add_argument("--interval", type=float, default=3.0, help="循环间隔秒")
    p_run.add_argument("--max-position-value", type=float, default=1_000_000.0)
    p_run.add_argument("--max-day-loss", type=float, default=20_000.0)
    p_run.add_argument("--no-flatten", action="store_true", help="14:57 收盘时也不强制清仓")
    p_run.set_defaults(func=cmd_run)

    p_st = sub.add_parser("status", help="查看运行状态")
    p_st.add_argument("code", nargs="?", default=None)
    p_st.add_argument("--runtime-dir", default="runtime/live")
    p_st.set_defaults(func=cmd_status)

    p_stop = sub.add_parser("stop", help="向该标的发送停止请求")
    p_stop.add_argument("code", help="六位证券代码")
    p_stop.add_argument("--runtime-dir", default="runtime/live")
    p_stop.set_defaults(func=cmd_stop)

    p_log = sub.add_parser("log", help="查看最近的策略日志")
    p_log.add_argument("code", help="六位证券代码")
    p_log.add_argument("--runtime-dir", default="runtime/live")
    p_log.add_argument("--tail", type=int, metavar="行数", default=40, help="显示最后几行，默认 40")
    p_log.set_defaults(func=cmd_log)

    p_pb = sub.add_parser("probe", help="只读探针：打印策略会报的价，不下单")
    common(p_pb)
    p_pb.add_argument("--rounds", type=int, default=5, help="取样拍数")
    p_pb.add_argument("--interval", type=float, default=3.0)
    p_pb.set_defaults(func=cmd_probe)

    p_pn = sub.add_parser("panic", help="停止报价、确认撤单后提交清仓单")
    common(p_pn)
    p_pn.set_defaults(func=cmd_panic)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except KeyboardInterrupt:
        print("\n已中断")
        return 130
    except QmtError as exc:
        print(f"QMT 错误：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
