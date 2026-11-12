"""Command-line entry points."""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

from .config import (
    DEFAULT_METADATA,
    DEFAULT_NO_HEDGE_SOURCE,
    DEFAULT_OUTPUT,
    DEFAULT_PCF,
    DEFAULT_SOURCE,
    RuntimeConfig,
)
from .engine import RuntimeEngine
from .feeds import QmtFeed, ReplayFeed, load_contract_metadata
from .models import RuntimeLogger


LIVE_CONFIRMATION = "I_UNDERSTAND_LIVE_TRADING"


def _base_runtime(args: argparse.Namespace, output_name: str) -> RuntimeConfig:
    no_hedge = args.command in ("qmt-nohedge", "qmt-nohedge-live")
    return RuntimeConfig(
        strategy_path=Path(args.strategy).resolve(),
        pcf_path=Path(args.pcf).resolve(),
        metadata_path=Path(args.metadata).resolve(),
        output_dir=Path(args.output).resolve(),
        starting_cash=float(args.capital),
        execution_mode=str(args.execution_mode),
        qmt_path=str(getattr(args, "qmt_path", "") or ""),
        stock_account_id=str(getattr(args, "stock_account", "") or ""),
        futures_account_id=str(getattr(args, "futures_account", "") or ""),
        qmt_ip=str(getattr(args, "qmt_ip", "127.0.0.1")),
        qmt_port=int(getattr(args, "qmt_port", 58610)),
        require_pcf=not no_hedge,
        require_metadata=not no_hedge,
    )


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--strategy", default=str(DEFAULT_SOURCE))
    parser.add_argument("--pcf", default=str(DEFAULT_PCF))
    parser.add_argument("--metadata", default=str(DEFAULT_METADATA))
    parser.add_argument("--capital", type=float, default=10_000_000.0)
    parser.add_argument(
        "--execution-mode",
        choices=("queue", "touch", "immediate"),
        default="queue",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mm159981",
        description="159981 JoinQuant/local/QMT runtime",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    replay = sub.add_parser("replay", help="local Tick replay")
    _add_common(replay)
    replay.add_argument("--data-dir", required=True)
    replay.add_argument("--start", default="")
    replay.add_argument("--end", default="")
    replay.add_argument("--output", default=str(DEFAULT_OUTPUT / "replay"))

    paper = sub.add_parser("qmt-paper", help="QMT market data + internal paper account")
    _add_common(paper)
    paper.add_argument("--qmt-ip", default="127.0.0.1")
    paper.add_argument("--qmt-port", type=int, default=58610)
    paper.add_argument("--output", default=str(DEFAULT_OUTPUT / "qmt_paper"))
    paper.add_argument("--duration-seconds", type=float, default=None)
    paper.add_argument("--stop-at", default="15:30")

    nohedge = sub.add_parser(
        "qmt-nohedge",
        help="QMT ETF-only market making without futures or PCF",
    )
    _add_common(nohedge)
    nohedge.set_defaults(strategy=str(DEFAULT_NO_HEDGE_SOURCE))
    nohedge.add_argument("--qmt-ip", default="127.0.0.1")
    nohedge.add_argument("--qmt-port", type=int, default=58610)
    nohedge.add_argument("--output", default=str(DEFAULT_OUTPUT / "qmt_nohedge"))
    nohedge.add_argument("--duration-seconds", type=float, default=None)
    nohedge.add_argument("--stop-at", default="15:30")

    nohedge_live = sub.add_parser(
        "qmt-nohedge-live",
        help="QMT xtdata + xttrader live ETF-only market making",
    )
    _add_common(nohedge_live)
    nohedge_live.set_defaults(strategy=str(DEFAULT_NO_HEDGE_SOURCE))
    nohedge_live.add_argument("--qmt-ip", default="127.0.0.1")
    nohedge_live.add_argument("--qmt-port", type=int, default=58610)
    nohedge_live.add_argument("--qmt-path", required=True)
    nohedge_live.add_argument("--stock-account", required=True)
    nohedge_live.add_argument("--live-confirm", required=True)
    nohedge_live.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT / "qmt_nohedge_live"),
    )
    nohedge_live.add_argument("--duration-seconds", type=float, default=None)
    nohedge_live.add_argument("--stop-at", default="15:30")

    live = sub.add_parser("qmt-live", help="QMT market data + live orders")
    _add_common(live)
    live.add_argument("--qmt-ip", default="127.0.0.1")
    live.add_argument("--qmt-port", type=int, default=58610)
    live.add_argument("--qmt-path", required=True)
    live.add_argument("--stock-account", required=True)
    live.add_argument("--futures-account", required=True)
    live.add_argument("--live-confirm", required=True)
    live.add_argument("--output", default=str(DEFAULT_OUTPUT / "qmt_live"))
    live.add_argument("--duration-seconds", type=float, default=None)
    live.add_argument("--stop-at", default="15:30")

    check = sub.add_parser("check", help="check package and QMT data connectivity")
    check.add_argument("--qmt-ip", default="127.0.0.1")
    check.add_argument("--qmt-port", type=int, default=58610)
    return parser


def _parse_time(value: str) -> dt.time:
    hour, minute = [int(part) for part in value.split(":")]
    return dt.time(hour, minute)


def _run_replay(args: argparse.Namespace) -> dict:
    config = _base_runtime(args, "replay")
    logger = RuntimeLogger()
    feed = ReplayFeed(
        Path(args.data_dir),
        start_date=args.start or None,
        end_date=args.end or None,
        contract_metadata=load_contract_metadata(config.metadata_path),
        logger=logger,
    )
    engine = RuntimeEngine(config, feed, live=False, logger=logger)
    try:
        return engine.run_replay()
    finally:
        engine.close()


def _run_qmt(args: argparse.Namespace, *, live: bool) -> dict:
    if live and args.live_confirm != LIVE_CONFIRMATION:
        raise SystemExit(
            "live trading refused: pass --live-confirm %s" % LIVE_CONFIRMATION
        )
    config = _base_runtime(args, "qmt_live" if live else "qmt_paper")
    logger = RuntimeLogger()
    feed = QmtFeed(ip=args.qmt_ip, port=args.qmt_port, logger=logger)
    engine = RuntimeEngine(config, feed, live=live, logger=logger)
    try:
        return engine.run_live(
            max_seconds=args.duration_seconds,
            stop_at=_parse_time(args.stop_at) if args.stop_at else None,
        )
    finally:
        engine.close()


def _check(args: argparse.Namespace) -> dict:
    from xtquant import xtdata

    xtdata.enable_hello = False
    xtdata.connect(port=args.qmt_port)
    tick = xtdata.get_full_tick(["159981.SZ"]).get("159981.SZ")
    result = {
        "package": "mm159981_runtime",
        "qmt_connected": True,
        "etf_tick_available": bool(tick),
        "etf_last_price": float((tick or {}).get("lastPrice") or 0.0),
        "pcf": str(DEFAULT_PCF),
        "pcf_exists": DEFAULT_PCF.is_file(),
        "metadata": str(DEFAULT_METADATA),
        "metadata_exists": DEFAULT_METADATA.is_file(),
    }
    return result


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "replay":
        result = _run_replay(args)
    elif args.command in ("qmt-paper", "qmt-nohedge"):
        result = _run_qmt(args, live=False)
    elif args.command in ("qmt-live", "qmt-nohedge-live"):
        result = _run_qmt(args, live=True)
    else:
        result = _check(args)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
