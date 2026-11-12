"""命令行入口。"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Annotated, Any

import typer

from .dashboard import PnLDashboardServer
from .engine import RuntimeEngine
from .feeds import QmtFeed, ReplayFeed, load_contract_metadata
from .models import RuntimeLogger
from .settings import ExecutionMode, Settings
from .symbols import jq_to_qmt

APP_NAME = "etfmm"
LIVE_CONFIRMATION = "I_UNDERSTAND_LIVE_TRADING"
CONFIG_HELP = (
    "YAML 配置文件；默认合并 config/settings.yaml 和 config/settings.local.yaml。"
)


ConfigOption = Annotated[Path | None, typer.Option("--config", help=CONFIG_HELP)]
StrategyOption = Annotated[
    Path | None,
    typer.Option("--strategy", help="JoinQuant 兼容策略模块路径。"),
]
MetadataOption = Annotated[
    Path | None,
    typer.Option("--metadata", help="合约元数据 CSV 文件。"),
]
PcfOption = Annotated[
    Path | None,
    typer.Option("--pcf", help="对冲策略使用的 PCF CSV 文件。"),
]
CapitalOption = Annotated[
    float | None,
    typer.Option("--capital", min=0.01, help="初始资金或账户报告权益。"),
]
ExecutionModeOption = Annotated[
    ExecutionMode | None,
    typer.Option("--execution-mode", help="模拟成交模型。"),
]
QmtIpOption = Annotated[
    str | None,
    typer.Option("--qmt-ip", help="MiniQMT 行情服务地址。"),
]
QmtPortOption = Annotated[
    int | None,
    typer.Option("--qmt-port", min=1, max=65535, help="MiniQMT 行情服务端口。"),
]
DurationOption = Annotated[
    float | None,
    typer.Option(
        "--duration-seconds",
        min=0.0,
        help="运行指定秒数后停止；省略时运行到市场停止时间。",
    ),
]
StopAtOption = Annotated[
    str | None,
    typer.Option("--stop-at", help="本地停止时间，格式为 HH:MM 或 HH:MM:SS。"),
]
OutputOption = Annotated[
    Path | None,
    typer.Option("--output", help="运行时输出文件目录。"),
]
QmtPathOption = Annotated[
    Path | None,
    typer.Option("--qmt-path", help="MiniQMT 的 userdata_mini 目录。"),
]
StockAccountOption = Annotated[
    str | None,
    typer.Option("--stock-account", help="策略专用的 QMT 股票账户号。"),
]
FuturesAccountOption = Annotated[
    str | None,
    typer.Option("--futures-account", help="QMT 期货账户号。"),
]
LiveConfirmOption = Annotated[
    str,
    typer.Option("--live-confirm", help="实盘交易确认口令。"),
]
DashboardOption = Annotated[
    bool | None,
    typer.Option("--dashboard/--no-dashboard", help="启用或关闭 PnL 网页监控。"),
]
DashboardHostOption = Annotated[
    str | None,
    typer.Option("--dashboard-host", help="PnL 网页监听地址。"),
]
DashboardPortOption = Annotated[
    int | None,
    typer.Option("--dashboard-port", min=1, max=65535, help="PnL 网页监听端口。"),
]


app = typer.Typer(
    name=APP_NAME,
    help="JoinQuant 兼容 ETF 策略的回放、本地模拟和 MiniQMT 运行入口。",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
    rich_markup_mode=None,
)


def _load_settings(
    config: Path | None,
    *,
    execution_mode: ExecutionMode | None = None,
    capital: float | None = None,
    output: Path | None = None,
    strategy: Path | None = None,
    pcf: Path | None = None,
    metadata: Path | None = None,
    qmt_ip: str | None = None,
    qmt_port: int | None = None,
    qmt_path: Path | None = None,
    stock_account: str | None = None,
    futures_account: str | None = None,
    dashboard_enabled: bool | None = None,
    dashboard_host: str | None = None,
    dashboard_port: int | None = None,
) -> Settings:
    """将命令行参数转换为配置覆盖项并加载设置。

    Args:
        config: 显式 YAML 配置文件。
        execution_mode: 模拟成交模式。
        capital: 初始资金或账户报告权益。
        output: 运行时输出目录。
        strategy: 策略模块路径。
        pcf: PCF 文件路径。
        metadata: 合约元数据文件路径。
        qmt_ip: MiniQMT 行情服务地址。
        qmt_port: MiniQMT 行情服务端口。
        qmt_path: MiniQMT 数据目录。
        stock_account: 股票账户号。
        futures_account: 期货账户号。
        dashboard_enabled: 是否启用 PnL 网页监控。
        dashboard_host: PnL 网页监听地址。
        dashboard_port: PnL 网页监听端口。

    Returns:
        合并命令行覆盖项后的完整配置。
    """
    runtime: dict[str, Any] = {}
    qmt: dict[str, Any] = {}
    dashboard: dict[str, Any] = {}
    if execution_mode is not None:
        runtime["execution_mode"] = execution_mode.value
    if capital is not None:
        runtime["starting_cash"] = capital
    if output is not None:
        runtime["output_dir"] = str(output.resolve())
    if strategy is not None:
        runtime["strategy_module"] = str(strategy.resolve())
    if pcf is not None:
        runtime["pcf_path"] = str(pcf.resolve())
    if metadata is not None:
        runtime["metadata_path"] = str(metadata.resolve())
    if qmt_ip is not None:
        qmt["ip"] = qmt_ip
    if qmt_port is not None:
        qmt["port"] = qmt_port
    if qmt_path is not None:
        qmt["path"] = str(qmt_path)
    if stock_account is not None:
        qmt["stock_account"] = stock_account
    if futures_account is not None:
        qmt["futures_account"] = futures_account
    if dashboard_enabled is not None:
        dashboard["enabled"] = dashboard_enabled
    if dashboard_host is not None:
        dashboard["host"] = dashboard_host
    if dashboard_port is not None:
        dashboard["port"] = dashboard_port
    overrides: dict[str, Any] = {}
    if runtime:
        overrides["runtime"] = runtime
    if qmt:
        overrides["qmt"] = qmt
    if dashboard:
        overrides["dashboard"] = dashboard
    return Settings.load(config, overrides)


def _parse_stop_at(value: str | None, fallback: dt.time) -> dt.time:
    """解析停止时间，未提供时使用配置默认值。

    Args:
        value: ``HH:MM`` 或 ``HH:MM:SS`` 格式的停止时间。
        fallback: 未提供停止时间时使用的默认值。

    Returns:
        解析后的本地时间。

    Raises:
        typer.BadParameter: 停止时间格式无效时抛出。
    """
    if not value:
        return fallback
    try:
        return dt.time.fromisoformat(value)
    except ValueError as exc:
        raise typer.BadParameter(
            "请使用 HH:MM 或 HH:MM:SS 格式",
            param_hint="--stop-at",
        ) from exc


def _require_live_confirmation(value: str) -> None:
    """校验实盘交易确认口令。

    Args:
        value: 用户传入的确认口令。

    Raises:
        typer.BadParameter: 确认口令不匹配时抛出。
    """
    if value != LIVE_CONFIRMATION:
        raise typer.BadParameter(
            f"请传入 --live-confirm {LIVE_CONFIRMATION}",
            param_hint="--live-confirm",
        )


def _run_replay(
    settings: Settings,
    *,
    data_dir: Path,
    start: str,
    end: str,
) -> dict[str, Any]:
    """执行本地 Tick 文件回放。

    Args:
        settings: 本次运行配置。
        data_dir: Tick 文件目录。
        start: 起始日期。
        end: 结束日期。

    Returns:
        回放结果摘要。
    """
    logger = RuntimeLogger(path=settings.runtime.log_dir / "strategy_log.txt")
    logger.info(
        "RUNTIME_CLI 启动回放 data_dir=%s start=%s end=%s capital=%.2f "
        "execution_mode=%s output=%s",
        data_dir,
        start or "-",
        end or "-",
        settings.runtime.starting_cash,
        settings.runtime.execution_mode.value,
        settings.runtime.output_dir,
    )
    feed = ReplayFeed(
        data_dir,
        start_date=start or None,
        end_date=end or None,
        contract_metadata=load_contract_metadata(settings.runtime.metadata_path),
        logger=logger,
        settings=settings.feed,
    )
    engine = RuntimeEngine(settings, feed, live=False, logger=logger)
    try:
        return engine.run_replay()
    finally:
        engine.close()


def _run_qmt(
    settings: Settings,
    *,
    command: str,
    live: bool,
    duration_seconds: float | None,
    stop_at: str | None,
    require_pcf: bool,
) -> dict[str, Any]:
    """执行 QMT 行情驱动的模拟或实盘运行。

    Args:
        settings: 本次运行配置。
        command: 启动的 CLI 子命令名称。
        live: 是否连接并提交真实委托。
        duration_seconds: 最长运行秒数。
        stop_at: 本地停止时间。
        require_pcf: 是否要求 PCF 文件。

    Returns:
        实盘或模拟运行结果摘要。
    """
    logger = RuntimeLogger(path=settings.runtime.log_dir / "strategy_log.txt")
    logger.info(
        "RUNTIME_CLI 启动命令 command=%s live=%s capital=%.2f execution_mode=%s "
        "qmt_ip=%s qmt_port=%s stop_at=%s duration_seconds=%s output=%s",
        command,
        live,
        settings.runtime.starting_cash,
        settings.runtime.execution_mode.value,
        settings.qmt.ip,
        settings.qmt.port,
        stop_at or settings.runtime.stop_at,
        duration_seconds if duration_seconds is not None else "-",
        settings.runtime.output_dir,
    )
    feed = QmtFeed(
        ip=settings.qmt.ip,
        port=settings.qmt.port,
        logger=logger,
        settings=settings.feed,
    )
    engine = RuntimeEngine(
        settings,
        feed,
        live=live,
        logger=logger,
        require_pcf=require_pcf,
        require_metadata=require_pcf,
    )
    dashboard: PnLDashboardServer | None = None
    if settings.dashboard.enabled:
        dashboard = PnLDashboardServer(
            engine.dashboard_snapshot,
            host=settings.dashboard.host,
            port=settings.dashboard.port,
            refresh_seconds=settings.dashboard.refresh_seconds,
            open_browser=settings.dashboard.open_browser,
            message_callback=logger.info,
        )
        try:
            dashboard.start()
        except Exception as exc:
            logger.error(
                "DASHBOARD_START_FAILED host=%s port=%s error=%s",
                settings.dashboard.host,
                settings.dashboard.port,
                exc,
            )
            dashboard = None
    try:
        try:
            return engine.run_live(
                max_seconds=duration_seconds,
                stop_at=_parse_stop_at(stop_at, settings.runtime.stop_at),
            )
        except BaseException as exc:
            engine.mark_error(exc)
            raise
    finally:
        if dashboard is not None:
            dashboard.stop()
        engine.close()


def _check_connection(settings: Settings) -> dict[str, Any]:
    """检查 QMT 行情连接和 ETF Tick 可用性。

    Args:
        settings: 本次检查使用的配置。

    Returns:
        连接状态、ETF 最新价和文件可用性。
    """
    from xtquant import xtdata

    xtdata.enable_hello = False
    if settings.qmt.ip and settings.qmt.ip != "127.0.0.1":
        xtdata.connect(ip=settings.qmt.ip, port=settings.qmt.port)
    else:
        xtdata.connect(port=settings.qmt.port)
    etf_qmt = jq_to_qmt(settings.strategy.etf)
    tick = xtdata.get_full_tick([etf_qmt]).get(etf_qmt)
    runtime = settings.runtime
    return {
        "package": "etfmm",
        "qmt_connected": True,
        "etf_code": etf_qmt,
        "etf_tick_available": bool(tick),
        "etf_last_price": float((tick or {}).get("lastPrice") or 0.0),
        "pcf": str(runtime.pcf_path),
        "pcf_exists": runtime.pcf_path.is_file(),
        "metadata": str(runtime.metadata_path),
        "metadata_exists": runtime.metadata_path.is_file(),
    }


def _echo_result(result: dict[str, Any]) -> None:
    """以 UTF-8 友好格式输出 JSON 结果。

    Args:
        result: 待输出的结果字典。
    """
    typer.echo(json.dumps(result, ensure_ascii=False, indent=2))


@app.command("replay", help="回放本地 QMT 风格 Tick 文件。")
def replay(
    data_dir: Annotated[
        Path,
        typer.Option(
            "--data-dir",
            exists=True,
            file_okay=False,
            resolve_path=True,
            help="包含 .parquet、.csv 或 .jsonl Tick 文件的目录。",
        ),
    ],
    config: ConfigOption = None,
    strategy: StrategyOption = None,
    pcf: PcfOption = None,
    metadata: MetadataOption = None,
    capital: CapitalOption = None,
    execution_mode: ExecutionModeOption = None,
    start: Annotated[
        str, typer.Option("--start", help="起始日期，格式为 YYYYMMDD。")
    ] = "",
    end: Annotated[str, typer.Option("--end", help="结束日期，格式为 YYYYMMDD。")] = "",
    output: OutputOption = None,
) -> None:
    """回放本地 Tick 数据并输出结果摘要。

    Args:
        data_dir: Tick 文件目录。
        config: 显式 YAML 配置文件。
        strategy: 策略模块路径。
        pcf: PCF 文件路径。
        metadata: 合约元数据文件路径。
        capital: 初始资金。
        execution_mode: 模拟成交模式。
        start: 起始日期。
        end: 结束日期。
        output: 输出目录。
    """
    settings = _load_settings(
        config,
        execution_mode=execution_mode,
        capital=capital,
        output=output,
        strategy=strategy,
        pcf=pcf,
        metadata=metadata,
    )
    _echo_result(
        _run_replay(
            settings,
            data_dir=data_dir,
            start=start,
            end=end,
        )
    )


@app.command("qmt-paper", help="使用 QMT 行情和内置模拟账户运行。")
def qmt_paper(
    config: ConfigOption = None,
    strategy: StrategyOption = None,
    pcf: PcfOption = None,
    metadata: MetadataOption = None,
    capital: CapitalOption = None,
    execution_mode: ExecutionModeOption = None,
    qmt_ip: QmtIpOption = None,
    qmt_port: QmtPortOption = None,
    output: OutputOption = None,
    duration_seconds: DurationOption = None,
    stop_at: StopAtOption = None,
    dashboard: DashboardOption = None,
    dashboard_host: DashboardHostOption = None,
    dashboard_port: DashboardPortOption = None,
) -> None:
    """使用 QMT 行情执行本地模拟交易。

    Args:
        config: 显式 YAML 配置文件。
        strategy: 策略模块路径。
        pcf: PCF 文件路径。
        metadata: 合约元数据文件路径。
        capital: 模拟账户初始资金。
        execution_mode: 模拟成交模式。
        qmt_ip: MiniQMT 行情服务地址。
        qmt_port: MiniQMT 行情服务端口。
        output: 输出目录。
        duration_seconds: 最长运行秒数。
        stop_at: 本地停止时间。
        dashboard: 是否启用 PnL 网页监控。
        dashboard_host: PnL 网页监听地址。
        dashboard_port: PnL 网页监听端口。
    """
    settings = _load_settings(
        config,
        execution_mode=execution_mode,
        capital=capital,
        output=output,
        strategy=strategy,
        pcf=pcf,
        metadata=metadata,
        qmt_ip=qmt_ip,
        qmt_port=qmt_port,
        dashboard_enabled=dashboard,
        dashboard_host=dashboard_host,
        dashboard_port=dashboard_port,
    )
    _echo_result(
        _run_qmt(
            settings,
            command="qmt-paper",
            live=False,
            duration_seconds=duration_seconds,
            stop_at=stop_at,
            require_pcf=True,
        )
    )


@app.command(
    "qmt-nohedge",
    help="仅使用 QMT 行情和 ETF 进行单腿做市，不依赖期货或 PCF。",
)
def qmt_nohedge(
    config: ConfigOption = None,
    strategy: StrategyOption = None,
    capital: CapitalOption = None,
    execution_mode: ExecutionModeOption = None,
    qmt_ip: QmtIpOption = None,
    qmt_port: QmtPortOption = None,
    output: OutputOption = None,
    duration_seconds: DurationOption = None,
    stop_at: StopAtOption = None,
    dashboard: DashboardOption = None,
    dashboard_host: DashboardHostOption = None,
    dashboard_port: DashboardPortOption = None,
) -> None:
    """使用 QMT 行情运行 ETF 单腿模拟做市。

    Args:
        config: 显式 YAML 配置文件。
        strategy: 策略模块路径。
        capital: 模拟账户初始资金。
        execution_mode: 模拟成交模式。
        qmt_ip: MiniQMT 行情服务地址。
        qmt_port: MiniQMT 行情服务端口。
        output: 输出目录。
        duration_seconds: 最长运行秒数。
        stop_at: 本地停止时间。
        dashboard: 是否启用 PnL 网页监控。
        dashboard_host: PnL 网页监听地址。
        dashboard_port: PnL 网页监听端口。
    """
    settings = _load_settings(
        config,
        execution_mode=execution_mode,
        capital=capital,
        output=output,
        strategy=strategy,
        qmt_ip=qmt_ip,
        qmt_port=qmt_port,
        dashboard_enabled=dashboard,
        dashboard_host=dashboard_host,
        dashboard_port=dashboard_port,
    )
    _echo_result(
        _run_qmt(
            settings,
            command="qmt-nohedge",
            live=False,
            duration_seconds=duration_seconds,
            stop_at=stop_at,
            require_pcf=False,
        )
    )


@app.command(
    "qmt-nohedge-live",
    help="使用 QMT 行情并提交 ETF 单腿实盘股票委托。",
)
def qmt_nohedge_live(
    live_confirm: LiveConfirmOption,
    config: ConfigOption = None,
    strategy: StrategyOption = None,
    capital: CapitalOption = None,
    execution_mode: ExecutionModeOption = None,
    qmt_ip: QmtIpOption = None,
    qmt_port: QmtPortOption = None,
    qmt_path: QmtPathOption = None,
    stock_account: StockAccountOption = None,
    output: OutputOption = None,
    duration_seconds: DurationOption = None,
    stop_at: StopAtOption = None,
    dashboard: DashboardOption = None,
    dashboard_host: DashboardHostOption = None,
    dashboard_port: DashboardPortOption = None,
) -> None:
    """使用 QMT 行情运行 ETF 单腿实盘做市。

    Args:
        live_confirm: 实盘交易确认口令。
        config: 显式 YAML 配置文件。
        strategy: 策略模块路径。
        capital: 实盘账户报告权益。
        execution_mode: 模拟成交模式。
        qmt_ip: MiniQMT 行情服务地址。
        qmt_port: MiniQMT 行情服务端口。
        qmt_path: MiniQMT 数据目录。
        stock_account: 股票账户号。
        output: 输出目录。
        duration_seconds: 最长运行秒数。
        stop_at: 本地停止时间。
        dashboard: 是否启用 PnL 网页监控。
        dashboard_host: PnL 网页监听地址。
        dashboard_port: PnL 网页监听端口。
    """
    _require_live_confirmation(live_confirm)
    settings = _load_settings(
        config,
        execution_mode=execution_mode,
        capital=capital,
        output=output,
        strategy=strategy,
        qmt_ip=qmt_ip,
        qmt_port=qmt_port,
        qmt_path=qmt_path,
        stock_account=stock_account,
        dashboard_enabled=dashboard,
        dashboard_host=dashboard_host,
        dashboard_port=dashboard_port,
    )
    _echo_result(
        _run_qmt(
            settings,
            command="qmt-nohedge-live",
            live=True,
            duration_seconds=duration_seconds,
            stop_at=stop_at,
            require_pcf=False,
        )
    )


@app.command("qmt-live", help="使用 QMT 行情并提交股票与期货实盘委托。")
def qmt_live(
    live_confirm: LiveConfirmOption,
    config: ConfigOption = None,
    strategy: StrategyOption = None,
    pcf: PcfOption = None,
    metadata: MetadataOption = None,
    capital: CapitalOption = None,
    execution_mode: ExecutionModeOption = None,
    qmt_ip: QmtIpOption = None,
    qmt_port: QmtPortOption = None,
    qmt_path: QmtPathOption = None,
    stock_account: StockAccountOption = None,
    futures_account: FuturesAccountOption = None,
    output: OutputOption = None,
    duration_seconds: DurationOption = None,
    stop_at: StopAtOption = None,
    dashboard: DashboardOption = None,
    dashboard_host: DashboardHostOption = None,
    dashboard_port: DashboardPortOption = None,
) -> None:
    """使用 QMT 行情运行股票与期货实盘策略。

    Args:
        live_confirm: 实盘交易确认口令。
        config: 显式 YAML 配置文件。
        strategy: 策略模块路径。
        pcf: PCF 文件路径。
        metadata: 合约元数据文件路径。
        capital: 实盘账户报告权益。
        execution_mode: 模拟成交模式。
        qmt_ip: MiniQMT 行情服务地址。
        qmt_port: MiniQMT 行情服务端口。
        qmt_path: MiniQMT 数据目录。
        stock_account: 股票账户号。
        futures_account: 期货账户号。
        output: 输出目录。
        duration_seconds: 最长运行秒数。
        stop_at: 本地停止时间。
        dashboard: 是否启用 PnL 网页监控。
        dashboard_host: PnL 网页监听地址。
        dashboard_port: PnL 网页监听端口。
    """
    _require_live_confirmation(live_confirm)
    settings = _load_settings(
        config,
        execution_mode=execution_mode,
        capital=capital,
        output=output,
        strategy=strategy,
        pcf=pcf,
        metadata=metadata,
        qmt_ip=qmt_ip,
        qmt_port=qmt_port,
        qmt_path=qmt_path,
        stock_account=stock_account,
        futures_account=futures_account,
        dashboard_enabled=dashboard,
        dashboard_host=dashboard_host,
        dashboard_port=dashboard_port,
    )
    _echo_result(
        _run_qmt(
            settings,
            command="qmt-live",
            live=True,
            duration_seconds=duration_seconds,
            stop_at=stop_at,
            require_pcf=True,
        )
    )


@app.command("check", help="检查运行包和 QMT 行情连接状态。")
def check(
    config: ConfigOption = None,
    qmt_ip: QmtIpOption = None,
    qmt_port: QmtPortOption = None,
) -> None:
    """检查 QMT 行情连接和 ETF Tick 可用性。

    Args:
        config: 显式 YAML 配置文件。
        qmt_ip: MiniQMT 行情服务地址。
        qmt_port: MiniQMT 行情服务端口。
    """
    settings = _load_settings(config, qmt_ip=qmt_ip, qmt_port=qmt_port)
    _echo_result(_check_connection(settings))


def main() -> None:
    """启动 Typer 命令行应用。"""
    app(prog_name=APP_NAME)


if __name__ == "__main__":
    main()
