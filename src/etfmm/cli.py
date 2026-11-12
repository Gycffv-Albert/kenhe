"""命令行入口。"""

from __future__ import annotations

import datetime as dt
import json
import re
from pathlib import Path
from typing import Annotated, Any, override

import typer
from typer._click import Command, Context, HelpFormatter
from typer._click.exceptions import (
    ClickException,
    NoArgsIsHelpError,
    UsageError,
)
from typer.core import TyperArgument, TyperCommand, TyperGroup, TyperOption
from typer.exceptions import Abort, Exit
from xtquant import xtdata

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


ConfigOption = Annotated[
    Path | None,
    typer.Option("--config", metavar="路径", help=CONFIG_HELP),
]
StrategyOption = Annotated[
    Path | None,
    typer.Option("--strategy", metavar="路径", help="JoinQuant 兼容策略模块路径。"),
]
MetadataOption = Annotated[
    Path | None,
    typer.Option("--metadata", metavar="路径", help="合约元数据 CSV 文件。"),
]
PcfOption = Annotated[
    Path | None,
    typer.Option("--pcf", metavar="路径", help="对冲策略使用的 PCF CSV 文件。"),
]
CapitalOption = Annotated[
    float | None,
    typer.Option(
        "--capital",
        min=0.01,
        metavar="金额",
        help="初始资金或账户报告权益。",
    ),
]
ExecutionModeOption = Annotated[
    ExecutionMode | None,
    typer.Option(
        "--execution-mode",
        metavar="模式",
        help="模拟成交模型：queue、touch 或 immediate。",
    ),
]
QmtIpOption = Annotated[
    str | None,
    typer.Option("--qmt-ip", metavar="地址", help="MiniQMT 行情服务地址。"),
]
QmtPortOption = Annotated[
    int | None,
    typer.Option(
        "--qmt-port",
        min=1,
        max=65535,
        metavar="端口",
        help="MiniQMT 行情服务端口。",
    ),
]
DurationOption = Annotated[
    float | None,
    typer.Option(
        "--duration-seconds",
        min=0.0,
        metavar="秒数",
        help="运行指定秒数后停止；省略时运行到市场停止时间。",
    ),
]
StopAtOption = Annotated[
    str | None,
    typer.Option(
        "--stop-at",
        metavar="时间",
        help="本地停止时间，格式为 HH:MM 或 HH:MM:SS。",
    ),
]
OutputOption = Annotated[
    Path | None,
    typer.Option("--output", metavar="路径", help="运行时输出文件目录。"),
]
QmtPathOption = Annotated[
    Path | None,
    typer.Option(
        "--qmt-path",
        metavar="路径",
        help="MiniQMT 的 userdata_mini 目录。",
    ),
]
StockAccountOption = Annotated[
    str | None,
    typer.Option(
        "--stock-account", metavar="账户号", help="策略专用的 QMT 股票账户号。"
    ),
]
FuturesAccountOption = Annotated[
    str | None,
    typer.Option("--futures-account", metavar="账户号", help="QMT 期货账户号。"),
]
LiveConfirmOption = Annotated[
    str,
    typer.Option("--live-confirm", metavar="确认口令", help="实盘交易确认口令。"),
]
DashboardOption = Annotated[
    bool | None,
    typer.Option("--dashboard/--no-dashboard", help="启用或关闭 PnL 网页监控。"),
]
DashboardHostOption = Annotated[
    str | None,
    typer.Option("--dashboard-host", metavar="地址", help="PnL 网页监听地址。"),
]
DashboardPortOption = Annotated[
    int | None,
    typer.Option(
        "--dashboard-port",
        min=1,
        max=65535,
        metavar="端口",
        help="PnL 网页监听端口。",
    ),
]


class _ChineseHelpMixin(Command):
    """提供 Typer/Click 的中文帮助标题和帮助选项。"""

    @override
    def format_usage(self, ctx: Context, formatter: HelpFormatter) -> None:
        """输出中文用法行。

        Args:
            ctx: Click 命令上下文。
            formatter: 帮助文本格式化器。
        """
        pieces = self.collect_usage_pieces(ctx)
        formatter.write_usage(
            ctx.command_path,
            " ".join(pieces),
            prefix="用法： ",
        )

    def _format_options(self, ctx: Context, formatter: HelpFormatter) -> None:
        """输出中文选项段落。

        Args:
            ctx: Click 命令上下文。
            formatter: 帮助文本格式化器。
        """
        options = []
        for param in self.get_params(ctx):
            record = param.get_help_record(ctx)
            if record is not None and not isinstance(param, TyperArgument):
                options.append(record)
        if options:
            with formatter.section("选项"):
                formatter.write_dl(options)

    @override
    def get_help_option(self, ctx: Context) -> TyperOption | None:
        """返回使用中文说明的帮助选项。"""
        option = super().get_help_option(ctx)
        if option is not None:
            option.help = "显示帮助并退出。"
        return option


class ChineseTyperCommand(_ChineseHelpMixin, TyperCommand):
    """使用中文帮助标题的 Typer 子命令。"""

    @override
    def format_options(self, ctx: Context, formatter: HelpFormatter) -> None:
        """输出子命令选项。

        Args:
            ctx: Click 命令上下文。
            formatter: 帮助文本格式化器。
        """
        self._format_options(ctx, formatter)


class ChineseTyperGroup(_ChineseHelpMixin, TyperGroup):
    """使用中文帮助标题的 Typer 命令组。"""

    @override
    def format_options(self, ctx: Context, formatter: HelpFormatter) -> None:
        """输出命令组选项和子命令列表。

        Args:
            ctx: Click 命令上下文。
            formatter: 帮助文本格式化器。
        """
        self._format_options(ctx, formatter)
        self.format_commands(ctx, formatter)

    @override
    def format_commands(self, ctx: Context, formatter: HelpFormatter) -> None:
        """输出中文子命令段落。

        Args:
            ctx: Click 命令上下文。
            formatter: 帮助文本格式化器。
        """
        commands = []
        for subcommand in self.list_commands(ctx):
            command = self.get_command(ctx, subcommand)
            if command is None or command.hidden:
                continue
            commands.append((subcommand, command))
        if not commands:
            return
        limit = formatter.width - 6 - max(len(name) for name, _ in commands)
        rows = [
            (subcommand, command.get_short_help_str(limit))
            for subcommand, command in commands
        ]
        if rows:
            with formatter.section("命令"):
                formatter.write_dl(rows)


app = typer.Typer(
    name=APP_NAME,
    cls=ChineseTyperGroup,
    help="JoinQuant 兼容 ETF 策略的回放、本地模拟和 MiniQMT 运行入口。",
    options_metavar="[选项]",
    subcommand_metavar="命令 [参数]...",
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


def _start_qmt_engine(
    settings: Settings,
    logger: RuntimeLogger,
    *,
    live: bool,
    require_pcf: bool,
    monitor_only: bool = False,
) -> RuntimeEngine:
    """构造 QMT 运行时，记录启动过程中具体失败的阶段。"""
    phase = "连接 QMT 行情"
    try:
        feed = QmtFeed(
            ip=settings.qmt.ip,
            port=settings.qmt.port,
            logger=logger,
            settings=settings.feed,
        )
        phase = "初始化策略和交易运行时"
        return RuntimeEngine(
            settings,
            feed,
            live=live,
            monitor_only=monitor_only,
            logger=logger,
            require_pcf=require_pcf,
            require_metadata=require_pcf,
        )
    except Exception as exc:
        logger.exception(
            "RUNTIME_START_FAILED 启动失败 | 阶段=%s | 行情地址=%s:%s | 处理=启动终止",
            phase,
            settings.qmt.ip,
            settings.qmt.port,
            error=exc,
        )
        logger.close()
        raise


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
    engine = _start_qmt_engine(
        settings,
        logger,
        live=live,
        require_pcf=require_pcf,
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
                "DASHBOARD_START_FAILED 监控面板启动失败 host=%s port=%s error=%s",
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


def _run_account_monitor(
    settings: Settings,
    *,
    duration_seconds: float | None,
    stop_at: str | None,
) -> dict[str, Any]:
    """只读连接真实 QMT 账户并启动监控页面。"""
    logger = RuntimeLogger(path=settings.runtime.log_dir / "strategy_log.txt")
    logger.info(
        "RUNTIME_CLI 启动实盘账户只读监控 account=%s qmt_path=%s "
        "dashboard=%s:%s duration_seconds=%s stop_at=%s",
        settings.qmt.stock_account,
        settings.qmt.path,
        settings.dashboard.host,
        settings.dashboard.port,
        duration_seconds if duration_seconds is not None else "-",
        stop_at or "-",
    )
    engine = _start_qmt_engine(
        settings,
        logger,
        live=True,
        monitor_only=True,
        require_pcf=False,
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
                "DASHBOARD_START_FAILED 监控面板启动失败 host=%s port=%s error=%s",
                settings.dashboard.host,
                settings.dashboard.port,
                exc,
            )
            dashboard = None
    try:
        try:
            return engine.run_account_monitor(
                max_seconds=duration_seconds,
                stop_at=(
                    _parse_stop_at(stop_at, settings.runtime.stop_at)
                    if stop_at
                    else None
                ),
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


@app.command(
    "replay",
    cls=ChineseTyperCommand,
    help="回放本地 QMT 风格 Tick 文件。",
    options_metavar="[选项]",
)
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


@app.command(
    "qmt-paper",
    cls=ChineseTyperCommand,
    help="使用 QMT 行情和内置模拟账户运行。",
    options_metavar="[选项]",
)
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
    cls=ChineseTyperCommand,
    help="仅使用 QMT 行情和 ETF 进行单腿做市，不依赖期货或 PCF。",
    options_metavar="[选项]",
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
    "account-monitor",
    cls=ChineseTyperCommand,
    help="只读显示真实 QMT 账户，不提交或撤销任何委托。",
    options_metavar="[选项]",
)
def account_monitor(
    config: ConfigOption = None,
    qmt_ip: QmtIpOption = None,
    qmt_port: QmtPortOption = None,
    qmt_path: QmtPathOption = None,
    stock_account: StockAccountOption = None,
    duration_seconds: DurationOption = None,
    stop_at: StopAtOption = None,
    dashboard: DashboardOption = None,
    dashboard_host: DashboardHostOption = None,
    dashboard_port: DashboardPortOption = None,
) -> None:
    """只读监控真实 QMT 账户权益、持仓、委托和成交。

    Args:
        config: 显式 YAML 配置文件。
        qmt_ip: MiniQMT 行情服务地址。
        qmt_port: MiniQMT 行情服务端口。
        qmt_path: MiniQMT 数据目录。
        stock_account: 真实股票账户号。
        duration_seconds: 最长监控秒数。
        stop_at: 本机停止时间。
        dashboard: 是否启用 PnL 网页监控。
        dashboard_host: PnL 网页监听地址。
        dashboard_port: PnL 网页监听端口。
    """
    settings = _load_settings(
        config,
        qmt_ip=qmt_ip,
        qmt_port=qmt_port,
        qmt_path=qmt_path,
        stock_account=stock_account,
        dashboard_enabled=dashboard,
        dashboard_host=dashboard_host,
        dashboard_port=dashboard_port,
    )
    _echo_result(
        _run_account_monitor(
            settings,
            duration_seconds=duration_seconds,
            stop_at=stop_at,
        )
    )


@app.command(
    "qmt-nohedge-live",
    cls=ChineseTyperCommand,
    help="使用 QMT 行情并提交 ETF 单腿实盘股票委托。",
    options_metavar="[选项]",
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


@app.command(
    "qmt-live",
    cls=ChineseTyperCommand,
    help="使用 QMT 行情并提交股票与期货实盘委托。",
    options_metavar="[选项]",
)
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


@app.command(
    "check",
    cls=ChineseTyperCommand,
    help="检查运行包和 QMT 行情连接状态。",
    options_metavar="[选项]",
)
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


def _translate_cli_detail(message: str) -> str:
    """将常见 Click 参数错误详情转换为中文。"""
    for prefix in ("Value error, ", "Type error, ", "Assertion failed, "):
        if message.startswith(prefix):
            return _translate_cli_detail(message[len(prefix) :])
    choice_match = re.match(r"^(.+) is not one of (.+)\.$", message)
    if choice_match:
        return f"{choice_match.group(1)} 不是允许值之一：{choice_match.group(2)}。"
    range_match = re.match(r"^(.+) is not in the range (.+)\.$", message)
    if range_match:
        return f"{range_match.group(1)} 不在范围 {range_match.group(2)} 内。"
    minimum_match = re.match(
        r"^Input should be greater than or equal to (.+)$",
        message,
    )
    if minimum_match:
        return f"输入值不在范围，必须大于或等于 {minimum_match.group(1)}。"
    maximum_match = re.match(
        r"^Input should be less than or equal to (.+)$",
        message,
    )
    if maximum_match:
        return f"输入值不在范围，必须小于或等于 {maximum_match.group(1)}。"
    greater_match = re.match(r"^Input should be greater than (.+)$", message)
    if greater_match:
        return f"输入值必须大于 {greater_match.group(1)}。"
    less_match = re.match(r"^Input should be less than (.+)$", message)
    if less_match:
        return f"输入值必须小于 {less_match.group(1)}。"
    if message == "Input should be a valid integer":
        return "输入值必须是有效整数。"
    if message == "Input should be a valid number":
        return "输入值必须是有效数字。"
    if message == "Field required":
        return "此字段为必填项。"
    number_match = re.match(r"^(.+) is not a valid (.+)\.$", message)
    if number_match:
        return f"{number_match.group(1)} 不是有效的 {number_match.group(2)} 值。"
    path_match = re.match(
        r"^(Path|File|Directory|path|file|dir) '(.+)' does not exist\.$",
        message,
        re.IGNORECASE,
    )
    if path_match:
        kind = {
            "path": "路径",
            "file": "文件",
            "dir": "目录",
            "directory": "目录",
        }[path_match.group(1).lower()]
        return f"{kind}“{path_match.group(2)}”不存在。"
    value_match = re.match(r"^Option '(.+)' does not take a value\.$", message)
    if value_match:
        return f"选项“{value_match.group(1)}”不接受参数值。"
    option_match = re.match(r"^No such option: (.+)$", message)
    if option_match:
        return f"不存在选项：{option_match.group(1)}"
    return message


def _translate_cli_message(message: str) -> str:
    """将常见 Click 错误消息转换为中文。

    Args:
        message: Click 生成的英文错误消息。

    Returns:
        保留参数名和技术值的中文错误消息。
    """
    invalid_prefix = "Invalid value for "
    if message.startswith(invalid_prefix) and ": " in message:
        param, detail = message[len(invalid_prefix) :].split(": ", 1)
        return f"参数 {param} 的值无效：{_translate_cli_detail(detail)}"
    invalid_value = "Invalid value: "
    if message.startswith(invalid_value):
        return f"参数值无效：{_translate_cli_detail(message[len(invalid_value) :])}"
    command_match = re.match(r"^No such command '(.+)'\.$", message)
    if command_match:
        return f"不存在命令“{command_match.group(1)}”。"
    missing_match = re.match(
        r"^Missing (option|argument|parameter)(.*)\.(.*)$", message
    )
    if missing_match:
        kind = {
            "option": "选项",
            "argument": "参数",
            "parameter": "参数",
        }[missing_match.group(1)]
        return f"缺少{kind}{missing_match.group(2)}。{missing_match.group(3)}".rstrip()
    return _translate_cli_detail(message)


def _show_cli_error(error: ClickException) -> None:
    """以中文格式输出 Click 命令行错误。

    Args:
        error: 待输出的 Click 异常。
    """
    if isinstance(error, UsageError) and error.ctx is not None:
        typer.echo(error.ctx.get_usage(), err=True)
        help_option = error.ctx.help_option_names[0]
        typer.echo(
            f"请尝试“{error.ctx.command_path} {help_option}”查看帮助。\n",
            err=True,
        )
    typer.echo(f"错误：{_translate_cli_message(error.format_message())}", err=True)


def main() -> None:
    """启动 Typer 命令行应用。"""
    try:
        app(prog_name=APP_NAME, standalone_mode=False)
    except Exit as error:
        raise SystemExit(int(error.exit_code or 0)) from None
    except NoArgsIsHelpError as error:
        typer.echo(error.format_message(), err=True)
        raise SystemExit(int(error.exit_code or 2)) from None
    except Abort:
        typer.echo("错误：操作已中止。", err=True)
        raise SystemExit(1) from None
    except ClickException as error:
        _show_cli_error(error)
        raise SystemExit(int(error.exit_code or 1)) from None


if __name__ == "__main__":
    main()
