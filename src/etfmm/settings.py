"""从 YAML 加载并校验类型化运行时配置。

配置优先级从低到高依次为：``config/settings.yaml``、``--config`` 指定文件、
``config/settings.local.yaml``、命令行参数等程序化覆盖项。
"""

from __future__ import annotations

import datetime as dt
import os
import re
from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .symbols import normalize_code

PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parents[1]
CONFIG_DIR = PROJECT_ROOT / "config"
DEFAULT_CONFIG_PATH = CONFIG_DIR / "settings.yaml"
LOCAL_CONFIG_PATH = CONFIG_DIR / "settings.local.yaml"
CONFIG_ENV_VAR = "ETFMM_CONFIG"


class ExecutionMode(StrEnum):
    """模拟成交使用的撮合模式。"""

    queue = "queue"
    touch = "touch"
    immediate = "immediate"


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RuntimeSettings(_Section):
    """运行时调度、资金和时段配置。"""

    execution_mode: ExecutionMode = ExecutionMode.queue
    starting_cash: float = Field(default=10_000_000.0, gt=0)
    log_dir: Path = Path(".logs")
    # 未显式配置时与 log_dir 相同：结果文件与日志放进同一个目录。
    output_dir: Path | None = None
    log_enabled: bool = True
    # 实盘 Tick 允许的最大时间滞后；超过即视为过期行情并丢弃。
    tick_max_lag_seconds: float = Field(default=30.0, gt=0)
    poll_timeout_seconds: float = Field(default=0.2, gt=0)
    # ETF 快照周期 3 秒，留出漏一个快照的余量；过紧会把正常抖动当成断线。
    feed_stall_seconds: float = Field(default=10.0, gt=0)
    # 超阈只暂停报价并报警；持续停滞达到该秒数才撤销全部委托。
    feed_stall_cancel_after_seconds: float = Field(default=20.0, gt=0)
    feed_stall_cancel_retry_seconds: float = Field(default=1.0, gt=0)
    stop_at: dt.time = dt.time(15, 30)
    day_start: dt.time = dt.time(9, 0)
    day_close: dt.time = dt.time(15, 30)
    hard_stop: dt.time = dt.time(15, 31)
    session_morning_start: dt.time = dt.time(9, 15)
    session_morning_end: dt.time = dt.time(11, 30)
    session_afternoon_start: dt.time = dt.time(13, 0)
    session_afternoon_end: dt.time = dt.time(15, 0)
    strategy_module: Path = PACKAGE_ROOT / "strategy_nohedge.py"
    pcf_path: Path = PROJECT_ROOT / "data" / "159981_pcf.csv"
    metadata_path: Path = PROJECT_ROOT / "data" / "159981_contract_metadata.csv"

    @field_validator(
        "log_dir",
        "strategy_module",
        "pcf_path",
        "metadata_path",
    )
    @classmethod
    def _resolve_path(cls, value: Path) -> Path:
        return value if value.is_absolute() else (PROJECT_ROOT / value)

    @field_validator("output_dir")
    @classmethod
    def _resolve_output_dir(cls, value: Path | None) -> Path | None:
        if value is None:
            return None
        return value if value.is_absolute() else (PROJECT_ROOT / value)

    @model_validator(mode="after")
    def _default_output_dir(self) -> RuntimeSettings:
        """未配置输出目录时随日志目录一起写入 ``log_dir``。"""
        if self.output_dir is None:
            self.output_dir = self.log_dir
        return self

    def in_session(self, moment: dt.time) -> bool:
        """判断指定时间是否处于连续交易时段。

        Args:
            moment: 待判断的本地时间。

        Returns:
            处于上午或下午交易时段时返回 ``True``。
        """
        morning = self.session_morning_start <= moment < self.session_morning_end
        afternoon = self.session_afternoon_start <= moment < self.session_afternoon_end
        return morning or afternoon


class QmtSettings(_Section):
    """MiniQMT 行情和交易连接配置。"""

    ip: str = "127.0.0.1"
    port: int = Field(default=58610, ge=1, le=65535)
    path: Path | None = None
    stock_account: str = ""
    futures_account: str = ""

    @field_validator("path")
    @classmethod
    def _empty_path(cls, value: Path | None) -> Path | None:
        return value if value not in (None, Path("")) else None


class BrokerSettings(_Section):
    """模拟交易和实盘交易共用的费用、手数与撮合配置。"""

    fee_rate: float = Field(default=0.0001, ge=0, lt=1)
    margin_rate: float = Field(default=0.20, gt=0, le=1)
    fill_ratio: float = Field(default=0.05, gt=0, le=1)
    etf_lot: int = Field(default=100, gt=0)
    etf_tick: float = Field(default=0.001, gt=0)
    slippage_ticks: float = Field(default=2.0, ge=0)
    futures_tick: dict[str, float] = Field(
        default_factory=lambda: {"FG": 1.0, "MA": 1.0, "TA": 2.0}
    )
    futures_multiplier: dict[str, float] = Field(
        default_factory=lambda: {"FG": 20.0, "MA": 10.0, "TA": 5.0}
    )
    # xtconstant 官方枚举：48 未报、49 待报、50 已报、51 已报待撤、
    # 52 部成待撤、55 部成、255 未知仍可继续成交，视为未完成；
    # 53 部撤、54 已撤、56 已成、57 废单为终态。
    # 55 是“部成”，57 才是“废单”，两者极易混淆。
    open_order_statuses: set[int] = Field(
        default_factory=lambda: {48, 49, 50, 51, 52, 55, 255}
    )
    order_visibility_seconds: float = Field(default=5.0, gt=0)
    # 单次券商同步接口的有界等待；超时按“结果未知”处理，不重发委托。
    call_timeout_seconds: float = Field(default=3.0, gt=0)
    position_refresh_seconds: float = Field(default=5.0, gt=0)
    error_log_throttle_seconds: float = Field(default=5.0, gt=0)


class FeedSettings(_Section):
    """QMT 行情缺少涨跌停价时的估算配置。"""

    limit_up_multiplier: float = Field(default=1.2, gt=1)
    limit_down_multiplier: float = Field(default=0.8, gt=0, lt=1)


class DashboardSettings(_Section):
    """本地 PnL 监控页面配置。"""

    enabled: bool = True
    host: str = "127.0.0.1"
    port: int = Field(default=8765, ge=1, le=65535)
    open_browser: bool = True
    refresh_seconds: float = Field(default=1.0, ge=0.25, le=60.0)
    history_points: int = Field(default=600, ge=60, le=5000)
    recent_events: int = Field(default=30, ge=5, le=200)

    @field_validator("host")
    @classmethod
    def _require_host(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("dashboard.host 不能为空")
        return value


class StrategySettings(_Section):
    """传给策略模块 ``CFG`` 的参数集合。"""

    model_config = ConfigDict(extra="allow")

    etf: str = "159981.SZ"
    max_order_notional: float = Field(default=5000.0, gt=0)
    max_inventory_notional: float = Field(default=100_000.0, gt=0)
    max_quote_shares: int = Field(default=30_000, gt=0)
    target_inventory_fraction: float = 0.0
    inventory_skew_reference_fraction: float = Field(default=0.05, gt=0, le=1)
    inventory_skew_bps: float = Field(default=18.0, ge=0)
    minimum_edge_bps: float = Field(default=1.0, ge=0)
    half_spread_factor: float = Field(default=0.5, gt=0, le=1)
    trend_window_seconds: float = Field(default=30.0, gt=0)
    trend_pause_bps: float = Field(default=15.0, ge=0)
    fair_ema_alpha: float = Field(default=0.05, gt=0, le=1)
    history_seconds: float = Field(default=120.0, gt=0)
    history_grace_seconds: float = Field(default=60.0, ge=0)
    daily_loss_fraction: float = Field(default=0.0025, gt=0, lt=1)
    drawdown_fraction: float = Field(default=0.0125, gt=0, lt=1)
    process_interval_seconds: float = Field(default=0.0, ge=0)
    exit_process_interval_seconds: float = Field(default=0.25, ge=0)
    record_interval_seconds: float = Field(default=5.0, ge=0)
    diagnostic_interval_seconds: float = Field(default=30.0, ge=0)
    log_throttle_seconds: float = Field(default=5.0, ge=0)
    quote_ttl_seconds: float = Field(default=60.0, ge=0)
    exit_order_ttl_seconds: float = Field(default=1.5, ge=0)
    exit_alert_interval_seconds: float = Field(default=5.0, ge=0)
    exit_cancel_alert_attempts: int = Field(default=3, ge=1)
    quote_reprice_seconds: float = Field(default=2.0, ge=0)
    quote_reprice_ticks: int = Field(default=1, ge=0)
    cancel_wait_seconds: float = Field(default=0.5, ge=0)
    exit_limit_ticks: int = Field(default=1, ge=0)
    quote_max_age_seconds: float = Field(default=4.0, ge=0)
    position_stop_bps: float = Field(default=50.0, ge=0)
    position_stop_seconds: float = Field(default=30.0, ge=0)
    order_query_failure_limit: int = Field(default=3, ge=1)
    adverse_selection_enabled: bool = True
    adverse_markout_horizons: list[int] = Field(
        default_factory=lambda: [1, 3, 9, 30, 60]
    )
    adverse_markout_window: int = Field(default=50, gt=0)
    adverse_live_window_seconds: float = Field(default=300.0, gt=0)
    adverse_markout_warn_bps: float = Field(default=4.0, ge=0)
    adverse_markout_pause_bps: float = Field(default=8.0, ge=0)
    adverse_markout_max_widen_ticks: int = Field(default=3, ge=0)
    adverse_size_floor: float = Field(default=0.25, gt=0, le=1)
    adverse_flow_window_seconds: float = Field(default=30.0, gt=0)
    adverse_imbalance_threshold: float = Field(default=0.5, gt=0, le=1)
    adverse_ofi_threshold: float = Field(default=2.0, ge=0)
    adverse_ofi_clip: float = Field(default=3.0, gt=0)
    adverse_flow_confirm_bps: float = Field(default=4.0, ge=0)
    adverse_live_markout_weight: float = Field(default=0.5, gt=0, le=1)
    markout_mid_tolerance_seconds: float = Field(default=2.0, ge=0)
    markout_snapshot_tolerance_seconds: float = Field(default=2.0, ge=0)
    watchdog_cancel_retry_seconds: float = Field(default=2.0, ge=0)
    before_market_time: str = "09:10"
    break_exit_time: str = "11:25"
    close_exit_time: str = "14:45"
    close_cancel_time: str = "14:55"
    watchdog_start_time: str = "09:16"
    watchdog_morning_end: str = "11:30"
    watchdog_afternoon_start: str = "13:01"
    watchdog_afternoon_end: str = "15:00"
    watchdog_grid_minutes: int = Field(default=1, gt=0)
    open_silence_until: str = "09:31"
    quote_open_time: str = "09:31"
    quote_morning_end: str = "11:25"
    quote_afternoon_start: str = "13:31"
    quote_afternoon_end: str = "14:45"

    @field_validator("etf")
    @classmethod
    def _validate_etf(cls, value: str) -> str:
        code = normalize_code(value)
        if re.fullmatch(r"[0-9]{6}\.(SZ|SH|BJ)", code) is None:
            raise ValueError("strategy.etf 必须使用 QMT 证券代码，例如 159981.SZ")
        return code

    def runtime_values(self, broker: BrokerSettings) -> dict[str, Any]:
        """生成策略运行时参数，并合并交易成本规则。

        Args:
            broker: 提供手续费、最小变动价位和交易单位的配置。

        Returns:
            可直接传给策略模块的配置字典。
        """
        values = self.model_dump(mode="json")
        values["fee"] = broker.fee_rate
        values["etf_tick"] = broker.etf_tick
        values["etf_lot"] = broker.etf_lot
        return values


class Settings(BaseModel):
    """完整运行时配置树。"""

    model_config = ConfigDict(extra="forbid")

    runtime: RuntimeSettings = Field(default_factory=RuntimeSettings)
    qmt: QmtSettings = Field(default_factory=QmtSettings)
    broker: BrokerSettings = Field(default_factory=BrokerSettings)
    feed: FeedSettings = Field(default_factory=FeedSettings)
    dashboard: DashboardSettings = Field(default_factory=DashboardSettings)
    strategy: StrategySettings = Field(default_factory=StrategySettings)

    @classmethod
    def load(
        cls,
        config_path: Path | str | None = None,
        overrides: dict[str, Any] | None = None,
    ) -> Settings:
        """按优先级加载并合并 YAML 配置。

        Args:
            config_path: 显式配置文件路径；未提供时读取环境变量或默认路径。
            overrides: 优先级最高的程序化配置覆盖项。

        Returns:
            完成校验的配置对象。

        Raises:
            FileNotFoundError: 显式配置文件不存在时抛出。
        """
        explicit = Path(
            config_path or os.environ.get(CONFIG_ENV_VAR, DEFAULT_CONFIG_PATH)
        )
        if (
            _normalise(explicit) != _normalise(DEFAULT_CONFIG_PATH)
            and not explicit.is_file()
        ):
            raise FileNotFoundError(f"配置文件不存在：{explicit}")
        merged = _read_yaml(DEFAULT_CONFIG_PATH)
        if _normalise(explicit) != _normalise(DEFAULT_CONFIG_PATH):
            merged = _deep_merge(merged, _read_yaml(explicit))
        merged = _deep_merge(merged, _read_yaml(LOCAL_CONFIG_PATH))
        merged = _deep_merge(merged, overrides or {})
        return cls.model_validate(merged)

    def strategy_params(self) -> dict[str, Any]:
        """生成传给策略模块的完整参数字典。

        Returns:
            包含策略、交易成本和交易时段参数的字典。
        """
        values = self.strategy.runtime_values(self.broker)
        values.update(
            {
                "session_morning_start": _clock_text(
                    self.runtime.session_morning_start
                ),
                "session_morning_end": _clock_text(self.runtime.session_morning_end),
                "session_afternoon_start": _clock_text(
                    self.runtime.session_afternoon_start
                ),
                "session_afternoon_end": _clock_text(
                    self.runtime.session_afternoon_end
                ),
            }
        )
        return values

    def validate_files(self, *, require_pcf: bool, require_metadata: bool) -> None:
        """校验运行时必需文件是否存在。

        Args:
            require_pcf: 是否要求 PCF 文件存在。
            require_metadata: 是否要求合约元数据文件存在。

        Raises:
            FileNotFoundError: 任一必需文件不存在时抛出。
        """
        required = [(self.runtime.strategy_module, "策略")]
        if require_pcf:
            required.append((self.runtime.pcf_path, "PCF"))
        if require_metadata:
            required.append((self.runtime.metadata_path, "合约元数据"))
        missing = [
            f"{label}文件不存在：{path}"
            for path, label in required
            if not Path(path).is_file()
        ]
        if missing:
            raise FileNotFoundError("; ".join(missing))

    def validate_qmt(self) -> None:
        """校验实盘 QMT 连接配置。

        Raises:
            ValueError: 缺少 QMT 路径或股票账户时抛出。
            FileNotFoundError: QMT 路径不存在时抛出。
        """
        if not self.qmt.path:
            raise ValueError("启用实盘交易时必须配置 qmt.path")
        if not self.qmt.path.exists():
            raise FileNotFoundError(f"QMT 路径不存在：{self.qmt.path}")
        if not self.qmt.stock_account:
            raise ValueError("启用实盘交易时必须配置 qmt.stock_account")


def _clock_text(value: dt.time) -> str:
    return value.strftime("%H:%M")


def _normalise(path: Path) -> Path:
    try:
        return path.resolve()
    except OSError:  # pragma: no cover - 仅用于兼容特殊文件系统
        return Path(os.path.abspath(path))


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} 的内容必须是 YAML 映射")
    return data


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


__all__ = [
    "BrokerSettings",
    "CONFIG_DIR",
    "DashboardSettings",
    "DEFAULT_CONFIG_PATH",
    "ExecutionMode",
    "FeedSettings",
    "LOCAL_CONFIG_PATH",
    "PROJECT_ROOT",
    "QmtSettings",
    "RuntimeSettings",
    "Settings",
    "StrategySettings",
]
