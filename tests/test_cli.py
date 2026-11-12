"""命令行入口冒烟测试。"""

from __future__ import annotations

import datetime as dt

import pytest
import typer
from typer.testing import CliRunner

from etfmm.cli import (
    LIVE_CONFIRMATION,
    _parse_stop_at,
    _require_live_confirmation,
    app,
)
from etfmm.settings import Settings

runner = CliRunner()


@pytest.mark.parametrize(
    "command",
    [
        "replay",
        "qmt-paper",
        "qmt-nohedge",
        "qmt-nohedge-live",
        "qmt-live",
        "check",
    ],
)
def test_subcommand_help(command: str) -> None:
    """验证所有子命令都能显示中文帮助。"""
    result = runner.invoke(app, [command, "--help"])

    assert result.exit_code == 0
    assert "--help" in result.output
    assert "配置文件" in result.output


def test_packaged_nohedge_strategy_exists() -> None:
    """验证默认配置指向包内单腿策略文件。"""
    assert Settings.load().runtime.strategy_module.is_file()


def test_qmt_nohedge_exposes_dashboard_options() -> None:
    """验证单腿模拟命令暴露 PnL 页面开关和端口选项。"""
    result = runner.invoke(app, ["qmt-nohedge", "--help"])

    assert result.exit_code == 0
    assert "--dashboard / --no-dashboard" in result.output
    assert "--dashboard-port" in result.output


def test_parse_stop_at() -> None:
    """验证显式停止时间解析和默认值回退。"""
    fallback = dt.time(15, 30)
    assert _parse_stop_at("15:30", fallback) == dt.time(15, 30)
    assert _parse_stop_at(None, fallback) == fallback


def test_parse_stop_at_rejects_invalid_value() -> None:
    """验证非法停止时间会触发命令行参数错误。"""
    with pytest.raises(typer.BadParameter):
        _parse_stop_at("25:00", dt.time(15, 30))


def test_live_confirmation_guard() -> None:
    """验证实盘交易必须提供精确确认口令。"""
    _require_live_confirmation(LIVE_CONFIRMATION)

    with pytest.raises(typer.BadParameter):
        _require_live_confirmation("not-confirmed")
