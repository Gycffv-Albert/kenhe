"""命令行入口冒烟测试。"""

from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import pytest
import typer
from typer.testing import CliRunner

from etfmm import cli
from etfmm.cli import (
    LIVE_CONFIRMATION,
    _parse_stop_at,
    _require_live_confirmation,
    _translate_cli_message,
    app,
    main,
)
from etfmm.models import RuntimeLogger
from etfmm.settings import Settings

runner = CliRunner()


def test_qmt_startup_failure_is_written_to_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """行情连接在引擎创建前失败时，仍能从日志文件定位原因。"""

    def refuse_connection(**kwargs: object) -> None:
        raise ConnectionError("行情服务拒绝连接")

    monkeypatch.setattr(cli, "QmtFeed", refuse_connection)
    path = tmp_path / "strategy_log.txt"
    logger = RuntimeLogger(echo=False, path=path)
    with pytest.raises(ConnectionError, match="行情服务拒绝连接"):
        cli._start_qmt_engine(Settings.load(), logger, live=False, require_pcf=False)
    summary = path.read_text(encoding="utf-8").splitlines()[0]
    assert "RUNTIME_START_FAILED" in summary
    assert "阶段=连接 QMT 行情" in summary
    assert "异常=ConnectionError: 行情服务拒绝连接" in summary
    assert "出错位置=test_cli.py:" in summary


@pytest.mark.parametrize(
    "command",
    [
        "qmt-paper",
        "qmt-nohedge",
        "account-monitor",
        "qmt-nohedge-live",
        "qmt-live",
        "check",
    ],
)
def test_subcommand_help(command: str) -> None:
    """验证所有子命令都能显示中文帮助。"""
    result = runner.invoke(app, [command, "--help"])

    assert result.exit_code == 0
    assert "用法：" in result.output
    assert "选项" in result.output
    assert "显示帮助并退出。" in result.output
    assert "配置文件" in result.output
    assert "[选项]" in result.output
    assert "[OPTIONS]" not in result.output


def test_top_level_help_is_chinese() -> None:
    """验证主命令帮助标题和帮助选项均使用中文。"""
    result = runner.invoke(app, ["--help"])

    assert result.exit_code == 0
    assert "用法：" in result.output
    assert "选项" in result.output
    assert "命令" in result.output
    assert "replay" not in result.output
    assert "显示帮助并退出。" in result.output
    assert "[选项]" in result.output
    assert "[ARGS]..." not in result.output
    assert "Usage:" not in result.output
    assert "Options" not in result.output
    assert "Commands" not in result.output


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


def test_cli_error_messages_are_chinese(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """验证参数越界和未知命令错误使用中文提示。"""
    monkeypatch.setattr(
        sys,
        "argv",
        ["etfmm", "qmt-nohedge", "--qmt-port", "0"],
    )
    with pytest.raises(SystemExit) as exit_info:
        main()

    assert exit_info.value.code == 2
    output = capsys.readouterr().err
    assert "请尝试" in output
    assert "错误：参数 '--qmt-port' 的值无效" in output
    assert "输入值不在范围" in output


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("No such command 'bogus'.", "不存在命令“bogus”。"),
        (
            "Invalid value for '--data-dir': dir 'missing' does not exist.",
            "参数 '--data-dir' 的值无效：目录“missing”不存在。",
        ),
        (
            "Invalid value for '--execution-mode': Value error, "
            "'bad' is not one of 'queue', 'touch', 'immediate'.",
            "参数 '--execution-mode' 的值无效："
            "'bad' 不是允许值之一：'queue', 'touch', 'immediate'。",
        ),
    ],
)
def test_cli_message_translation(message: str, expected: str) -> None:
    """验证常见 Click 错误消息转换为中文。

    Args:
        message: Click 生成的英文错误消息。
        expected: 预期中文消息。
    """
    assert _translate_cli_message(message) == expected
