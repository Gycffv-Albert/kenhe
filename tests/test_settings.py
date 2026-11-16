"""运行时配置加载测试。"""

from __future__ import annotations

import tomllib
from importlib import metadata
from pathlib import Path

import pytest
from pydantic import ValidationError

from etfmm.settings import PROJECT_ROOT, RuntimeSettings, Settings


def test_default_settings_load() -> None:
    """验证默认 YAML 配置可以加载并解析项目路径。"""
    settings = Settings.load()

    assert settings.runtime.starting_cash > 0
    assert settings.strategy.etf == "159981.SZ"
    assert settings.strategy.max_inventory_notional == 100_000.0
    assert settings.dashboard.enabled
    assert settings.dashboard.open_browser
    assert settings.dashboard.port == 8765
    assert settings.runtime.strategy_module.is_file()


def test_installed_version_matches_pyproject() -> None:
    """验证安装元数据的版本与 pyproject.toml 一致。"""
    pyproject = tomllib.loads(
        (PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    )

    assert metadata.version("etfmm") == pyproject["project"]["version"]


def test_output_dir_follows_log_dir(tmp_path: Path) -> None:
    """验证未配置输出目录时结果文件与日志写入同一目录。"""
    settings = Settings.load(overrides={"runtime": {"log_dir": str(tmp_path / "logs")}})

    assert settings.runtime.output_dir == settings.runtime.log_dir
    assert settings.runtime.output_dir == tmp_path / "logs"


def test_output_dir_override_is_kept(tmp_path: Path) -> None:
    """验证显式配置的输出目录不会被日志目录覆盖。"""
    output = tmp_path / "results"
    settings = Settings.load(overrides={"runtime": {"output_dir": str(output)}})

    assert settings.runtime.output_dir == output


def test_strategy_params_take_contract_rules_from_broker() -> None:
    """验证策略参数复用交易适配器的费用和交易单位规则。"""
    settings = Settings.load()
    params = settings.strategy_params()

    assert params["fee"] == settings.broker.fee_rate
    assert params["etf_tick"] == settings.broker.etf_tick
    assert params["etf_lot"] == settings.broker.etf_lot


def test_cli_overrides_beat_yaml() -> None:
    """验证程序化覆盖项的优先级高于 YAML 默认值。"""
    settings = Settings.load(overrides={"strategy": {"max_order_notional": 1234.0}})

    assert settings.strategy.max_order_notional == 1234.0


def test_explicit_config_file_is_loaded(tmp_path: Path) -> None:
    """验证 --config 指定文件会覆盖默认 YAML。"""
    config = tmp_path / "settings.yaml"
    config.write_text(
        "runtime:\n  starting_cash: 123456.0\n",
        encoding="utf-8",
    )

    settings = Settings.load(config)

    assert settings.runtime.starting_cash == 123456.0


def test_missing_explicit_config_file_is_rejected(tmp_path: Path) -> None:
    """验证不存在的 --config 文件不会被静默忽略。"""
    with pytest.raises(FileNotFoundError):
        Settings.load(tmp_path / "missing.yaml")


def test_invalid_values_are_rejected() -> None:
    """验证非法资金和交易单位会被配置校验拒绝。"""
    with pytest.raises(ValidationError):
        RuntimeSettings(starting_cash=-1.0)


def test_etf_config_requires_qmt_exchange_suffix() -> None:
    """无交易所后缀的证券代码在连接交易服务前报错。"""
    with pytest.raises(ValidationError, match="strategy.etf"):
        Settings.load(overrides={"strategy": {"etf": "159981"}})


def test_open_order_statuses_match_xtconstant_enum() -> None:
    """未完成委托状态必须与 xtconstant 官方枚举一致。

    55 是“部成”（余量仍在场上可继续成交），57 才是“废单”，
    53 是“部撤”（终态）。混淆会导致已撤委托永久占用额度并阻塞该方向报价。
    """
    statuses = Settings.load().broker.open_order_statuses

    # 仍在场上的状态：48 未报、49 待报、50 已报、51 已报待撤、
    # 52 部成待撤、55 部成、255 未知。
    assert statuses == {48, 49, 50, 51, 52, 55, 255}
    # 终态不得出现在未完成集合中。
    assert not statuses & {53, 54, 56, 57}
