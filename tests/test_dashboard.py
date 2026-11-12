"""PnL 监控页面 HTTP 服务测试。"""

from __future__ import annotations

import json
import threading
from urllib.request import urlopen

import pytest

from etfmm import dashboard as dashboard_module
from etfmm.dashboard import PnLDashboardServer


def _snapshot() -> dict[str, object]:
    return {
        "status": "running",
        "pnl": {"day": 128.5, "total": 321.0},
        "account": {"equity": 100_321.0},
    }


def test_dashboard_serves_page_assets_and_snapshot() -> None:
    """验证 HTML、静态资源和 JSON 快照均可正常访问。"""
    server = PnLDashboardServer(_snapshot, host="127.0.0.1", port=0)
    server.start()
    try:
        with urlopen(f"{server.url}api/snapshot", timeout=3) as response:
            payload = json.loads(response.read().decode("utf-8"))
        with urlopen(server.url, timeout=3) as response:
            html = response.read().decode("utf-8")
        with urlopen(f"{server.url}assets/dashboard.js", timeout=3) as response:
            script = response.read().decode("utf-8")
        with urlopen(f"{server.url}assets/dashboard.css", timeout=3) as response:
            stylesheet = response.read().decode("utf-8")
    finally:
        server.stop()

    assert payload["status"] == "running"
    assert payload["dashboard_refresh_seconds"] == 1.0
    assert "PnL 监控台" in html
    assert "poll" in script
    assert "--rise: #c53d34" in stylesheet
    assert "--fall: #087b69" in stylesheet


def test_dashboard_stop_releases_server() -> None:
    """验证停止监控服务后会释放监听端口。"""
    server = PnLDashboardServer(_snapshot, host="127.0.0.1", port=0)
    server.start()
    url = server.url

    server.stop()

    assert url.startswith("http://127.0.0.1:")
    assert not server.running


def test_dashboard_opens_browser_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证启用后会自动打开监控页面地址。"""
    opened: list[str] = []
    opened_event = threading.Event()

    def fake_open(url: str) -> bool:
        opened.append(url)
        opened_event.set()
        return True

    monkeypatch.setattr(dashboard_module.webbrowser, "open", fake_open)
    server = PnLDashboardServer(
        _snapshot,
        host="127.0.0.1",
        port=0,
        open_browser=True,
    )
    server.start()
    try:
        assert opened_event.wait(timeout=3.0)
        assert opened == [server.url]
    finally:
        server.stop()
